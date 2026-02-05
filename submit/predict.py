"""
Interactive Inference Script (Fixed)
Designed for two-stage evaluation:
1. Predict Threshold (given QASM + Hardware Config)
2. Predict Runtime (given QASM + Hardware Config + Known Threshold)
"""

import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
import warnings
import argparse
from pathlib import Path
from qiskit import QuantumCircuit
import networkx as nx
from networkx.algorithms.approximation import treewidth_min_fill_in

warnings.filterwarnings('ignore')

# ==========================================
# 1. Architecture (Must Match Training)
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
THRESHOLD_LADDER = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]

class TabularDiffusion(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_timesteps=50):
        super().__init__()
        self.input_dim = input_dim
        self.num_timesteps = num_timesteps
        self.net = nn.Sequential(
            nn.Linear(input_dim + 1, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, input_dim)
        )
        self.betas = torch.linspace(1e-4, 0.02, num_timesteps).to(DEVICE)
        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

    @torch.no_grad()
    def ddim_inversion(self, x_0):
        x_t = x_0.clone()
        for t in range(self.num_timesteps - 1):
            t_tensor = torch.full((x_0.shape[0],), t, device=DEVICE).long()
            t_in = t_tensor.float().view(-1, 1) / self.num_timesteps
            net_in = torch.cat([x_t, t_in], dim=1)
            pred_eps = self.net(net_in)
            
            alpha_bar_t = self.alphas_cumprod[t]
            alpha_bar_next = self.alphas_cumprod[t+1]
            
            pred_x0 = (x_t - torch.sqrt(1 - alpha_bar_t) * pred_eps) / torch.sqrt(alpha_bar_t)
            dir_xt = torch.sqrt(1 - alpha_bar_next) * pred_eps
            x_t = torch.sqrt(alpha_bar_next) * pred_x0 + dir_xt
        return x_t

class DynamicResNet(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim, n_blocks, dropout):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim)
            ) for _ in range(n_blocks)
        ])
        self.head = nn.Linear(hidden_dim, out_dim)
        
    def forward(self, x):
        x = self.emb(x)
        for block in self.blocks: x = x + block(x)
        return self.head(x)

# ==========================================
# 2. Helper Functions
# ==========================================
def extract_features_comprehensive(qasm_path: Path):
    try:
        circuit = QuantumCircuit.from_qasm_file(str(qasm_path))
        num_qubits = circuit.num_qubits
        n_gates = 0; n_2q = 0; n_1q = 0; n_3q = 0
        counts = {'cx': 0, 'cz': 0, 'cp': 0, 'h': 0, 'u3': 0, 'u2': 0}
        clifford_gates = {'h', 's', 'sdg', 'x', 'y', 'z', 'id', 'i', 'sx', 'cx', 'cz', 'swap'}
        n_clifford = 0
        edges = []; spans = []
        for inst in circuit.data:
            name = inst.operation.name.lower()
            if name in ['measure', 'barrier', 'reset']: continue
            n_gates += 1
            if name in clifford_gates: n_clifford += 1
            if name in counts: counts[name] += 1
            nq = inst.operation.num_qubits
            if nq == 1: n_1q += 1
            elif nq == 2:
                n_2q += 1
                q0 = circuit.find_bit(inst.qubits[0]).index
                q1 = circuit.find_bit(inst.qubits[1]).index
                edges.append(tuple(sorted([q0, q1])))
                spans.append(abs(q0 - q1))
            elif nq >= 3: n_3q += 1
        n_non_clifford = n_gates - n_clifford
        G = nx.Graph(); G.add_nodes_from(range(num_qubits)); G.add_edges_from(edges)
        interaction_edges = G.number_of_edges()
        if interaction_edges > 0:
            degrees = [d for n, d in G.degree()]
            avg_degree = np.mean(degrees); max_degree = np.max(degrees)
            max_degree_count = degrees.count(max_degree); std_degree = np.std(degrees)
            largest_cc_frac = len(max(nx.connected_components(G), key=len)) / num_qubits
            if nx.is_connected(G):
                diameter = nx.diameter(G); avg_path_len = nx.average_shortest_path_length(G)
                ecc = nx.eccentricity(G); max_ecc = np.max(list(ecc.values())); avg_ecc = np.mean(list(ecc.values()))
            else:
                subG = G.subgraph(max(nx.connected_components(G), key=len))
                if len(subG) > 1:
                    diameter = nx.diameter(subG); avg_path_len = nx.average_shortest_path_length(subG)
                    ecc = nx.eccentricity(subG); max_ecc = np.max(list(ecc.values())); avg_ecc = np.mean(list(ecc.values()))
                else: diameter=0; avg_path_len=0; max_ecc=0; avg_ecc=0
            k_samples = min(num_qubits, 50)
            bet = nx.betweenness_centrality(G, k=k_samples)
            max_betweenness = np.max(list(bet.values())); avg_betweenness = np.mean(list(bet.values()))
            tw, _ = treewidth_min_fill_in(G)
        else:
            avg_degree=0; max_degree=0; max_degree_count=0; std_degree=0
            largest_cc_frac=1/num_qubits; diameter=0; avg_path_len=0; max_ecc=0; avg_ecc=0; max_betweenness=0; avg_betweenness=0; tw=0
        depth = circuit.depth(); vol = max(1, num_qubits * depth); safe_gates = max(1, n_gates); safe_qubits = max(1, num_qubits)
        
        return {
            'target_fidelity': 0.75,
            'n_qubits': num_qubits, 'n_gates': n_gates, 'depth': depth,
            'n_2q': n_2q, 'n_1q': n_1q, 'n_3q': n_3q,
            'n_cx': counts['cx'], 'n_cz': counts['cz'], 'n_cp': counts['cp'],
            'n_h': counts['h'], 'n_u3': counts['u3'], 'n_u2': counts['u2'],
            'n_clifford': n_clifford, 'n_non_clifford': n_non_clifford,
            'interaction_edges': interaction_edges, 'max_degree': max_degree,
            'avg_degree': avg_degree, 'std_degree': std_degree,
            'max_degree_count': max_degree_count, 'max_eccentricity': max_ecc,
            'avg_eccentricity': avg_ecc, 'largest_cc_frac': largest_cc_frac,
            'graph_diameter': diameter, 'avg_path_length': avg_path_len,
            'approx_treewidth': tw, 'max_betweenness': max_betweenness,
            'avg_betweenness': avg_betweenness,
            'avg_2q_span': np.mean(spans) if spans else 0, 'max_2q_span': np.max(spans) if spans else 0,
            'ratio_2q_all': n_2q / safe_gates, 'gates_per_qubit': n_gates / safe_qubits,
            'depth_per_qubit': depth / safe_qubits, '2q_per_qubit': n_2q / safe_qubits,
            '2q_density': n_2q / vol, 'clifford_ratio': n_clifford / safe_gates,
            'entanglement_ratio': n_2q / (n_1q + n_2q + 1e-9), 'cx_dominance': counts['cx'] / safe_gates,
            'parallelism': n_gates / max(1, depth), 'treewidth_per_qubit': tw / safe_qubits,
            'span_qubit_ratio': (np.mean(spans) if spans else 0) / safe_qubits,
            'edges_per_qubit': interaction_edges / safe_qubits, 'depth_gate_ratio': depth / safe_gates,
            'clifford_per_qubit': n_clifford / safe_qubits, 'non_clifford_per_qubit': n_non_clifford / safe_qubits,
            'log_n_qubits': np.log1p(num_qubits), 'log_n_gates': np.log1p(n_gates),
            'log_depth': np.log1p(depth), 'log_2q_gates': np.log1p(n_2q),
            'log_qubit_depth': np.log1p(num_qubits * depth),
            'log_clifford': np.log1p(n_clifford), 'log_nonclifford': np.log1p(n_non_clifford),
            'qubit_depth_prod_deg': (num_qubits * depth) * avg_degree
        }
    except: return {}

def get_circuit_category(row):
    if row['n_qubits'] >= 100: return 'Large'
    if row['n_qubits'] <= 20: return 'Small'
    if row['clifford_ratio'] >= 0.9: return 'HighClifford'
    return 'All'

def process_family_feature(df):
    """
    Ensures the 'family_clean' column exists and handles unknowns gracefully.
    Hardcodes to 'Other' since we don't know the family for new circuits.
    """
    df['family_clean'] = 'Other' 
    return df

# ==========================================
# 3. Interactive Engine
# ==========================================
class InteractivePredictor:
    def __init__(self):
        if not Path("pipeline_manifest.json").exists():
            raise FileNotFoundError("pipeline_manifest.json not found!")
        
        with open("pipeline_manifest.json", "r") as f:
            self.manifest = json.load(f)
        
        self.models = {}
        self.preprocessors = {}
        self.diff_models = {}
        
        # Load artifacts into memory once
        for cat, meta in self.manifest.items():
            print(f"Loading specialist: {cat}...")
            self.preprocessors[cat] = joblib.load(meta['files']['preprocessor'])
            
            # Classifier
            cls = DynamicResNet(meta['dim_original'], len(THRESHOLD_LADDER), 
                                meta['params']['cls']['hidden_dim'], 
                                meta['params']['cls']['n_blocks'], 0.0).to(DEVICE)
            cls.load_state_dict(torch.load(meta['files']['cls_model'], map_location=DEVICE))
            cls.eval()
            
            # Regressor
            reg = DynamicResNet(meta['dim_runtime'], 1, 
                                meta['params']['reg']['hidden_dim'], 
                                meta['params']['reg']['n_blocks'], 0.0).to(DEVICE)
            reg.load_state_dict(torch.load(meta['files']['reg_model'], map_location=DEVICE))
            reg.eval()
            
            self.models[cat] = {'cls': cls, 'reg': reg}
            
            # Diffusion
            if meta['use_ddim']:
                diff = TabularDiffusion(input_dim=meta['dim_original']).to(DEVICE)
                diff.load_state_dict(torch.load(meta['files']['diff_model'], map_location=DEVICE))
                diff.eval()
                self.diff_models[cat] = diff

    def predict_threshold(self, qasm_file, backend, precision):
        """Phase 1: Predict Threshold for a single circuit + config"""
        features = extract_features_comprehensive(Path(qasm_file))
        if not features: return None
        
        # Create row
        row = {
            'file': qasm_file, 'family': 'Unknown',
            'backend': backend, 'precision': precision, 'thresh': 0, 'runtime': 0,
            **features
        }
        df = pd.DataFrame([row])
        df = process_family_feature(df) # Fix: Apply family cleaning
        df['size_bucket'] = pd.cut(df['n_qubits'], bins=[0, 10, 20, 50, 100, 200, 999], labels=['XS','S','M','L','XL','XXL'])
        df['category'] = df.apply(get_circuit_category, axis=1)
        
        cat = df['category'].iloc[0]
        if cat not in self.models: 
            print(f"Skipping: Category '{cat}' not supported.")
            return None
        
        # Preprocess
        X_raw = self.preprocessors[cat].transform(df)
        
        # Predict Class
        with torch.no_grad():
            logits = self.models[cat]['cls'](torch.tensor(X_raw, dtype=torch.float32).to(DEVICE))
            pred_idx = torch.argmax(logits, dim=1).item()
            
        return THRESHOLD_LADDER[pred_idx]

    def predict_runtime(self, qasm_file, backend, precision):
        """Phase 2: Predict Runtime given config"""
        features = extract_features_comprehensive(Path(qasm_file))
        if not features: return None
        
        row = {
            'file': qasm_file, 'family': 'Unknown',
            'backend': backend, 'precision': precision, 'thresh': 0, 'runtime': 0,
            **features
        }
        df = pd.DataFrame([row])
        df = process_family_feature(df) # Fix: Apply family cleaning
        df['size_bucket'] = pd.cut(df['n_qubits'], bins=[0, 10, 20, 50, 100, 200, 999], labels=['XS','S','M','L','XL','XXL'])
        df['category'] = df.apply(get_circuit_category, axis=1)
        
        cat = df['category'].iloc[0]
        if cat not in self.models: return None
        
        # Preprocess
        X_raw = self.preprocessors[cat].transform(df)
        
        # DDIM
        if cat in self.diff_models:
            with torch.no_grad():
                X_tensor = torch.tensor(X_raw, dtype=torch.float32).to(DEVICE)
                latents = self.diff_models[cat].ddim_inversion(X_tensor).cpu().numpy()
            X_rt = np.hstack([X_raw, latents])
        else:
            X_rt = X_raw
            
        # Predict Runtime
        with torch.no_grad():
            rt_log = self.models[cat]['reg'](torch.tensor(X_rt, dtype=torch.float32).to(DEVICE)).item()
            
        return 10**rt_log

# ==========================================
# 4. CLI Entry Point
# ==========================================
if __name__ == "__main__":
    print("Initializing Interactive Predictor...")
    engine = InteractivePredictor()
    print("\nREADY. Enter commands:")
    print("  thresh <file> <backend> <precision>  (e.g., thresh circuits/test.qasm GPU double)")
    print("  run <file> <backend> <precision>     (e.g., run circuits/test.qasm CPU single)")
    print("  quit")
    
    while True:
        try:
            line = input("\n> ").strip().split()
            if not line: continue
            
            cmd = line[0].lower()
            if cmd == "quit": break
            
            if cmd in ["thresh", "run"] and len(line) == 4:
                fname, backend, precision = line[1], line[2], line[3]
                
                if not Path(fname).exists():
                    print(f"Error: File {fname} not found.")
                    continue
                
                if cmd == "thresh":
                    res = engine.predict_threshold(fname, backend, precision)
                    if res: print(f"Predicted Threshold: {res}")
                elif cmd == "run":
                    res = engine.predict_runtime(fname, backend, precision)
                    if res: print(f"Predicted Runtime: {res:.4f}s")
            else:
                print("Invalid command format.")
        except Exception as e:
            print(f"Error: {e}")