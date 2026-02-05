"""
Final Optimal Pipeline (Small/Large Only) WITH EXPORT
- Trains Specialist Models for Threshold (Classification) and Runtime (Regression).
- Uses DDIM Inversion for Runtime feature enhancement.
- Scope: RESTRICTED to 'Small' and 'Large' circuit categories only.
- EXPORTS: 'pipeline_manifest.json' for inference.
"""

import json
import numpy as np
import pandas as pd
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import joblib
import math
from pathlib import Path
from sklearn.preprocessing import PowerTransformer, OneHotEncoder
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score, confusion_matrix
from sklearn.compose import ColumnTransformer
from imblearn.over_sampling import SMOTE
from qiskit import QuantumCircuit
import networkx as nx
from networkx.algorithms.approximation import treewidth_min_fill_in
from torch.utils.data import TensorDataset, DataLoader

warnings.filterwarnings('ignore')

# ==========================================
# 1. Configuration
# ==========================================
TARGET_FIDELITY_INPUT = 0.75
USE_DDIM_INVERSION = True

# Global Registry to store metadata for inference export
PIPELINE_MANIFEST = {}

BEST_PARAMS = {
    'Small': {
        'cls': {'hidden_dim': 128, 'n_blocks': 3, 'dropout': 0.243, 'lr': 0.0028, 'batch_size': 32},
        'reg': {'hidden_dim': 384, 'n_blocks': 3, 'dropout': 0.183, 'lr': 0.0007, 'batch_size': 16}
    },
    'Large': {
        'cls': {'hidden_dim': 320, 'n_blocks': 3, 'dropout': 0.484, 'lr': 0.0039, 'batch_size': 16},
        'reg': {'hidden_dim': 512, 'n_blocks': 4, 'dropout': 0.150, 'lr': 0.0005, 'batch_size': 32}
    }
    # Removed HighClifford and All
}

THRESHOLD_LADDER = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ==========================================
# 2. Architectures
# ==========================================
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
        
    def forward(self, x):
        batch_size = x.shape[0]
        t = torch.randint(0, self.num_timesteps, (batch_size,), device=DEVICE).long()
        noise = torch.randn_like(x)
        alpha_bar = self.alphas_cumprod[t].view(-1, 1)
        x_noisy = torch.sqrt(alpha_bar) * x + torch.sqrt(1 - alpha_bar) * noise
        t_in = t.float().view(-1, 1) / self.num_timesteps
        x_in = torch.cat([x_noisy, t_in], dim=1)
        pred_noise = self.net(x_in)
        return F.mse_loss(pred_noise, noise)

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

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha; self.gamma = gamma
    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce)
        return (((1 - pt) ** self.gamma) * ce).mean()

# ==========================================
# 3. Feature Extraction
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
        G = nx.Graph()
        G.add_nodes_from(range(num_qubits))
        G.add_edges_from(edges)
        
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

        depth = circuit.depth()
        vol = max(1, num_qubits * depth)
        safe_gates = max(1, n_gates)
        safe_qubits = max(1, num_qubits)
        
        return {
            'target_fidelity': TARGET_FIDELITY_INPUT,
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

# ==========================================
# 4. Utilities
# ==========================================
def get_circuit_category(row):
    if row['n_qubits'] >= 100: return 'Large'
    if row['n_qubits'] <= 20: return 'Small'
    if row['clifford_ratio'] >= 0.9: return 'HighClifford'
    return 'All'

def process_family_feature(df):
    top_families = df['family'].value_counts().nlargest(10).index.tolist()
    df['family_clean'] = df['family'].apply(lambda x: x if x in top_families else 'Other')
    return df

class EvaluationEngine:
    @staticmethod
    def print_reports(y_true_cls, y_pred_cls, y_true_reg, y_pred_reg, category):
        y_true_v = [THRESHOLD_LADDER[i] for i in y_true_cls]
        y_pred_v = [THRESHOLD_LADDER[i] for i in y_pred_cls]
        s_cls = []
        for t, p in zip(y_true_v, y_pred_v):
            if p < t: s_cls.append(0.0)
            else: s_cls.append(2.0 ** (-abs(THRESHOLD_LADDER.index(p) - THRESHOLD_LADDER.index(t))))
        
        y_true_r = np.maximum(y_true_reg, 1e-9)
        y_pred_r = np.maximum(y_pred_reg, 1e-9)
        s_reg = np.mean(np.minimum(y_pred_r / y_true_r, y_true_r / y_pred_r))
        
        print(f"\n--- REPORT: {category} ---")
        print(f"Threshold Score: {np.mean(s_cls):.4f} | Acc: {accuracy_score(y_true_cls, y_pred_cls):.2%}")
        print(f"Runtime Score  : {s_reg:.4f} | MAE: {mean_absolute_error(y_true_r, y_pred_r):.4f}")

# ==========================================
# 5. Training Logic
# ==========================================
def train_specialist(category, df_train, feature_cols, cat_cols):
    print(f"\n{'='*40}")
    print(f"SPECIALIST: {category} (N={len(df_train)})")
    print(f"{'='*40}")
    
    df_train = df_train.reset_index(drop=True)
    params = BEST_PARAMS[category]
    t2i = {t: i for i, t in enumerate(sorted(THRESHOLD_LADDER))}
    
    # 1. Preprocessing
    preprocessor = ColumnTransformer(transformers=[
        ('num', PowerTransformer(method='yeo-johnson'), feature_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ])
    
    X_feats_all = preprocessor.fit_transform(df_train)
    y_cls_raw = df_train['thresh'].map(t2i).values
    y_reg_raw = np.log10(df_train['runtime'].values + 1e-9)
    
    # Input Dimensions
    dim_original = X_feats_all.shape[1]
    
    # 2. Diffusion (Optional)
    diff_model = None
    if USE_DDIM_INVERSION:
        print("-> Training Diffusion Model...")
        diff_model = TabularDiffusion(input_dim=dim_original).to(DEVICE)
        diff_opt = optim.AdamW(diff_model.parameters(), lr=1e-3)
        diff_loader = DataLoader(TensorDataset(torch.tensor(X_feats_all, dtype=torch.float32).to(DEVICE)), batch_size=64, shuffle=True)
        diff_model.train()
        for epoch in range(200):
            for (batch,) in diff_loader:
                diff_opt.zero_grad()
                diff_model(batch).backward()
                diff_opt.step()
        
        diff_model.eval()
        with torch.no_grad():
            X_latents = diff_model.ddim_inversion(torch.tensor(X_feats_all, dtype=torch.float32).to(DEVICE)).cpu().numpy()
        X_runtime_feats = np.hstack([X_feats_all, X_latents])
    else:
        X_runtime_feats = X_feats_all
    
    dim_runtime = X_runtime_feats.shape[1]

    # 3. CV Evaluation
    kf = KFold(n_splits=5 if len(df_train)>=10 else 2, shuffle=True, random_state=SEED)
    preds_cls, preds_reg = np.zeros(len(df_train), dtype=int), np.zeros(len(df_train))
    
    for tr, val in kf.split(X_feats_all):
        # CLS
        X_tr_c, y_tr_c = X_feats_all[tr], y_cls_raw[tr]
        X_val_c = torch.tensor(X_feats_all[val], dtype=torch.float32).to(DEVICE)
        
        try:
            k = min(np.min(np.bincount(y_tr_c)) - 1, 3)
            if k > 0: X_tr_c, y_tr_c = SMOTE(k_neighbors=k, random_state=SEED).fit_resample(X_tr_c, y_tr_c)
        except: pass
        
        m_cls = DynamicResNet(X_tr_c.shape[1], len(THRESHOLD_LADDER), 
                              params['cls']['hidden_dim'], params['cls']['n_blocks'], params['cls']['dropout']).to(DEVICE)
        o_cls = optim.AdamW(m_cls.parameters(), lr=params['cls']['lr'])
        for _ in range(100):
            o_cls.zero_grad()
            F.cross_entropy(m_cls(torch.tensor(X_tr_c, dtype=torch.float32).to(DEVICE)), 
                            torch.tensor(y_tr_c, dtype=torch.long).to(DEVICE)).backward()
            o_cls.step()
        
        m_cls.eval()
        with torch.no_grad(): preds_cls[val] = torch.argmax(m_cls(X_val_c), dim=1).cpu().numpy()
        
        # REG
        X_tr_r, y_tr_r = X_runtime_feats[tr], y_reg_raw[tr]
        X_val_r = torch.tensor(X_runtime_feats[val], dtype=torch.float32).to(DEVICE)
        
        m_reg = DynamicResNet(X_tr_r.shape[1], 1, 
                              params['reg']['hidden_dim'], params['reg']['n_blocks'], params['reg']['dropout']).to(DEVICE)
        o_reg = optim.AdamW(m_reg.parameters(), lr=params['reg']['lr'])
        crit = nn.HuberLoss(delta=1.0)
        for _ in range(100):
            o_reg.zero_grad()
            crit(m_reg(torch.tensor(X_tr_r, dtype=torch.float32).to(DEVICE)).squeeze(), 
                 torch.tensor(y_tr_r, dtype=torch.float32).to(DEVICE)).backward()
            o_reg.step()
            
        m_reg.eval()
        with torch.no_grad(): preds_reg[val] = m_reg(X_val_r).squeeze().cpu().numpy()

    EvaluationEngine.print_reports(y_cls_raw, preds_cls, np.power(10, y_reg_raw), np.power(10, preds_reg), category)

    # 4. Final Training & Saving
    print("-> Saving Artifacts...")
    
    # Save Preprocessor
    joblib.dump(preprocessor, f"model_{category}_preprocessor.pkl")
    
    # Save Diffusion
    if USE_DDIM_INVERSION:
        torch.save(diff_model.state_dict(), f"model_{category}_diffusion.pth")
    
    # Save CLS
    m_cls = DynamicResNet(dim_original, len(THRESHOLD_LADDER), 
                          params['cls']['hidden_dim'], params['cls']['n_blocks'], params['cls']['dropout']).to(DEVICE)
    o_cls = optim.AdamW(m_cls.parameters(), lr=params['cls']['lr'])
    try: X_fin, y_fin = SMOTE(k_neighbors=min(np.min(np.bincount(y_cls_raw))-1, 3)).fit_resample(X_feats_all, y_cls_raw)
    except: X_fin, y_fin = X_feats_all, y_cls_raw
    for _ in range(150):
        o_cls.zero_grad()
        F.cross_entropy(m_cls(torch.tensor(X_fin, dtype=torch.float32).to(DEVICE)), 
                        torch.tensor(y_fin, dtype=torch.long).to(DEVICE)).backward()
        o_cls.step()
    torch.save(m_cls.state_dict(), f"model_{category}_cls.pth")
    
    # Save REG
    m_reg = DynamicResNet(dim_runtime, 1, 
                          params['reg']['hidden_dim'], params['reg']['n_blocks'], params['reg']['dropout']).to(DEVICE)
    o_reg = optim.AdamW(m_reg.parameters(), lr=params['reg']['lr'])
    for _ in range(150):
        o_reg.zero_grad()
        nn.HuberLoss()(m_reg(torch.tensor(X_runtime_feats, dtype=torch.float32).to(DEVICE)).squeeze(), 
                       torch.tensor(y_reg_raw, dtype=torch.float32).to(DEVICE)).backward()
        o_reg.step()
    torch.save(m_reg.state_dict(), f"model_{category}_reg.pth")
    
    # 5. REGISTER METADATA FOR INFERENCE
    PIPELINE_MANIFEST[category] = {
        "dim_original": int(dim_original),
        "dim_runtime": int(dim_runtime),
        "use_ddim": USE_DDIM_INVERSION,
        "features_num": feature_cols,
        "features_cat": cat_cols,
        "params": params,
        "files": {
            "preprocessor": f"model_{category}_preprocessor.pkl",
            "cls_model": f"model_{category}_cls.pth",
            "reg_model": f"model_{category}_reg.pth",
            "diff_model": f"model_{category}_diffusion.pth" if USE_DDIM_INVERSION else None
        }
    }

# ==========================================
# 6. Main
# ==========================================
def main():
    base_dir = Path(__file__).parent
    data_path = base_dir / 'data' / 'hackathon_public.json'
    circuits_dir = base_dir / 'circuits'
    
    with open(data_path) as f: data = json.load(f)
    meta_map = {c['file']: c for c in data.get('circuits', [])}
    rows = []
    
    print(f"Extracting Features (Target Fidelity = {TARGET_FIDELITY_INPUT})...")
    for res in data['results']:
        if res['status'] != 'ok': continue
        fpath = circuits_dir / res['file']
        if not fpath.exists(): 
            found = list(circuits_dir.rglob(res['file']))
            if found: fpath = found[0]
            else: continue
            
        feats = extract_features_comprehensive(fpath)
        if not feats: continue
        
        thresh = 256
        for s in sorted(res['threshold_sweep'], key=lambda x: x['threshold']):
            if s.get('p_return_zero', 0) >= TARGET_FIDELITY_INPUT:
                thresh = s['threshold']; break
        
        if 'forward' in res and 'run_wall_s' in res['forward']:
            rows.append({
                'file': res['file'],
                'family': meta_map.get(res['file'], {}).get('family', 'Unknown'),
                'backend': res['backend'], 
                'precision': res['precision'],
                'thresh': thresh, 
                'runtime': res['forward']['run_wall_s'], 
                **feats
            })
            
    df = pd.DataFrame(rows)
    df = process_family_feature(df)
    
    df['size_bucket'] = pd.cut(df['n_qubits'], bins=[0, 10, 20, 50, 100, 200, 999], labels=['XS','S','M','L','XL','XXL'])
    df['category'] = df.apply(get_circuit_category, axis=1)
    
    cat_cols = ['backend', 'precision', 'family_clean', 'size_bucket']
    excludes = ['file', 'family', 'thresh', 'runtime', 'category', 'size_bucket', 
                'backend', 'precision', 'family_clean']
    
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in excludes]
    
    print(f"\nNumeric Features ({len(num_cols)}): {num_cols[:5]} ...")
    
    # Run only for Small and Large
    for cat in ['Small', 'Large']:
        df_cat = df[df['category'] == cat]
        if len(df_cat) < 5: df_cat = df # Fallback
        train_specialist(cat, df_cat, num_cols, cat_cols)
        
    # EXPORT MANIFEST
    print("\n-> Exporting Pipeline Manifest...")
    with open("pipeline_manifest.json", "w") as f:
        json.dump(PIPELINE_MANIFEST, f, indent=4)
    print("-> Done. Pipeline ready for inference.")

if __name__ == '__main__':
    main()