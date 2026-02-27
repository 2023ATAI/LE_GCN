#import os
#import pickle
#import numpy as np
#import torch
#import shap
#import matplotlib.pyplot as plt
#import random
#from config import Config
#from model import LSTMModel, GRUModel, GCNGRUModel, GCNLSTMModel
#
## ------------------- Setup & Config -------------------
#num_dyn = Config.dynamic_features_len
#num_static = Config.static_features_len
#torch.backends.cudnn.enabled = False
#
#data_dir = "/home/fluxdata/R1/"
#train_list_path = os.path.join(data_dir, "train_list.pkl")
#trainstatic_list_path = os.path.join(data_dir, "trainstatic_list.pkl")
#test_list_path = os.path.join(data_dir, "test_list.pkl")
#teststatic_list_path = os.path.join(data_dir, "teststatic_list.pkl")
#
#model_path = "/home/fluxdata/R1/LSTM/best_lstm_model_zscore.pth"
#output_dir = "/home/fluxdata/R1/LSTM/"
#os.makedirs(output_dir, exist_ok=True)
#scaler_path = os.path.join(output_dir, "scaler_params_zscore.npz")
#
#seq_len = 365
#N_background = 1024
#max_explain_samples = 600
#random_seed = 7998
#rng = np.random.default_rng(random_seed)
#
#base_feature_names = [
#    'TA_F', 'SW_IN_F', 'LW_IN_F', 'PA_F', 'P_F', 'WS_F',
#    'H_F_MDS','LAI_HV', 'LAI_LV',  'CLAY',  'SAND','q','Rn', 'SWC_F_MDS'
#]
#
#device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
#
## ------------------- Load Scaler Params -------------------
#if os.path.exists(scaler_path):
#    print(f"Loading scaler params from {scaler_path}...")
#    scaler_params = np.load(scaler_path)
#  
#    input_mean = scaler_params['mean'][:num_dyn].astype(np.float32)
#    input_std = scaler_params['std'][:num_dyn].astype(np.float32)
#    target_std = scaler_params['std'][-1].astype(np.float32)
#else:
#    raise FileNotFoundError(f"Scaler params not found at {scaler_path}. SHAP requires normalization constants.")
#
## ------------------- Utility -------------------
#def load_pickle(path):
#    with open(path, "rb") as f:
#        return pickle.load(f)
#
## ------------------- Background Sample (Normalized) -------------------
#def sample_background_windows(train_list, trainstatic_list, seq_len, n_samples, rng, n_static, i_mean, i_std):
#    windows = []
#    valid_sites = []
#    NUM_TRUE_STATIC = 2
#    
#    for i in range(len(train_list)):
#        dyn = train_list[i]
#        stat_raw = trainstatic_list[i]
#        if dyn is None or dyn.shape[0] < seq_len + 1: continue
#        if stat_raw is None or not isinstance(stat_raw, tuple): continue
#        valid_sites.append(i)
#
#    while len(windows) < n_samples:
#        si = rng.choice(valid_sites)
#        dyn = train_list[si]
#        stat_raw = trainstatic_list[si]
#        
#        max_t = dyn.shape[0] - seq_len
#        t0 = int(rng.integers(0, max_t + 1))
#
#        win_dyn_raw = dyn[t0:t0+seq_len, :num_dyn].astype(np.float32)
#        win_dyn_norm = (win_dyn_raw - i_mean) / (i_std + 1e-6)
#        
#        true_static_base = stat_raw[0].astype(np.float32)
#        lai_seq_full = stat_raw[1].astype(np.float32)
#        true_static_seq = np.repeat(true_static_base[None, :], seq_len, axis=0)
#        lai_seq_clip = lai_seq_full[t0:t0 + seq_len, :]
#        win_stat = np.concatenate([true_static_seq, lai_seq_clip], axis=-1)
#        
#        if np.isnan(win_dyn_norm).any() or np.isnan(win_stat).any():
#            continue
#
#        win = np.concatenate([win_dyn_norm, win_stat], axis=-1)
#        windows.append(win)
#    return np.stack(windows, axis=0)
#
## ------------------- Build X_explain (Normalized) -------------------
#def build_X_explain_from_test(test_list, test_static_list, seq_len, max_samples, n_static, i_mean, i_std):
#    samples = []
#    NUM_TRUE_STATIC = 2
#    for i, dyn in enumerate(test_list):
#        stat_raw = test_static_list[i]
#        if dyn is None or dyn.shape[0] < seq_len: continue
#        if stat_raw is None or not isinstance(stat_raw, tuple): continue
#
#        found = False
#        for t_start in range(dyn.shape[0] - seq_len + 1):
#    
#            win_dyn_raw = dyn[t_start:t_start + seq_len, :num_dyn].astype(np.float32)
#            if np.isnan(win_dyn_raw).any(): continue
#            win_dyn_norm = (win_dyn_raw - i_mean) / (i_std + 1e-6)
#
#   
#            true_static_base = stat_raw[0].astype(np.float32)
#            lai_seq_full = stat_raw[1].astype(np.float32)
#            true_static_seq = np.repeat(true_static_base[None, :], seq_len, axis=0)
#            lai_seq_clip = lai_seq_full[t_start:t_start + seq_len, :]
#            win_stat = np.concatenate([true_static_seq, lai_seq_clip], axis=-1)
#            
#            if np.isnan(win_stat).any(): continue
#
#            samples.append(np.concatenate([win_dyn_norm, win_stat], axis=-1))
#            found = True
#            break
#        
#        if len(samples) >= max_samples: break
#
#    return np.stack(samples, axis=0)
#
## ------------------- Main Pipeline -------------------
#print("Loading data lists...")
#train_list = load_pickle(train_list_path)
#trainstatic_list = load_pickle(trainstatic_list_path)
#test_list = load_pickle(test_list_path)
#teststatic_list = load_pickle(teststatic_list_path)
#
#print("Building Normalized X_explain and Background...")
#X_explain_np = build_X_explain_from_test(test_list, teststatic_list, seq_len, max_explain_samples, num_static, input_mean, input_std)
#background_np = sample_background_windows(train_list, trainstatic_list, seq_len, N_background, rng, num_static, input_mean, input_std)
#
#X_explain = torch.tensor(X_explain_np, dtype=torch.float32).to(device)
#background = torch.tensor(background_np, dtype=torch.float32).to(device)
#
## ------------------- Load Model -------------------
##model = GCNGRUModel(num_dyn_vars=num_dyn, static_dim=num_static, gcn_hidden=64, gru_hidden=128, out_size=1, device=device).to(device)
#model = LSTMModel(vars(Config), Config.lstm_cfg).to(Config.device)
#model.load_state_dict(torch.load(model_path, map_location=device))
#model.eval()
#
## ------------------- Wrapper -------------------
#class ModelWrapper(torch.nn.Module):
#    def __init__(self, model, n_dyn, n_static):
#        super().__init__()
#        self.model = model
#        self.n_dyn = n_dyn
#        self.n_static = n_static
#
#    def forward(self, x):
#        if isinstance(x, np.ndarray):
#            x = torch.tensor(x, dtype=torch.float32)
#        x = x.to(next(self.model.parameters()).device)
#        
#       
#        x_dyn = x[:, :, :self.n_dyn]
#        x_static = x[:, :, self.n_dyn:self.n_dyn+self.n_static]
#        #return self.model(x_dyn, x_static)
#        #######LSTM use
#        x_all = torch.cat([x_dyn, x_static], dim=2)
#        return self.model(x_all)
#        ##############
#wrapper_model = ModelWrapper(model, n_dyn=num_dyn, n_static=num_static)
#
## ------------------- SHAP Loop -------------------
#igbp_labels = np.load("/home/xiaoqiyun/fluxdata/R1/test_igbp.npy")
#explainer = shap.GradientExplainer(wrapper_model, background)
#unique_igbp = sorted(np.unique(igbp_labels))
#
#for igbp in unique_igbp:
#    idx = np.where(igbp_labels == igbp)[0]
#    if len(idx) < 2: continue
#    
#    print(f"\nProcessing IGBP = {igbp}, samples = {len(idx)}")
#    X_sub = X_explain[idx]
#    
#
#    shap_values = explainer.shap_values(X_sub)
#    if isinstance(shap_values, list): shap_values = shap_values[0]
#    
#
#    shap_values = np.array(shap_values) * target_std
#
#    B, T, F = shap_values.shape
#    shap_flat = shap_values.reshape(B * T, F)
#    X_flat = X_sub.cpu().numpy().reshape(B * T, F)
#
#    # 1. Bar Plot
#    mean_abs = np.mean(np.abs(shap_flat), axis=0)
#    sorted_idx = np.argsort(-mean_abs)
#    plt.figure(figsize=(5, 6))
#    plt.barh(np.arange(len(sorted_idx)), mean_abs[sorted_idx][::-1])
#    plt.yticks(np.arange(len(sorted_idx)), [base_feature_names[i] for i in sorted_idx][::-1])
#    plt.xlabel("mean(|SHAP value|) [$W/m^2$]")
#    plt.title(f"Feature Importance (IGBP={igbp})")
#    plt.tight_layout()
#    plt.savefig(os.path.join(output_dir, f"feature_importance_{igbp}.png"), dpi=300)
#    plt.close()
#
#    # 2. Summary Plot
#    plt.figure(figsize=(8, 10))
#    shap.summary_plot(shap_flat, X_flat, feature_names=base_feature_names, show=False)
#    plt.title(f"SHAP Summary (IGBP={igbp})")
#    plt.savefig(os.path.join(output_dir, f"shap_summary_{igbp}.png"), dpi=300)
#    plt.close()
#
#print("SHAP analysis completed.")

###############################GLOBAL SHAP#################################
import os
import pickle
import numpy as np
import torch
import shap
import matplotlib.pyplot as plt
import random
from config import Config
from model import LSTMModel, GRUModel, GCNGRUModel, GCNLSTMModel

# ------------------- Setup & Config -------------------
num_dyn = Config.dynamic_features_len
num_static = Config.static_features_len
torch.backends.cudnn.enabled = False

data_dir = "/home/fluxdata/R/"
train_list_path = os.path.join(data_dir, "train_list.pkl")
trainstatic_list_path = os.path.join(data_dir, "trainstatic_list.pkl")
test_list_path = os.path.join(data_dir, "test_list.pkl")
teststatic_list_path = os.path.join(data_dir, "teststatic_list.pkl")
data_di = "/home/fluxdata/R/LSTM/"
model_path = "/home/fluxdata/R/LSTM/best_lstm_model_zscore.pth"
output_dir = "/home/fluxdata/R/LSTM/Global_SHAP/"
os.makedirs(output_dir, exist_ok=True)
scaler_path = os.path.join(data_di, "scaler_params_zscore.npz")

seq_len = 365
N_background = 1024
max_explain_samples = 600
random_seed = 7998
rng = np.random.default_rng(random_seed)

base_feature_names = [
    'TA_F', 'SW_IN_F', 'LW_IN_F', 'PA_F', 'P_F', 'WS_F',
    'H_F_MDS','SWC_F_MDS', 'LAI_HV', 'LAI_LV',  'CLAY',  'SAND','Rn', 'Tmax','Tmin','RH'
]

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ------------------- Load Scaler Params -------------------
if os.path.exists(scaler_path):
    print(f"Loading scaler params from {scaler_path}...")
    scaler_params = np.load(scaler_path)
    input_mean = scaler_params['mean'][:num_dyn].astype(np.float32)
    input_std = scaler_params['std'][:num_dyn].astype(np.float32)

    target_std = scaler_params['std'][-1].astype(np.float32)
else:
    raise FileNotFoundError(f"Scaler params not found at {scaler_path}.")

# ------------------- Utility & Loading -------------------
def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def sample_background_windows(train_list, trainstatic_list, seq_len, n_samples, rng, n_static, i_mean, i_std):
    windows = []
    valid_sites = [i for i, d in enumerate(train_list) if d is not None and d.shape[0] > seq_len]
    
    while len(windows) < n_samples:
        si = rng.choice(valid_sites)
        dyn = train_list[si]
        stat_raw = trainstatic_list[si]
        max_t = dyn.shape[0] - seq_len
        t0 = int(rng.integers(0, max_t + 1))
        
        win_dyn_norm = (dyn[t0:t0+seq_len, :num_dyn] - i_mean) / (i_std + 1e-6)
        true_static_seq = np.repeat(stat_raw[0][None, :], seq_len, axis=0)
        win_stat = np.concatenate([true_static_seq, stat_raw[1][t0:t0+seq_len, :]], axis=-1)
        
        if np.isnan(win_dyn_norm).any() or np.isnan(win_stat).any(): continue
        windows.append(np.concatenate([win_dyn_norm, win_stat], axis=-1))
    return np.stack(windows, axis=0)

# ------------------- Build Global X_explain -------------------
def build_X_explain_global(test_list, test_static_list, seq_len, max_samples, i_mean, i_std):
    samples = []
    for i, dyn in enumerate(test_list):
        if len(samples) >= max_samples: break
        stat_raw = test_static_list[i]
        if dyn is None or dyn.shape[0] < seq_len: continue
        

        win_dyn_norm = (dyn[:seq_len, :num_dyn] - i_mean) / (i_std + 1e-6)
        true_static_seq = np.repeat(stat_raw[0][None, :], seq_len, axis=0)
        win_stat = np.concatenate([true_static_seq, stat_raw[1][:seq_len, :]], axis=-1)
        
        if not np.isnan(win_dyn_norm).any():
            samples.append(np.concatenate([win_dyn_norm, win_stat], axis=-1))
    return np.stack(samples, axis=0)

print("Preparing data...")
train_list = load_pickle(train_list_path)
trainstatic_list = load_pickle(trainstatic_list_path)
test_list = load_pickle(test_list_path)
teststatic_list = load_pickle(teststatic_list_path)

X_explain_np = build_X_explain_global(test_list, teststatic_list, seq_len, max_explain_samples, input_mean, input_std)
background_np = sample_background_windows(train_list, trainstatic_list, seq_len, N_background, rng, num_static, input_mean, input_std)

X_explain = torch.tensor(X_explain_np, dtype=torch.float32).to(device)
background = torch.tensor(background_np, dtype=torch.float32).to(device)


#model = GCNLSTMModel(num_dyn_vars=num_dyn, static_dim=num_static, gcn_hidden=64, lstm_hidden=128, out_size=1, device=device).to(device)
#model = GRUModel(num_dyn_vars=num_dyn, static_dim=num_static, gru_hidden=128, out_size=1, device=device).to(device)
model = LSTMModel(vars(Config), Config.lstm_cfg).to(Config.device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# ------------------- Wrapper -------------------
class ModelWrapper(torch.nn.Module):
    def __init__(self, model, n_dyn, n_static):
        super().__init__()
        self.model = model
        self.n_dyn = n_dyn
        self.n_static = n_static

    def forward(self, x):
        if isinstance(x, np.ndarray):
            x = torch.tensor(x, dtype=torch.float32)
        x = x.to(next(self.model.parameters()).device)
        
       
        x_dyn = x[:, :, :self.n_dyn]
        x_static = x[:, :, self.n_dyn:self.n_dyn+self.n_static]
        #return self.model(x_dyn, x_static)
        #######LSTM use
        x_all = torch.cat([x_dyn, x_static], dim=2)
        return self.model(x_all)
        ##############
wrapper_model = ModelWrapper(model, n_dyn=num_dyn, n_static=num_static)

# ------------------- Global SHAP Calculation -------------------
print(f"Calculating SHAP for all samples (N={X_explain.shape[0]})...")
explainer = shap.GradientExplainer(wrapper_model, background)
shap_values = explainer.shap_values(X_explain)

if isinstance(shap_values, list): shap_values = shap_values[0]


shap_values = np.array(shap_values) * target_std


B, T, F = shap_values.shape
shap_flat = shap_values.reshape(B * T, F)
X_flat = X_explain.cpu().numpy().reshape(B * T, F)

# ------------------- Global Visualization -------------------
print("Generating Global Plots...")


mean_abs = np.mean(np.abs(shap_flat), axis=0)
sorted_idx = np.argsort(mean_abs)

plt.figure(figsize=(4, 8))

plt.barh(np.arange(len(sorted_idx)), mean_abs[sorted_idx], color='darkgray') 
plt.yticks(np.arange(len(sorted_idx)), [base_feature_names[i] for i in sorted_idx])
plt.xlabel("mean(|SHAP value|) [Target Unit]")
plt.title("Overall Feature Importance")


plt.grid(axis='x', linestyle='--', alpha=0.3) 

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "global_feature_importance.png"), dpi=300)
plt.close()


if shap_flat.shape[0] > 5000:
    idx = np.random.choice(shap_flat.shape[0], 5000, replace=False)
    shap_plot = shap_flat[idx]
    X_plot = X_flat[idx]
else:
    shap_plot = shap_flat
    X_plot = X_flat



plt.figure(figsize=(10, 10))

shap.summary_plot(shap_plot, X_plot, feature_names=base_feature_names, show=False)
plt.title("Global SHAP Summary (All Samples & Time-steps)")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "global_shap_summary.png"), dpi=300)
plt.close()

print(f"Global SHAP analysis completed. Results saved in: {output_dir}")