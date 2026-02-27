# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import os
from sklearn.metrics import mean_squared_error, r2_score
from model import LSTMModel, GRUModel, GCNGRUModel,GCNLSTMModel
from data import FluxDataProcessor
from config import Config
from data_gen import RandomSiteDataset, SequentialDataset
import random
if not os.path.exists(Config.output_dir):
    os.makedirs(Config.output_dir)
import pickle

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        # Sets the seed for all GPUs.
        torch.cuda.manual_seed_all(seed)
        # For CuDNN backend reproducibility (can slow down training)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    # Optional: Set workers to be deterministic for DataLoader
    def worker_init_fn(worker_id):
        np.random.seed(seed + worker_id)
        random.seed(seed + worker_id)
    return worker_init_fn


def calc_kge(obs, sim):
    if len(obs) == 0: return np.nan
    r = np.corrcoef(obs, sim)[0, 1]
    alpha = np.std(sim) / np.std(obs)
    beta = np.mean(sim) / np.mean(obs)
    kge = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    return kge


def calc_bias(obs, sim):
    return np.mean(sim - obs)


def main():
    worker_init_fn = set_seed(Config.SEED)
    processor = FluxDataProcessor(Config)
    processor.load_and_split_data()
    if Config.model_name == "LSTM":
        model = LSTMModel(vars(Config), Config.lstm_cfg).to(Config.device)
    elif Config.model_name == "GCNGRU":
        num_dyn = Config.dynamic_features_len
        num_static = Config.static_features_len
       
        model = GCNGRUModel(
            num_dyn_vars=num_dyn,
            static_dim=num_static,
            gcn_hidden=16,    
            gru_hidden=64,
            out_size=1,
            device=Config.device
        ).to(Config.device)

    elif Config.model_name == "GCNLSTM":
        num_dyn = Config.dynamic_features_len
        num_static = Config.static_features_len
       
        model = GCNLSTMModel(
            num_dyn_vars=num_dyn,
            static_dim=num_static,
            gcn_hidden=16,    
            lstm_hidden=64,
            out_size=1,
            device=Config.device
        ).to(Config.device)


    elif Config.model_name == "GRU":
        num_dyn = Config.dynamic_features_len
        num_static = Config.static_features_len
        out_size = 1
        gru_hidden =64

        model = GRUModel(
            num_dyn_vars=num_dyn,
            static_dim=num_static,
            gru_hidden=gru_hidden,
            dropout_rate=Config.dropout_rate,
            out_size=out_size,
            device=Config.device
        ).to(Config.device)

    else:
        print("no model")
#============================================train======================================================================
    if os.path.exists(Config.model_path):
        print(f"Found model at {Config.model_path}, skipping training.")
    else:
        print("Begin Training...")

        train_dataset = RandomSiteDataset(
            processor.train_dynamic_list, processor.train_static_list,
            processor, Config.seq_len, Config.niter * Config.batch_size
        )
        train_loader = DataLoader(train_dataset, batch_size=Config.batch_size, shuffle=True, num_workers=4,worker_init_fn=worker_init_fn)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=Config.learning_rate)

        best_val_loss = float('inf')
        patience_counter = 0
        loss_history = []

        val_datasets = []
        for d, s in zip(processor.val_dynamic_list, processor.val_static_list):
            val_datasets.append(SequentialDataset(d, s, processor, Config.seq_len))

        if len(val_datasets) > 0:
            full_val_dataset = torch.utils.data.ConcatDataset(val_datasets)
            val_loader = DataLoader(full_val_dataset, batch_size=Config.batch_size, shuffle=False, num_workers=4,worker_init_fn=worker_init_fn)
        else:
            print("Warning: No validation data available.")
            val_loader = None

        #========================save shap data====================================
        def extract_site_id(site_name):
            parts = site_name.split("_")
            if len(parts) >= 2:
                return parts[1]   # JP-MBF
            else:
                return site_name

        output_data_dir = "/home/xiaoqiyun/fluxdata/R/"
        os.makedirs(output_data_dir, exist_ok=True)
        site_info_path = "/home/xiaoqiyun/fluxdata/select_site_UTC(1).xlsx"
        site_df = pd.read_excel(site_info_path)
        site2igbp = dict(zip(site_df["SITE_ID"], site_df["IGBP"]))
        
        print("Loaded IGBP table, total sites:", len(site2igbp))

        train_dynamic_list = processor.train_dynamic_list
        train_static_list = processor.train_static_list
        
        train_list_path = os.path.join(output_data_dir, "train_list.pkl")
        with open(train_list_path, "wb") as f:
            pickle.dump(train_dynamic_list, f)
        print(f"Saved train_list.pkl to {train_list_path}")
        
        trainstatic_list_path = os.path.join(output_data_dir, "trainstatic_list.pkl")
        with open(trainstatic_list_path, "wb") as f:
            pickle.dump(train_static_list, f)
        print(f"Saved trainstatic_list.pkl to {trainstatic_list_path}")
        
  
        test_dynamic_list = []
        test_static_list = []
        test_igbp = []  
        
        missing_igbp = []
        
        for site_name, (dyn_df, static_val_tuple) in processor.test_data_dict.items(): 
            
            # --- dynamic ---
            if dyn_df is not None:
                test_dynamic_list.append(dyn_df.astype(np.float32))
            else:
                test_dynamic_list.append(None)
             
            site_short = extract_site_id(site_name) 

            # --- static ---
            if static_val_tuple is not None:
                test_static_list.append(static_val_tuple) 
            else:
                test_static_list.append(None)
        
            # --- IGBP ---
            if site_short in site2igbp:
                test_igbp.append(site2igbp[site_short])
            else:
                test_igbp.append(None)
                missing_igbp.append(site_name)
        
        test_igbp = np.array(test_igbp)
        test_list_path = os.path.join(output_data_dir, "test_list.pkl")
        with open(test_list_path, "wb") as f:
            pickle.dump(test_dynamic_list, f)
        print(f"Saved test_list.pkl to {test_list_path}")
        
        teststatic_list_path = os.path.join(output_data_dir, "teststatic_list.pkl")
        with open(teststatic_list_path, "wb") as f:
            pickle.dump(test_static_list, f)
        print(f"Saved teststatic_list.pkl to {teststatic_list_path}")
        
        test_igbp_path = os.path.join(output_data_dir, "test_igbp.npy")
        np.save(test_igbp_path, test_igbp)
        print(f"Saved test_igbp.npy to {test_igbp_path}")
        print("test_igbp shape:", test_igbp.shape)
        print("\n--- Alignment Check ---")
        print("First 10 IGBP:", test_igbp[:10])
        print("First dynamic shape:", 
              None if test_dynamic_list[0] is None else test_dynamic_list[0].shape)
        
        if len(missing_igbp) > 0:
            print("\nWARNING: Missing IGBP for these sites:")
            for s in missing_igbp[:10]:
                print("  ", s)
            print("Total missing:", len(missing_igbp))
        else:
            print("\nAll test sites have valid IGBP.")
        #============================================================================

        val_interval = 2  #10
        for epoch in range(Config.epochs):
            model.train()
            train_loss_accum = 0
            count = 0
            for dyn_input, stat_input, targets in train_loader:
                dyn_input = dyn_input.to(Config.device)  # shape: [Batch, Seq_Len, Dyn_Dim]
                #print(dyn_input.shape)
                stat_input = stat_input.to(Config.device)  # shape: [Batch, Stat_Dim]
                targets = targets.to(Config.device)
                optimizer.zero_grad()
                if Config.model_name == "LSTM":
                    x_batch = torch.cat([dyn_input, stat_input], dim=2)
                    outputs = model(x_batch)
                elif Config.model_name in ["GCNGRU", "GRU", "GCNLSTM"]:
                    outputs = model(dyn_input, stat_input)
                else:
                    print("no model2")

                loss = criterion(outputs, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                
                train_loss_accum += loss.item()
                count += 1
            avg_train_loss = train_loss_accum / count
#==================================================val==================================================================
            if (epoch + 1) % val_interval == 0:
                avg_val_loss = float('inf')

                if val_loader:
                    model.eval()
                    val_loss_accum = 0
                    val_count = 0
                    with torch.no_grad():
                        for dyn_input, stat_input, raw_targets in val_loader:
                            dyn_input = dyn_input.to(Config.device)  # shape: [Batch, Seq_Len, Dyn_Dim]
                            stat_input = stat_input.to(Config.device)  # shape: [Batch, Stat_Dim]
                            raw_targets = raw_targets.to(Config.device)
                            if Config.model_name == "LSTM":
                                x_batch = torch.cat([dyn_input, stat_input], dim=2)
                                outputs_norm = model(x_batch)
                            elif Config.model_name in ["GCNGRU", "GRU", "GCNLSTM"]:
                                outputs_norm = model(dyn_input, stat_input)
                            else:
                                print("no model2")

                            target_mean = processor.data_mean[-1]
                            target_std = processor.data_std[-1]
                            targets_norm = (raw_targets - target_mean) / (target_std + 1e-6)

                            v_loss = criterion(outputs_norm, targets_norm)
                            val_loss_accum += v_loss.item()
                            val_count += 1
                    avg_val_loss = val_loss_accum / val_count

                print(f"Epoch {epoch + 1}: Train Loss={avg_train_loss:.6f}, Val Loss={avg_val_loss:.6f}")
                loss_history.append({'epoch': epoch + 1, 'train_loss': avg_train_loss, 'val_loss': avg_val_loss})

                # Check Early Stopping & Save Model
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    patience_counter = 0
                    
                    
                    torch.save(model.state_dict(), Config.model_path)
                    print(f"\033[92m[Save Model] Best Val Loss: {best_val_loss:.6f}\033[0m")
                else:
                    patience_counter += 1
                    print(f"Early Stopping Counter: {patience_counter}/{Config.patience}")

                if patience_counter >= Config.patience:
                    print("Early stopping triggered.")
                    break

            else:
                # Not a validation epoch, just print Train Loss
                print(f"Epoch {epoch + 1}: Train Loss={avg_train_loss:.6f}")
                loss_history.append({'epoch': epoch + 1, 'train_loss': avg_train_loss, 'val_loss': None})

        # Save logs
        pd.DataFrame(loss_history).to_csv(Config.loss_log_path, index=False)
#=========================================================eval==========================================================
    print("Evaluating...")
    model.load_state_dict(torch.load(Config.model_path))
    model.eval()
    site_metrics = []

    with torch.no_grad():
        for site_name, (test_dyn_arr, test_stat_val) in processor.test_data_dict.items():
            test_ds = SequentialDataset(test_dyn_arr, test_stat_val, processor, Config.seq_len)
            test_loader = DataLoader(test_ds, batch_size=Config.batch_size, shuffle=False)

            all_preds = []
            all_obs = []
            for dyn_input, stat_input, raw_targets in test_loader:
                dyn_input = dyn_input.to(Config.device)  # shape: [Batch, Seq_Len, Dyn_Dim]
                stat_input = stat_input.to(Config.device)  # shape: [Batch, Stat_Dim]
                if Config.model_name == "LSTM":
                    x_batch = torch.cat([dyn_input, stat_input], dim=2)
                    pred_norm = model(x_batch)
                elif Config.model_name in ["GCNGRU", "GRU", "GCNLSTM"]:
                    pred_norm = model(dyn_input, stat_input)

                else:
                    print("no model2")

                pred_norm_np = pred_norm.cpu().numpy().flatten()
                pred_raw = processor.denormalize_target(pred_norm_np)
                all_preds.append(pred_raw)
                all_obs.append(raw_targets.numpy().flatten())

            # Concatenate all batches
            if len(all_preds) == 0: continue
            preds = np.concatenate(all_preds)
            obs = np.concatenate(all_obs)

            result_df = pd.DataFrame({'Observation': obs, 'Prediction': preds})
            result_df.to_csv(os.path.join(Config.output_dir, f"{site_name}_prediction.csv"), index=False)

            r2 = r2_score(obs, preds)
            rmse = np.sqrt(mean_squared_error(obs, preds))
            kge = calc_kge(obs, preds)
            bias = calc_bias(obs, preds)
            site_metrics.append([site_name, r2, kge, rmse, bias])
            print(f"{site_name}: KGE={kge:.3f}, R2={r2:.3f}, RMSE={rmse:.3f}, Bias={bias:.3f}")

    metrics_df = pd.DataFrame(site_metrics, columns=['Site', 'R2', 'KGE', 'RMSE', 'Bias'])
    metrics_df.to_csv(Config.metric_save_path, index=False)
    print("\n===== Median Metrics Across All Sites =====")
    print(f"Median R2   : {metrics_df['R2'].median():.3f}")
    print(f"Median KGE  : {metrics_df['KGE'].median():.3f}")
    print(f"Median RMSE : {metrics_df['RMSE'].median():.3f}")
    print(f"Median Bias : {metrics_df['Bias'].median():.3f}")
    print("Finished.")
#===================================save graph weight==========================================
    if Config.model_name in ["GCNGRU", "GCNLSTM"]:
        print("Saving learned static adjacency matrix...")
        try:
            adj_matrix = model.get_adjacency_matrix()
            adj_matrix_np = adj_matrix.detach().cpu().numpy()
            adj_save_path = os.path.join(Config.output_dir, f"{Config.model_name}_adjacency_matrix.csv")

            adj_df = pd.DataFrame(adj_matrix_np)

            if hasattr(Config, 'dynamic_features'):
                feature_names = Config.dynamic_features
            else:
                print("no")
            if len(feature_names) == adj_df.shape[0]:
                adj_df.columns = feature_names
                adj_df.index = feature_names
                adj_df.to_csv(adj_save_path, index=True, header=True)
                print(f"Successfully saved adjacency matrix with variable names to: {adj_save_path}")
            else:
                adj_df.to_csv(adj_save_path, index=False, header=False)
                print("Warning: Feature count mismatch. Saved adjacency matrix as pure values.")
                print(f"Successfully saved adjacency matrix to: {adj_save_path}")
            
        except AttributeError:
            print(f"Warning: {Config.model_name} does not have a get_adjacency_matrix method.")
        except Exception as e:
            print(f"Error saving adjacency matrix: {e}")


if __name__ == "__main__":
    main()