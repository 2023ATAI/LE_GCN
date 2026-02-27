# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import os
import glob
class FluxDataProcessor:
    def __init__(self, config):
        self.cfg = config
        self.TRUE_STATIC_COLS = self.cfg.static_features[:2]  # DEM, CLAY, SILT, SAND[:4]
        self.LAI_COLS = self.cfg.static_features[2:]         # LAI_HV, LAI_LV[4:] 
        self.train_dynamic_list = []
        self.train_static_list = [] # Stores (true_static_base, lai_sequence)
        self.val_dynamic_list = []
        self.val_static_list = []   # Stores (true_static_base, lai_sequence_clip)
        self.test_data_dict = {}
        self.data_mean = None
        self.data_std = None

    def load_and_split_data(self):
        if os.path.exists(self.cfg.scaler_path) and os.path.exists(self.cfg.model_path):
            print(f"Loading existing scaler params from {self.cfg.scaler_path}")
            params = np.load(self.cfg.scaler_path)
            self.data_mean = params['mean']
            self.data_std = params['std']

        print("Reading CSV files...")
        csv_files = glob.glob(os.path.join(self.cfg.data_dir, "*.csv"))
        all_train_dynamic_values = []

        for file in csv_files:
            site_name = os.path.basename(file).split('.')[0]
            try:
                df = pd.read_csv(file)
                
                # Fill NaNs
                dynamic_df = df[self.cfg.all_dynamic_cols].copy().ffill().bfill()
                true_static_df = df[self.TRUE_STATIC_COLS].copy().ffill().bfill()
                lai_df = df[self.LAI_COLS].copy().ffill().bfill()

                # Check data length
                total_needed = self.cfg.seq_len + self.cfg.val_days + self.cfg.test_days
                if len(dynamic_df) <= total_needed:
                    continue

                test_start_idx = len(dynamic_df) - self.cfg.test_days
                true_static_base = true_static_df.iloc[0].values 
                
                # 1. Test Data
                test_context = dynamic_df.iloc[test_start_idx - self.cfg.seq_len:].values

                test_lai_seq = lai_df.iloc[test_start_idx - self.cfg.seq_len:].values 
                self.test_data_dict[site_name] = (test_context, (true_static_base, test_lai_seq))

                # 2. Validation Data
                val_end_idx = test_start_idx
                val_start_idx = val_end_idx - self.cfg.val_days

                # We need seq_len context for validation as well
                val_context_df = dynamic_df.iloc[val_start_idx - self.cfg.seq_len: val_end_idx]
                self.val_dynamic_list.append(val_context_df.values)

                val_lai_seq = lai_df.iloc[val_start_idx - self.cfg.seq_len: val_end_idx].values
                self.val_static_list.append((true_static_base, val_lai_seq))

                # 3. Train Data
                train_df = dynamic_df.iloc[:val_start_idx]
                self.train_dynamic_list.append(train_df.values)
                train_lai_seq = lai_df.iloc[:val_start_idx].values
                self.train_static_list.append((true_static_base, train_lai_seq))

                all_train_dynamic_values.append(train_df.values)

            except Exception as e:
                print(f"Error reading {file}: {e}")

        if self.data_mean is None:
            print("Calculating Normalization Stats (Z-Score)...")
            all_data_concat = np.concatenate(all_train_dynamic_values, axis=0)

            self.data_mean = np.mean(all_data_concat, axis=0)
            self.data_std = np.std(all_data_concat, axis=0)
            self.data_std[self.data_std == 0] = 1.0

            np.savez(self.cfg.scaler_path, mean=self.data_mean, std=self.data_std)
            print("Normalization stats saved.")

    def denormalize_target(self, norm_value):
        target_mean = self.data_mean[-1]
        target_std = self.data_std[-1]
        raw_value = norm_value * target_std + target_mean
        return raw_value


# -*- coding: utf-8 -*-
#---------------------------------------zidingyitraintest--------------------------------------
#import pandas as pd
#import numpy as np
#import os
#import glob
#class FluxDataProcessor:
#    def __init__(self, config):
#        self.cfg = config
#        self.TRUE_STATIC_COLS = self.cfg.static_features[:4]
#        self.LAI_COLS = self.cfg.static_features[4:]
#        self.train_dynamic_list = []
#        self.train_static_list = [] 
#        self.val_dynamic_list = []
#        self.val_static_list = []   
#        self.test_data_dict = {}
#        self.data_mean = None
#        self.data_std = None

#    def load_and_split_data(self):
#        print("Loading data: Train = All - (Val + Test)...")
#        all_files = glob.glob(os.path.join(self.cfg.data_dir, "*.csv"))
#        all_files_set = set([os.path.abspath(f) for f in all_files])
        
#        if len(all_files_set) == 0:
#            raise ValueError(f"No .csv files found in {self.cfg.data_dir}")

#        val_site_names = self.cfg.val_sites if hasattr(self.cfg, 'val_sites') else []
#        test_site_names = self.cfg.test_sites if hasattr(self.cfg, 'test_sites') else []

#        def resolve_paths(short_names, set_name):
#            resolved_paths = set()
#            for name in short_names:
#                pattern = os.path.join(self.cfg.data_dir, f"*{name}*.csv")
#                matches = glob.glob(pattern)
                
#                if len(matches) == 0:
#                    print(f"Warning: Site '{name}' defined in {set_name} not found.")
#                    continue
#                if len(matches) > 1:
#                    print(f"Warning: Multiple files found for '{name}', using first: {os.path.basename(matches[0])}")

#                resolved_paths.add(os.path.abspath(matches[0]))
#            return resolved_paths

#        val_files_set = resolve_paths(val_site_names, "val_sites")
#        test_files_set = resolve_paths(test_site_names, "test_sites")

#        train_files_set = all_files_set - val_files_set - test_files_set

#        train_files = sorted(list(train_files_set))
#        val_files = sorted(list(val_files_set))
#        test_files = sorted(list(test_files_set))

#        print(f"Total files found: {len(all_files_set)}")
#        print(f"Train files (Rest): {len(train_files)}")
#        print(f"Val files (Manual): {len(val_files)}")
#        print(f"Test files (Manual):{len(test_files)}")

#        def process_file_path(file_path):
#            try:
#                df = pd.read_csv(file_path)
#                dynamic_df = df[self.cfg.all_dynamic_cols].copy().ffill().bfill()
#                true_static_df = df[self.TRUE_STATIC_COLS].copy().ffill().bfill()
#                lai_df = df[self.LAI_COLS].copy().ffill().bfill()

#                if len(dynamic_df) <= self.cfg.seq_len:
#                    return None
                
#                true_static_base = true_static_df.iloc[0].values
#                return dynamic_df, true_static_base, lai_df
#            except Exception as e:
#                print(f"Error reading {os.path.basename(file_path)}: {e}")
#                return None

#        all_train_dynamic_values = [] 
#        for fpath in train_files:
#            res = process_file_path(fpath)
#            if res is None: continue
#            dyn_df, stat_base, lai_df = res
            
#            self.train_dynamic_list.append(dyn_df.values)
#            self.train_static_list.append((stat_base, lai_df.values))
#            all_train_dynamic_values.append(dyn_df.values)

#        if os.path.exists(self.cfg.scaler_path) and os.path.exists(self.cfg.model_path):
#             print(f"Loading existing scaler from {self.cfg.scaler_path}")
#             params = np.load(self.cfg.scaler_path)
#             self.data_mean = params['mean']
#             self.data_std = params['std']
#        else:
#             if not all_train_dynamic_values:
#                 raise ValueError("No training data available. Check paths.")
#             print("Calculating Scaler based on Train Set...")
#             all_concat = np.concatenate(all_train_dynamic_values, axis=0)
#             self.data_mean = np.mean(all_concat, axis=0)
#             self.data_std = np.std(all_concat, axis=0)
#             self.data_std[self.data_std == 0] = 1.0
#             np.savez(self.cfg.scaler_path, mean=self.data_mean, std=self.data_std)

#        for fpath in val_files:
#            res = process_file_path(fpath)
#            if res is None: continue
#            dyn_df, stat_base, lai_df = res
#            self.val_dynamic_list.append(dyn_df.values)
#            self.val_static_list.append((stat_base, lai_df.values))

#        for fpath in test_files:
#            res = process_file_path(fpath)
#            if res is None: continue
#            dyn_df, stat_base, lai_df = res

#            site_name = os.path.basename(fpath).split('.')[0]
#            self.test_data_dict[site_name] = (dyn_df.values, (stat_base, lai_df.values))

#    def denormalize_target(self, norm_value):
#        target_mean = self.data_mean[-1]
#        target_std = self.data_std[-1]
#        raw_value = norm_value * target_std + target_mean
#        return raw_value
        
#---------------------------------------igbpleixingwaituitest------------------------------------
## -*- coding: utf-8 -*-
#import pandas as pd
#import numpy as np
#import os
#import glob
#import random
#
#class FluxDataProcessor:
#    def __init__(self, config):
#        self.cfg = config
#        self.TRUE_STATIC_COLS = self.cfg.static_features[:4]
#        self.LAI_COLS = self.cfg.static_features[4:]
#        self.train_dynamic_list = []
#        self.train_static_list = [] 
#        self.val_dynamic_list = []
#        self.val_static_list = []   
#        self.test_data_dict = {}
#        self.data_mean = None
#        self.data_std = None
#
#
#    def load_and_split_data(self):
#        print(f"Loading data with IGBP Extrapolation Strategy (Target Test: {self.cfg.target_unseen_igbp})...")
#        
#        if not os.path.exists(self.cfg.site_metadata_path):
#            raise FileNotFoundError(f"Metadata file not found: {self.cfg.site_metadata_path}")
#
#        # --- Robust Reading Logic Start ---
#        encodings = ['utf-8', 'gbk', 'latin1']
#        meta_df = None
#        
#        for enc in encodings:
#            try:
#                # sep=None and engine='python' allow pandas to guess if it's comma or tab
#                meta_df = pd.read_csv(
#                    self.cfg.site_metadata_path, 
#                    dtype={'SITE_ID': str}, 
#                    encoding=enc,
#                    sep=None, 
#                    engine='python',
#                    on_bad_lines='warn'
#                )
#                print(f"Successfully loaded metadata using '{enc}' encoding.")
#                break
#            except (UnicodeDecodeError, Exception) as e:
#                continue
#        
#        if meta_df is None:
#            raise ValueError(f"Failed to read the file {self.cfg.site_metadata_path} with common encodings.")
#        # --- Robust Reading Logic End ---
#
#        possible_cols = ['IGBP', 'IGBP_y', 'igbp']
#        igbp_col = None
#        for col in possible_cols:
#            if col in meta_df.columns:
#                igbp_col = col
#                break
#        
#        if igbp_col is None:
#            raise ValueError(f"Could not find IGBP column in metadata. Available columns: {meta_df.columns.tolist()}")
#            
#        print(f"Using column '{igbp_col}' for IGBP classification.")
#        if 'SITE_ID' not in meta_df.columns:
#             if 'Site_ID' in meta_df.columns:
#                 meta_df.rename(columns={'Site_ID': 'SITE_ID'}, inplace=True)
#             elif 'site_id' in meta_df.columns:
#                 meta_df.rename(columns={'site_id': 'SITE_ID'}, inplace=True)
#             else:
#                 raise ValueError("Metadata CSV must contain a 'SITE_ID' column.")
#
#        target_igbp = self.cfg.target_unseen_igbp
#
#        test_sites_df = meta_df[meta_df[igbp_col] == target_igbp]
#        test_site_names = test_sites_df['SITE_ID'].unique().tolist()
#        
#        train_val_pool_df = meta_df[meta_df[igbp_col] != target_igbp]
#        ###
#        train_val_pool = train_val_pool_df['SITE_ID'].unique().tolist()
#        random.seed(self.cfg.random_seed if hasattr(self.cfg, 'random_seed') else 42)
#        random.shuffle(train_val_pool)
#        n_val = int(len(train_val_pool) * self.cfg.val_ratio)
#        val_site_names = train_val_pool[:n_val]
#        train_site_names = train_val_pool[n_val:]
#
#        
#        print(f"Strategy: Train on Mixed IGBP, Test on Unseen '{target_igbp}'")
#        print(f"Total Sites in Metadata: {len(meta_df)}")
#        print(f"Train Sites (Mixed): {len(train_site_names)}")
#        print(f"Val Sites   (Mixed): {len(val_site_names)}")
#        print(f"Test Sites  (Only {target_igbp}): {len(test_site_names)}")
#        
#        if len(test_site_names) == 0:
#            print(f"Warning: No sites found for IGBP type '{target_igbp}'. Check your spelling in Config.")
#
#
#        def resolve_paths(short_names):
#            resolved_paths = []
#            for name in short_names:
#                pattern = os.path.join(self.cfg.data_dir, f"*{name}*.csv")
#                matches = glob.glob(pattern)
#                
#                if len(matches) == 0:
#                    continue
#                if len(matches) > 1:
#                    print(f"Warning: Multiple files found for {name}, using first: {os.path.basename(matches[0])}")
#                
#                resolved_paths.append(matches[0])
#            return resolved_paths
#
#        train_files = resolve_paths(train_site_names)
#        val_files = resolve_paths(val_site_names)
#        test_files = resolve_paths(test_site_names)
#
#        print(f"Actual Files Found -> Train: {len(train_files)}, Val: {len(val_files)}, Test: {len(test_files)}")
#
#        if len(train_files) == 0:
#            raise ValueError("No training files found! Check metadata SITE_ID matches CSV filenames.")
#
#
#        def process_file_path(file_path):
#            try:
#                df = pd.read_csv(file_path)
#                dynamic_df = df[self.cfg.all_dynamic_cols].copy().ffill().bfill()
#                true_static_df = df[self.TRUE_STATIC_COLS].copy().ffill().bfill()
#                lai_df = df[self.LAI_COLS].copy().ffill().bfill()
#
#                if len(dynamic_df) <= self.cfg.seq_len:
#                    return None
#                
#                true_static_base = true_static_df.iloc[0].values
#                return dynamic_df, true_static_base, lai_df
#            except Exception as e:
#                print(f"Error reading {os.path.basename(file_path)}: {e}")
#                return None
#
#        all_train_dynamic_values = [] 
#        for fpath in train_files:
#            res = process_file_path(fpath)
#            if res is None: continue
#            dyn_df, stat_base, lai_df = res
#            
#            self.train_dynamic_list.append(dyn_df.values)
#            self.train_static_list.append((stat_base, lai_df.values))
#            all_train_dynamic_values.append(dyn_df.values)
#
#        if os.path.exists(self.cfg.scaler_path) and os.path.exists(self.cfg.model_path):
#             print(f"Loading existing scaler from {self.cfg.scaler_path}")
#             params = np.load(self.cfg.scaler_path)
#             self.data_mean = params['mean']
#             self.data_std = params['std']
#        else:
#             print("Calculating Scaler based on Train Set...")
#             if not all_train_dynamic_values:
#                 raise ValueError("No training data loaded to calculate scaler.")
#             all_concat = np.concatenate(all_train_dynamic_values, axis=0)
#             self.data_mean = np.mean(all_concat, axis=0)
#             self.data_std = np.std(all_concat, axis=0)
#             self.data_std[self.data_std == 0] = 1.0
#             np.savez(self.cfg.scaler_path, mean=self.data_mean, std=self.data_std)
#
#        for fpath in val_files:
#            res = process_file_path(fpath)
#            if res is None: continue
#            dyn_df, stat_base, lai_df = res
#            self.val_dynamic_list.append(dyn_df.values)
#            self.val_static_list.append((stat_base, lai_df.values))
#
#        for fpath in test_files:
#            res = process_file_path(fpath)
#            if res is None: continue
#            dyn_df, stat_base, lai_df = res
#            site_name = os.path.basename(fpath).split('.')[0]
#            self.test_data_dict[site_name] = (dyn_df.values, (stat_base, lai_df.values))
#            
#    def denormalize_target(self, norm_value):
#        target_mean = self.data_mean[-1]
#        target_std = self.data_std[-1]
#        raw_value = norm_value * target_std + target_mean
#        return raw_value
