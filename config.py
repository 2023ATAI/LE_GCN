# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import torch
import os


class Config:
    SEED = 7998
    model_name = 'GRU'  # GCNGRU/GRU/GCNLSTM/LSTM
    site_metadata_path = "/home/fluxdata/select_site_UTC(1).csv"# select_site_UTC(1).xlsx/Fluxnet_AUXData.csv
    target_unseen_igbp = 'OSH'
    val_ratio = 0.2
    random_seed = 7998
    data_dir = r"/home/xiaoqiyun/fluxdata/merged_output217/" #Better_GCNGRU_sites
    output_dir = fr"/home/xiaoqiyun/fluxdata/R/{model_name}"
    model_path = os.path.join(output_dir, "best_lstm_model_zscore.pth")
    scaler_path = os.path.join(output_dir, "scaler_params_zscore.npz")
    loss_log_path = os.path.join(output_dir, "training_loss_log.csv")
    metric_save_path = os.path.join(output_dir, "site_metrics.csv")

    dynamic_features = [
        'TA_F', 'SW_IN_F', 'LW_IN_F', 'PA_F', 'P_F', 'WS_F','H_F_MDS', 'SWC_F_MDS', 'Rn','Tmax','Tmin','RH']
        
    dynamic_features_len = len(dynamic_features)
    static_features = [ 'CLAY', 'SAND', 'LAI_HV', 'LAI_LV']
    static_features_len = len(static_features)
    target_feature = 'LE_F_MDS'

    all_dynamic_cols = dynamic_features + [target_feature]

    seq_len = 365  # Consider reducing this (e.g., 30 or 60) in the future if performance issues persist
    val_days = 365  # New: Days reserved for validation
    test_days = 365  # Days reserved for testing
    batch_size = 128  # Increased batch size for speed
    epochs = 1000
    patience = 50  # 20
    niter = 400  # Iterations per epoch
    dropout_rate = 0.3
    learning_rate = 0.001

    lstm_cfg = {
        "input_size": len(dynamic_features) + len(static_features),
        "hidden_size": 64,
        "out_size": 1
    }
    train_sites = []
    val_sites = ['BE-Vie','DE-SfN','ES-LJu','AU-DaS','CA-Obs','CA-NS3','GL-ZaH','IT-CA2','US-Wi3','JP-SMF','IT-CA1','IT-Tor','CH-Cha','AU-Stp','AU-DaP','AU-Wac','CA-LP1','US-ALQ','US-Bi1','US-CF1','US-Ho1','US-Me2','US-ONA','US-TW1','US-xKA','US-xTA']
    test_sites = ['BE-Bra','DE-Akm','CZ-BK2','US-Whs','AU-Dry','CA-NS5','CA-Qfo','US-Oho','US-UMd','IT-MBo','DE-Gri','AU-ASM','AU-Tum','US-ARM','US-Bi2','US-CF2','US-Ho2','US-Me3']
    if torch.cuda.is_available():
        device = torch.device("cuda:1")
    else:
        device = torch.device("cpu")
