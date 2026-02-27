# -*- coding: utf-8 -*-
import torch
from torch.utils.data import Dataset, DataLoader
import random
import numpy as np


class RandomSiteDataset(Dataset):
    def __init__(self, dynamic_list, static_list, processor, seq_len, length):
        self.dynamic_list = dynamic_list
        self.static_list = static_list  # (true_static_base, lai_sequence)
        self.processor = processor
        self.seq_len = seq_len
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        site_idx = random.randint(0, len(self.dynamic_list) - 1)
        site_dyn_data = self.dynamic_list[site_idx]
        site_stat_tuple = self.static_list[site_idx] 

        true_static_base = site_stat_tuple[0]  # (4,)
        lai_seq_full = site_stat_tuple[1]      # (T, 2)

        if len(site_dyn_data) <= self.seq_len:
            t = len(site_dyn_data) - 1
        else:
            t = random.randint(self.seq_len, len(site_dyn_data) - 1)

        raw_x_seq = site_dyn_data[t - self.seq_len: t, :-1]
        raw_y = site_dyn_data[t, -1]

        input_mean = self.processor.data_mean[:-1]
        input_std = self.processor.data_std[:-1]
        target_mean = self.processor.data_mean[-1]
        target_std = self.processor.data_std[-1]

        norm_x_seq = (raw_x_seq - input_mean) / (input_std + 1e-6)
        norm_y = (raw_y - target_mean) / (target_std + 1e-6)

        true_static_seq = np.repeat(true_static_base[None, :], self.seq_len, axis=0)
        lai_seq_clip = lai_seq_full[t - self.seq_len: t, :]
        static_seq = np.concatenate([true_static_seq, lai_seq_clip], axis=-1)
        
        return torch.FloatTensor(norm_x_seq), torch.FloatTensor(static_seq), torch.FloatTensor([norm_y])



class SequentialDataset(Dataset):
    def __init__(self, dyn_data, stat_data_tuple, processor, seq_len):
        self.dyn_data = dyn_data
        self.stat_data_tuple = stat_data_tuple #  (true_static_base, lai_sequence)
        self.processor = processor
        self.seq_len = seq_len
        self.true_static_base = stat_data_tuple[0]
        self.lai_seq_full = stat_data_tuple[1]
        self.num_samples = len(dyn_data) - seq_len

    def __len__(self):
        return max(0, self.num_samples)

    def __getitem__(self, idx):
        t = idx + self.seq_len
        raw_x_seq = self.dyn_data[idx: t, :-1]
        raw_y = self.dyn_data[t, -1]

        input_mean = self.processor.data_mean[:-1]
        input_std = self.processor.data_std[:-1]
        norm_x_seq = (raw_x_seq - input_mean) / (input_std + 1e-6)

        true_static_seq = np.repeat(self.true_static_base[None, :], self.seq_len, axis=0)
        lai_seq_clip = self.lai_seq_full[idx: t, :]
        static_seq = np.concatenate([true_static_seq, lai_seq_clip], axis=-1)

        return torch.FloatTensor(norm_x_seq), torch.FloatTensor(static_seq), torch.FloatTensor([raw_y])
