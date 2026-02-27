# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GraphConv, DenseGCNConv


class GCNLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(GCNLayer, self).__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x, adj):
        x = self.linear(x)
        out = torch.einsum('nn, bnf -> bnf', adj, x)
        return F.relu(out)

class GCNGRUModel(nn.Module):
    def __init__(self, 
                 num_dyn_vars=12,   
                 static_dim=4, 
                 gcn_hidden=64,     
                 gru_hidden=128, 
                 dropout_rate=0.3, 
                 out_size=1, 
                 device="cpu"):
        super(GCNGRUModel, self).__init__()
        self.device = device
        self.num_nodes = num_dyn_vars
        self.static_dim = static_dim

        self.node_vec1 = nn.Parameter(torch.randn(num_dyn_vars, 8).to(device), requires_grad=True)
        self.node_vec2 = nn.Parameter(torch.randn(8, num_dyn_vars).to(device), requires_grad=True)

       
        input_dim_per_node = 1 + static_dim 
      
        
        self.gcn = GCNLayer(in_features=input_dim_per_node, out_features=gcn_hidden)
        gru_input_dim = num_dyn_vars * gcn_hidden
        self.gru = nn.GRU(input_size=gru_input_dim,
                          hidden_size=gru_hidden,
                          batch_first=True,
                          num_layers=1)

        self.drop = nn.Dropout(p=dropout_rate)
        self.dense = nn.Linear(gru_hidden, 1)
    def get_adjacency_matrix(self):
       
        adj = F.softmax(F.relu(torch.mm(self.node_vec1, self.node_vec2)), dim=1)
        return adj

    def forward(self, x_dyn, x_static):
        B, T, N = x_dyn.shape

        if x_static.dim() == 3:

            x_static = x_static[:, 0, :] 

        x_dyn_flat = x_dyn.reshape(B * T, N, 1)
        x_static_reshaped = x_static.view(B, 1, 1, -1) 
        x_static_expanded = x_static_reshaped.expand(B, T, N, -1)
        x_static_flat = x_static_expanded.reshape(B * T, N, -1)

        gcn_input = torch.cat([x_dyn_flat, x_static_flat], dim=-1)
        adj = self.get_adjacency_matrix()
        gcn_out = self.gcn(gcn_input, adj) 

        gru_input = gcn_out.view(B, T, -1)
        gru_out, _ = self.gru(gru_input)
        h_last = self.drop(gru_out)
        h_last = h_last[:, -1, :]

        out = self.dense(h_last)

        return out




class GCNLSTMModel(nn.Module):
    def __init__(self, 
                 num_dyn_vars=12,   
                 static_dim=4, 
                 gcn_hidden=16,     
                 lstm_hidden=64,  
                 dropout_rate=0.3, 
                 out_size=1, 
                 device="cpu"):
        super(GCNLSTMModel, self).__init__()
        self.device = device
        self.num_nodes = num_dyn_vars
        self.static_dim = static_dim
        self.node_vec1 = nn.Parameter(torch.randn(num_dyn_vars, 8).to(device), requires_grad=True)
        self.node_vec2 = nn.Parameter(torch.randn(8, num_dyn_vars).to(device), requires_grad=True)

        input_dim_per_node = 1 + static_dim 

        self.gcn = GCNLayer(in_features=input_dim_per_node, out_features=gcn_hidden)
        lstm_input_dim = num_dyn_vars * gcn_hidden
        self.lstm = nn.LSTM(input_size=lstm_input_dim,
                            hidden_size=lstm_hidden,
                            batch_first=True,
                            num_layers=1)

        self.drop = nn.Dropout(p=dropout_rate)
        self.dense = nn.Linear(lstm_hidden, 1)

    def get_adjacency_matrix(self):
        adj = F.softmax(F.relu(torch.mm(self.node_vec1, self.node_vec2)), dim=1)
        return adj

    def forward(self, x_dyn, x_static):
        B, T, N = x_dyn.shape
        x_dyn_flat = x_dyn.reshape(B * T, N, 1)

        #x_static_reshaped = x_static.view(B, 1, 1, -1) 
        #x_static_expanded = x_static_reshaped.expand(B, T, N, -1)
        #x_static_flat = x_static_expanded.reshape(B * T, N, -1)
        x_static_expanded = x_static.unsqueeze(2).expand(B, T, N, -1)
        x_static_flat = x_static_expanded.reshape(B*T, N, -1)
        gcn_input = torch.cat([x_dyn_flat, x_static_flat], dim=-1)
        adj = self.get_adjacency_matrix()
        gcn_out = self.gcn(gcn_input, adj) # Output: (B*T, N, gcn_hidden)
        
        lstm_input = gcn_out.view(B, T, -1)
        lstm_out, (h_n, c_n) = self.lstm(lstm_input)
        h_last = self.drop(lstm_out)
        h_last = h_last[:, -1, :]
        
        out = self.dense(h_last)
        return out



class GRUModel(nn.Module):
    def __init__(self, 
                 num_dyn_vars=12,
                 static_dim=4,
                 gru_hidden=64,
                 dropout_rate=0.3,
                 out_size=1,
                 device="cpu"):
        super(GRUModel, self).__init__()
        self.device = device
        self.feature_dim = num_dyn_vars + static_dim
        self.feature_extractor = nn.Sequential(
            nn.Linear(self.feature_dim, gru_hidden),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )

        self.gru = nn.GRU(input_size=gru_hidden,
                          hidden_size=gru_hidden,
                          batch_first=True,
                          num_layers=1)

        self.drop = nn.Dropout(p=dropout_rate)
        self.dense = nn.Linear(gru_hidden, 1)
        
    def forward(self, x_dyn, x_static):
        combined_input = torch.cat([x_dyn, x_static], dim=-1).float()
        embed = self.feature_extractor(combined_input)
        gru_out, h_n = self.gru(embed)
        h_last = self.drop(gru_out)
        h_last = h_last[:, -1, :]
        out = self.dense(h_last)

        return out


class LSTMModel(nn.Module):
    def __init__(self, cfg, lstmmodel_cfg):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(lstmmodel_cfg["input_size"], lstmmodel_cfg["hidden_size"], batch_first=True)
        self.drop = nn.Dropout(p=cfg["dropout_rate"])
        self.dense = nn.Linear(lstmmodel_cfg["hidden_size"], lstmmodel_cfg["out_size"])


    def forward(self, inputs):
        x, _ = self.lstm(inputs.float())
        x = self.drop(x)
        x = self.dense(x[:, -1, :])

        return x
