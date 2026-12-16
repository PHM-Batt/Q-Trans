import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.qtrans import QTrans

class MLPBlock(nn.Module):

    def __init__(self, in_dim, hidden_dim, out_dim, drop_rate):
        super(MLPBlock, self).__init__()
        self.in_linear = nn.Linear(in_dim, hidden_dim)
        self.dropout = nn.Dropout(drop_rate)
        self.out_linear = nn.Linear(hidden_dim, out_dim)
        self.ln = nn.LayerNorm(out_dim)

    def forward(self, x):
        out = self.in_linear(x)
        out = F.relu(out)
        out = self.dropout(out)
        out = self.out_linear(out)
        if x.shape[-1] == out.shape[-1]:
            out = self.ln(self.dropout(out) + x)
        else:
            out = self.ln(out)
        return out

class Model(nn.Module):

    def __init__(self, configs):
        super(Model, self).__init__()
        self.configs = configs
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.d_model = configs.d_model
        self.d_ff = configs.d_ff
        self.dropout = configs.dropout
        self.e_layers = configs.e_layers
        self.d_layers = configs.d_layers if hasattr(configs, 'd_layers') else 1
        self.charge_discharge_length = configs.charge_discharge_length if hasattr(configs, 'charge_discharge_length') else 100
        self.early_cycle_threshold = configs.early_cycle_threshold if hasattr(configs, 'early_cycle_threshold') else 100
        self.num_visible_cycles = self.early_cycle_threshold
        self.intra_flatten = nn.Flatten(start_dim=2)
        self.intra_embed = nn.Linear(self.charge_discharge_length * 3, self.d_model)
        self.intra_MLP = nn.ModuleList([MLPBlock(self.d_model, self.d_ff, self.d_model, self.dropout) for _ in range(self.e_layers)])
        self.soh_embed = nn.Linear(1, self.d_model)
        self.inter_flatten = nn.Sequential(nn.Flatten(start_dim=1), nn.Linear(self.num_visible_cycles * self.d_model, self.d_model))
        self.inter_MLP = nn.ModuleList([MLPBlock(self.d_model, self.d_ff, self.d_model, self.dropout) for _ in range(self.d_layers)])
        self.output_projection = nn.Linear(self.d_model, self.pred_len)
        self.q_trans = QTrans(self.d_model)

    def forecast_soh_from_curves(self, cycle_curve_data, curve_attn_mask):
        tmp_mask = curve_attn_mask.unsqueeze(-1).unsqueeze(-1)
        cycle_curve_data = cycle_curve_data * tmp_mask
        cycle_curve_data = self.intra_flatten(cycle_curve_data)
        cycle_embeddings = self.intra_embed(cycle_curve_data)
        for i in range(self.e_layers):
            cycle_embeddings = self.intra_MLP[i](cycle_embeddings)
        shared_state = self.q_trans.extract_shared_state(cycle_embeddings, curve_attn_mask)
        cycle_embeddings = self.q_trans.input_transform(cycle_embeddings, shared_state, curve_attn_mask)
        inter_features = self.inter_flatten(cycle_embeddings)
        for i in range(self.d_layers):
            inter_features = self.inter_MLP[i](inter_features)
        inter_features = self.q_trans.output_transform(inter_features, shared_state)
        output = self.output_projection(F.relu(inter_features))
        return output

    def forecast_soh_from_soh(self, soh_input):
        if len(soh_input.shape) == 2:
            soh_input = soh_input.unsqueeze(-1)
        soh_embeddings = self.soh_embed(soh_input)
        for i in range(self.e_layers):
            soh_embeddings = self.intra_MLP[i](soh_embeddings)
        valid_mask = torch.ones(soh_embeddings.shape[:2], dtype=torch.bool, device=soh_embeddings.device)
        shared_state = self.q_trans.extract_shared_state(soh_embeddings, valid_mask)
        soh_embeddings = self.q_trans.input_transform(soh_embeddings, shared_state, valid_mask)
        inter_features = self.inter_flatten(soh_embeddings)
        for i in range(self.d_layers):
            inter_features = self.inter_MLP[i](inter_features)
        inter_features = self.q_trans.output_transform(inter_features, shared_state)
        output = self.output_projection(F.relu(inter_features))
        return output

    def forward(self, cycle_curve_data=None, curve_attn_mask=None, soh_input=None, x_mark_enc=None, x_dec=None, x_mark_dec=None, aging_condition_embedding=None, soh_trajectory=None, trajectory_mask=None, soc_input=None, cycle_level_features=None, life_labels=None, return_embedding=False):
        if self.configs.input_mode != 'current_voltage':
            output = self.forecast_soh_from_soh(soh_input)
        else:
            output = self.forecast_soh_from_curves(cycle_curve_data, curve_attn_mask)
        if self.training:
            return (output, 0.0, 0.0, 0.0, 0.0)
        else:
            return output
