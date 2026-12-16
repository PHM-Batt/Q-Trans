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
        out = self.ln(self.dropout(out) + x)
        return out

class Model(nn.Module):

    def __init__(self, configs):
        super(Model, self).__init__()
        self.d_ff = configs.d_ff
        self.d_model = configs.d_model
        self.charge_discharge_length = configs.charge_discharge_length
        self.early_cycle_threshold = configs.early_cycle_threshold
        self.drop_rate = configs.dropout
        self.e_layers = configs.e_layers
        self.d_layers = configs.d_layers
        self.intra_flatten = nn.Flatten(start_dim=2)
        self.intra_embed = nn.Linear(self.charge_discharge_length * 3, self.d_model)
        self.intra_MLP = nn.ModuleList([MLPBlock(self.d_model, self.d_ff, self.d_model, self.drop_rate) for _ in range(configs.e_layers)])
        self.inter_flatten = nn.Sequential(nn.Flatten(start_dim=1), nn.Linear(self.early_cycle_threshold * self.d_model, self.d_model))
        self.inter_MLP = nn.ModuleList([MLPBlock(self.d_model, self.d_ff, self.d_model, self.drop_rate) for _ in range(configs.d_layers)])
        self.head_output = nn.Linear(self.d_model, 1)
        self.q_trans = QTrans(self.d_model)

    def forward(self, cycle_curve_data, curve_attn_mask, return_embedding=False):
        cycle_embeddings = self.intra_flatten(cycle_curve_data)
        cycle_embeddings = self.intra_embed(cycle_embeddings)
        for layer in self.intra_MLP:
            cycle_embeddings = layer(cycle_embeddings)
        shared_state = self.q_trans.extract_shared_state(cycle_embeddings, curve_attn_mask)
        cycle_embeddings = self.q_trans.input_transform(cycle_embeddings, shared_state, curve_attn_mask)
        backbone_output = self.inter_flatten(cycle_embeddings)
        for layer in self.inter_MLP:
            backbone_output = layer(backbone_output)
        backbone_output = self.q_trans.output_transform(backbone_output, shared_state)
        preds = self.head_output(F.relu(backbone_output))
        if return_embedding:
            return (preds, backbone_output)
        return preds
