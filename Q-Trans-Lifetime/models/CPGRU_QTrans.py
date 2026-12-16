import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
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
        self.charge_discharge_length = configs.charge_discharge_length
        self.early_cycle_threshold = configs.early_cycle_threshold
        self.drop_rate = configs.dropout
        self.d_model = configs.d_model
        self.d_ff = configs.d_ff
        self.e_layers = configs.e_layers
        self.intra_flatten = nn.Flatten(start_dim=2)
        self.intra_embed = nn.Linear(self.charge_discharge_length * 3, self.d_model)
        self.intra_MLP = nn.ModuleList([MLPBlock(self.d_model, self.d_ff, self.d_model, self.drop_rate) for _ in range(configs.e_layers)])
        self.inter_cycle_GRU = nn.GRU(configs.d_model, configs.d_model, configs.lstm_layers, batch_first=True, dropout=self.drop_rate, bidirectional=False)
        self.projection = nn.Linear(configs.d_model, configs.output_num)
        self.q_trans = QTrans(self.d_model)

    def classification(self, x_enc, curve_attn_mask, return_embedding=False):
        cycle_embeddings = self.intra_flatten(x_enc)
        cycle_embeddings = self.intra_embed(cycle_embeddings)
        for layer in self.intra_MLP:
            cycle_embeddings = layer(cycle_embeddings)
        shared_state = self.q_trans.extract_shared_state(cycle_embeddings, curve_attn_mask)
        cycle_embeddings = self.q_trans.input_transform(cycle_embeddings, shared_state, curve_attn_mask)
        lengths = curve_attn_mask.sum(dim=1).to(dtype=torch.long).cpu()
        packed = pack_padded_sequence(cycle_embeddings, lengths=lengths, batch_first=True, enforce_sorted=False)
        packed, _hidden = self.inter_cycle_GRU(packed)
        unpacked, _lengths = pad_packed_sequence(packed, batch_first=True)
        last_index = (lengths.to(device=unpacked.device) - 1).view(-1, 1, 1)
        last_index = last_index.expand(-1, 1, unpacked.size(2))
        backbone_output = unpacked.gather(1, last_index).squeeze(1)
        backbone_output = self.q_trans.output_transform(backbone_output, shared_state)
        output = self.projection(backbone_output)
        if return_embedding:
            return (output, backbone_output)
        return output

    def forward(self, cycle_curve_data, curve_attn_mask, return_embedding=False):
        return self.classification(cycle_curve_data, curve_attn_mask, return_embedding=return_embedding)
