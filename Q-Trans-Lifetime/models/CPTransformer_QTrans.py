import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import PositionalEmbedding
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
        self.intra_flatten = nn.Flatten(start_dim=2)
        self.intra_embed = nn.Linear(self.charge_discharge_length * 3, self.d_model)
        self.intra_MLP = nn.ModuleList([MLPBlock(self.d_model, self.d_ff, self.d_model, self.drop_rate) for _ in range(configs.e_layers)])
        self.pe = PositionalEmbedding(self.d_model)
        self.inter_TransformerEncoder = Encoder([EncoderLayer(AttentionLayer(FullAttention(True, configs.factor, attention_dropout=configs.dropout, output_attention=False), configs.d_model, configs.n_heads), configs.d_model, configs.d_ff, dropout=configs.dropout, activation=configs.activation) for _ in range(configs.d_layers)])
        self.dropout = nn.Dropout(configs.dropout)
        self.inter_flatten = nn.Flatten(start_dim=1)
        self.projection = nn.Linear(configs.d_model * self.early_cycle_threshold, configs.output_num)
        self.q_trans = QTrans(self.d_model)

    def forward(self, cycle_curve_data, curve_attn_mask, return_embedding=False):
        cycle_embeddings = self.intra_flatten(cycle_curve_data)
        cycle_embeddings = self.intra_embed(cycle_embeddings)
        for layer in self.intra_MLP:
            cycle_embeddings = layer(cycle_embeddings)
        shared_state = self.q_trans.extract_shared_state(cycle_embeddings, curve_attn_mask)
        cycle_embeddings = self.q_trans.input_transform(cycle_embeddings, shared_state, curve_attn_mask)
        cycle_embeddings = self.pe(cycle_embeddings) + cycle_embeddings
        attention_mask = curve_attn_mask.unsqueeze(1)
        attention_mask = torch.repeat_interleave(attention_mask, attention_mask.shape[-1], dim=1)
        attention_mask = attention_mask.unsqueeze(1) == 0
        output, _attentions = self.inter_TransformerEncoder(cycle_embeddings, attn_mask=attention_mask)
        output = self.dropout(output)
        output = self.q_trans.output_transform(output, shared_state, curve_attn_mask)
        output = self.inter_flatten(output)
        preds = self.projection(output)
        if return_embedding:
            return (preds, output)
        return preds
