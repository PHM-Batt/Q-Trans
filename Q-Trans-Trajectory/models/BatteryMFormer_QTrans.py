import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Embed import PositionalEmbedding
from layers.SelfAttention_Family import ACFullAttention, ACAttentionLayer
from layers.Transformer_EncDec import BattMDecoder, BattMDecoderLayer
from layers.qtrans import QTrans

class SOCPatchEncoder(nn.Module):

    def __init__(self, n_heads, d_model, d_ff, charge_discharge_length, early_cycle_threshold, drop_rate, e_layers, kernel_size, cnn_channels, stride, enc_in):
        super(SOCPatchEncoder, self).__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.patch_len = kernel_size
        self.stride = stride
        self.fixed_len = charge_discharge_length
        self.enc_in = enc_in
        self.early_cycle_threshold = early_cycle_threshold
        self.num_patches = math.floor((self.fixed_len - self.patch_len) / self.stride) + 1
        self.patch_embedding = nn.Conv1d(in_channels=self.enc_in, out_channels=self.d_model, kernel_size=self.patch_len, stride=self.stride, bias=False)
        self.patch_norm = nn.LayerNorm(self.d_model)
        self.temporal_encoder = nn.Sequential(nn.Linear(self.early_cycle_threshold, self.d_ff, bias=False), nn.GELU(), nn.Dropout(drop_rate), nn.Linear(self.d_ff, self.d_ff), nn.GELU(), nn.Dropout(drop_rate), nn.Linear(self.d_ff, 1))

    def forward(self, x, curve_attn_mask):
        B, L, C, FL = x.shape
        P = self.num_patches
        x = x.view(B * L, C, FL)
        x_patch = self.patch_embedding(x)
        x_inter = x_patch.view(B, L, self.d_model, P)
        x_inter = x_inter.permute(0, 3, 1, 2).reshape(B * P, L, -1)
        x_inter = self.patch_norm(x_inter)
        curve_attn_mask = curve_attn_mask.unsqueeze(1).expand(-1, P, -1)
        curve_attn_mask = curve_attn_mask.reshape(B * P, L, 1)
        x_inter = x_inter * curve_attn_mask
        x_inter = x_inter.transpose(1, 2)
        out = self.temporal_encoder(x_inter)
        out = out.reshape(B, P, self.d_model)
        return out

class TrajectoryEncoder(nn.Module):

    def __init__(self, pred_len, d_ff, d_model, dropout):
        super(TrajectoryEncoder, self).__init__()
        self.pred_len = pred_len
        self.d_ff = d_ff
        self.d_model = d_model
        self.linear1 = nn.Linear(self.pred_len, self.pred_len // 2)
        self.linear2 = nn.Linear(self.pred_len // 2, self.pred_len // 4)
        self.linear3 = nn.Linear(self.pred_len // 4, self.pred_len // 8)
        self.linear4 = nn.Linear(self.pred_len // 8, self.d_model)

    def forward(self, x):
        h = self.linear1(x)
        h = F.gelu(h)
        h = self.linear2(h)
        h = F.gelu(h)
        h = self.linear3(h)
        h = F.gelu(h)
        out = self.linear4(h)
        return out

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

    def __init__(self, configs, init_value_memory=None):
        super(Model, self).__init__()
        self.configs = configs
        self.seq_len = configs.seq_len
        self.top_k = configs.top_k if configs.top_k > 0 else None
        self.early_cycle_threshold = configs.early_cycle_threshold
        self.pred_len = configs.pred_len
        self.d_model = configs.d_model
        self.d_ff = configs.d_ff
        self.d_ffs = configs.d_ffs
        self.d_llm = configs.d_llm
        self.n_heads = configs.n_heads if hasattr(configs, 'n_heads') else 4
        self.e_layers = configs.e_layers
        self.e_layers2 = configs.e_layers2
        self.d_layers = configs.d_layers if hasattr(configs, 'd_layers') else 1
        self.dropout = configs.dropout
        self.kernel_size = configs.kernel_size
        self.activation = configs.activation if hasattr(configs, 'activation') else 'gelu'
        self.factor = configs.factor if hasattr(configs, 'factor') else 1
        self.charge_discharge_length = configs.charge_discharge_length if hasattr(configs, 'charge_discharge_length') else 100
        self.k_dim = configs.k_dim
        self.enc_in = configs.enc_in
        self.num_query = configs.num_query
        self.cnn_channels = configs.cnn_channels
        self.stride = configs.stride
        self.num_slots = configs.num_slots if hasattr(configs, 'num_slots') else 128
        self.temperature = configs.temperature if hasattr(configs, 'temperature') else 0.1
        self.num_segments = configs.num_segments
        self.norm_eps = 1e-06
        self.aging_condition_embed = nn.Linear(self.d_llm, self.d_model)
        self.intra_flatten = nn.Flatten(start_dim=-2)
        self.soc_patch_encoder = SOCPatchEncoder(self.n_heads, self.d_model, self.d_ffs, self.charge_discharge_length, self.early_cycle_threshold, self.dropout, self.e_layers2, self.kernel_size, self.cnn_channels, self.stride, 4)
        self.intra_embed = nn.Sequential(nn.Linear(self.charge_discharge_length * 4, self.d_model))
        self.intra_MLP = nn.ModuleList([MLPBlock(self.d_model, self.d_ff, self.d_model, self.dropout) for _ in range(self.e_layers)])
        self.pe = PositionalEmbedding(self.d_model)
        self.source_norm = nn.LayerNorm(self.d_model)
        self.feature_embed = nn.Linear(self.enc_in, self.d_model)
        self.learnable_queries = nn.Parameter(torch.rand(self.num_query, self.d_model))
        self.aging_condition_query_linear = nn.Linear(self.d_model, self.d_model)
        self.decoder = BattMDecoder([BattMDecoderLayer(ACAttentionLayer(ACFullAttention(False, self.factor, attention_dropout=self.dropout, output_attention=False), self.d_model, self.n_heads), ACAttentionLayer(ACFullAttention(True, self.factor, attention_dropout=self.dropout, output_attention=False), self.d_model, self.n_heads), self.d_model, self.d_ff, dropout=self.dropout, activation=self.activation) for _ in range(self.d_layers)])
        if init_value_memory is not None:
            self.M_val = nn.Parameter(torch.from_numpy(init_value_memory).float())
        else:
            self.M_val = nn.Parameter(torch.rand(self.num_slots, self.k_dim))
        self.trajectory_encoder = TrajectoryEncoder(self.pred_len, self.d_ff, self.k_dim, self.dropout)
        self.trajectory_decoder = nn.Linear(self.k_dim, self.pred_len)
        self.life_predictor = nn.Linear(self.k_dim, 1)
        self.gating_network = nn.Sequential(nn.Linear(self.k_dim * 2, self.d_model * 2), nn.ReLU(), nn.Dropout(self.dropout), nn.Linear(self.d_model * 2, self.k_dim), nn.Sigmoid())
        self.gating_network[0].bias.data.fill_(0.0)
        self.gating_network[-2].bias.data.fill_(0.0)
        self.query_generator = nn.Sequential(nn.Linear(self.d_model, self.d_ff), nn.Flatten(start_dim=-2), nn.Linear(self.d_ff * self.num_query, self.k_dim))
        self.output_projection = nn.Sequential(nn.Linear(self.d_model * self.num_query, self.k_dim))
        self.output_extrapolation = nn.Linear(self.k_dim, self.pred_len)
        self.q_trans = QTrans(self.d_model)

    def _unit_norm_keep_dir(self, x: torch.Tensor, eps: float=None) -> torch.Tensor:
        if eps is None:
            eps = self.norm_eps
        x_fp32 = x.float()
        n = x_fp32.norm(p=2, dim=-1, keepdim=True).clamp_min(eps)
        y = x_fp32 / n
        return y.to(dtype=x.dtype)

    def compute_sparse_attention(self, query_keys, memory_keys, k=None, temperature=None):
        if k is None:
            k = self.num_slots
        if temperature is None:
            temperature = self.temperature
        out_dtype = query_keys.dtype
        S = int(memory_keys.size(0))
        k = int(min(max(int(k), 1), S))
        temperature = float(max(float(temperature), 0.0001))
        q = query_keys.float()
        m = memory_keys.float()
        qn = F.normalize(q, p=2, dim=-1, eps=1e-08)
        mn = F.normalize(m, p=2, dim=-1, eps=1e-08)
        sim = torch.matmul(qn, mn.t())
        topk_vals, topk_idx = torch.topk(sim, k, dim=-1)
        logits = topk_vals / temperature
        logits = logits - logits.max(dim=-1, keepdim=True).values
        topk_attn = F.softmax(logits, dim=-1)
        weights = torch.zeros_like(sim)
        weights.scatter_(-1, topk_idx, topk_attn.to(weights.dtype))
        return weights.to(out_dtype)

    def forward(self, cycle_curve_data, curve_attn_mask, soh_trajectory=None, trajectory_mask=None, return_components=False, aging_condition_embedding=None, soc_input=None, soh_input=None, cycle_level_features=None, life_labels=None, return_embedding=False):
        condition_embed = self.aging_condition_embed(aging_condition_embedding)
        B, L, C, fixed_len = cycle_curve_data.shape
        cycle_curve_data = torch.cat([cycle_curve_data, soc_input.unsqueeze(2)], dim=2)
        soc_informed_x = self.soc_patch_encoder(cycle_curve_data, curve_attn_mask)
        x = self.intra_flatten(cycle_curve_data)
        x = self.intra_embed(x)
        for mlp in self.intra_MLP:
            x = mlp(x)
        manual_features = torch.cat([soh_input, cycle_level_features], dim=-1)
        x = self.feature_embed(manual_features) + x
        shared_state = self.q_trans.extract_shared_state(x, curve_attn_mask)
        x = self.q_trans.input_transform(x, shared_state, curve_attn_mask)
        source_x = torch.cat([x, soc_informed_x], dim=1)
        source_x = self.pe(source_x) + source_x
        source_x = self.source_norm(source_x)
        cross_mask = self._get_cross_attention_mask(torch.cat([curve_attn_mask, torch.ones_like(soc_informed_x[:, :, 0])], dim=-1), self.num_query)
        shared_queries = self.learnable_queries.unsqueeze(0).expand(B, -1, -1)
        decoder_input = shared_queries + self.aging_condition_query_linear(condition_embed)
        decoder_output = self.decoder(decoder_input, source_x, condition_embed=condition_embed, cross_mask=cross_mask)
        decoder_output = self.q_trans.output_transform(decoder_output, shared_state)
        query = self.query_generator(decoder_output)
        query = self._unit_norm_keep_dir(query)
        M = self._unit_norm_keep_dir(self.M_val)
        alpha = self.compute_sparse_attention(query, M, k=self.top_k)
        V_mem = alpha @ M
        output = self.output_projection(decoder_output.reshape(B, -1))
        gate_input = torch.cat([output, V_mem], dim=-1)
        gate = self.gating_network(gate_input)
        output = output + gate * V_mem
        embedding = output
        output = self.output_extrapolation(output)
        if self.training:
            future_trajectory_embed = self.trajectory_encoder(soh_trajectory)
            future_trajectory_embed = self._unit_norm_keep_dir(future_trajectory_embed)
            v = F.normalize(V_mem.float(), dim=-1, eps=1e-08)
            t = F.normalize(future_trajectory_embed.float(), dim=-1, eps=1e-08)
            embedding_alignment_loss = (1 - (v * t).sum(dim=-1)).mean()
            future_trajectory_pred = self.trajectory_decoder(future_trajectory_embed)
            recovered_life_labels = self.life_predictor(future_trajectory_embed).squeeze(-1)
            pred_life_loss = F.mse_loss(recovered_life_labels, life_labels.float())
            recovery_loss = self.masked_mse_loss(future_trajectory_pred, soh_trajectory, trajectory_mask)
            if return_embedding:
                embedding = decoder_output.mean(dim=1)
                return (output, recovery_loss, pred_life_loss, embedding_alignment_loss, 0.0, embedding)
            return (output, recovery_loss, pred_life_loss, embedding_alignment_loss, 0.0)
        if return_embedding:
            embedding = decoder_output.mean(dim=1)
            return (output, embedding)
        return output

    def masked_mse_loss(self, pred, target, mask):
        valid_pred = pred * mask
        valid_target = target * mask
        squared_error = (valid_pred - valid_target) ** 2
        denom = mask.sum().clamp_min(1.0)
        loss = squared_error.sum() / denom
        return loss

    def _get_cross_attention_mask(self, mask, query_length):
        B, L = mask.shape
        attn_mask = mask.unsqueeze(1).unsqueeze(1)
        attn_mask = attn_mask.expand(-1, -1, query_length, -1)
        attn_mask = attn_mask == 0
        return attn_mask
