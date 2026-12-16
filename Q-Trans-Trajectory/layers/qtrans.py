import torch
from torch import nn

class _QParameterNet(nn.Module):

    def __init__(self, local_dim, condition_dim, feature_dim):
        super().__init__()
        hidden_dim = max(feature_dim, condition_dim)
        self.net = nn.Sequential(nn.Linear(local_dim + condition_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, feature_dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, local_feature, shared_state):
        return self.net(torch.cat([local_feature, shared_state], dim=-1))

class _QAffineCoupling(nn.Module):

    def __init__(self, feature_dim, condition_dim):
        super().__init__()
        if feature_dim % 2 != 0:
            raise ValueError('Q-Trans requires an even representation dimension.')
        half_dim = feature_dim // 2
        self.g1 = _QParameterNet(half_dim, condition_dim, feature_dim)
        self.g2 = _QParameterNet(half_dim, condition_dim, feature_dim)

    @staticmethod
    def coupling_parameters(network, local_feature, shared_state):
        log_scale, shift = network(local_feature, shared_state).chunk(2, dim=-1)
        return (log_scale, shift)

    def transform(self, representation, shared_state):
        feature_a, feature_b = representation.chunk(2, dim=-1)
        log_scale_1, shift_1 = self.coupling_parameters(self.g1, feature_a, shared_state)
        transformed_b = feature_b * torch.exp(log_scale_1) + shift_1
        log_scale_2, shift_2 = self.coupling_parameters(self.g2, transformed_b, shared_state)
        transformed_a = feature_a * torch.exp(log_scale_2) + shift_2
        return torch.cat([transformed_a, transformed_b], dim=-1)

    def inverse_form(self, representation, shared_state):
        feature_a, feature_b = representation.chunk(2, dim=-1)
        log_scale_2, shift_2 = self.coupling_parameters(self.g2, feature_b, shared_state)
        remapped_a = (feature_a - shift_2) * torch.exp(-log_scale_2)
        log_scale_1, shift_1 = self.coupling_parameters(self.g1, remapped_a, shared_state)
        remapped_b = (feature_b - shift_1) * torch.exp(-log_scale_1)
        return torch.cat([remapped_a, remapped_b], dim=-1)

class QTrans(nn.Module):

    def __init__(self, feature_dim):
        super().__init__()
        if feature_dim % 2 != 0:
            raise ValueError('Q-Trans requires an even representation dimension.')
        self.feature_dim = feature_dim
        self.gamma = nn.Parameter(torch.tensor(1.0))
        self.coupling = _QAffineCoupling(feature_dim, feature_dim)

    @staticmethod
    def _quarter_turn(representation):
        feature_u, feature_v = representation.chunk(2, dim=-1)
        return torch.cat([-feature_v, feature_u], dim=-1)

    def _rotate(self, representation, angle):
        while angle.ndim < representation.ndim:
            angle = angle.unsqueeze(-1)
        return torch.cos(angle) * representation + torch.sin(angle) * self._quarter_turn(representation)

    def extract_shared_state(self, cycle_embeddings, curve_attn_mask):
        valid_mask = curve_attn_mask.to(device=cycle_embeddings.device).bool()
        if valid_mask.ndim == 3 and valid_mask.shape[-1] == 1:
            valid_mask = valid_mask.squeeze(-1)
        if valid_mask.shape != cycle_embeddings.shape[:2]:
            raise ValueError('Cycle mask shape must match the batch and cycle axes.')
        shared_states = []
        for batch_index in range(cycle_embeddings.shape[0]):
            valid_embeddings = cycle_embeddings[batch_index][valid_mask[batch_index]]
            valid_count = valid_embeddings.shape[0]
            if valid_count == 0:
                shared_states.append(cycle_embeddings.new_zeros(self.feature_dim))
                continue
            pair_count = valid_count // 2
            terms = []
            if pair_count:
                left = valid_embeddings[:pair_count]
                right = valid_embeddings[-pair_count:].flip(0)
                if valid_count == 1:
                    normalized_time = cycle_embeddings.new_zeros(valid_count)
                else:
                    normalized_time = torch.linspace(0.0, 1.0, valid_count, device=cycle_embeddings.device, dtype=cycle_embeddings.dtype)
                temporal_span = normalized_time[-pair_count:].flip(0) - normalized_time[:pair_count]
                phase = self.gamma.to(cycle_embeddings.dtype) * temporal_span
                pair_state = 0.5 * (self._rotate(left, -phase) + self._rotate(right, phase))
                terms.append(pair_state)
            if valid_count % 2:
                terms.append(valid_embeddings[pair_count:pair_count + 1])
            shared_states.append(torch.cat(terms, dim=0).mean(dim=0))
        return torch.stack(shared_states, dim=0)

    @staticmethod
    def _expand_state(shared_state, representation):
        while shared_state.ndim < representation.ndim:
            shared_state = shared_state.unsqueeze(1)
        return shared_state.expand(*representation.shape[:-1], -1)

    def input_transform(self, cycle_embeddings, shared_state, curve_attn_mask):
        condition = self._expand_state(shared_state, cycle_embeddings)
        transformed = self.coupling.transform(cycle_embeddings, condition)
        valid_mask = curve_attn_mask.to(device=cycle_embeddings.device).bool()
        if valid_mask.ndim == 3 and valid_mask.shape[-1] == 1:
            valid_mask = valid_mask.squeeze(-1)
        if valid_mask.shape != (cycle_embeddings.shape[0], cycle_embeddings.shape[-2]):
            raise ValueError('Mask must match batch and temporal axes.')
        while valid_mask.ndim < cycle_embeddings.ndim - 1:
            valid_mask = valid_mask.unsqueeze(1)
        return torch.where(valid_mask.unsqueeze(-1), transformed, cycle_embeddings)

    def output_transform(self, backbone_output, shared_state, curve_attn_mask=None):
        condition = self._expand_state(shared_state, backbone_output)
        remapped = self.coupling.inverse_form(backbone_output, condition)
        if curve_attn_mask is not None:
            return torch.where(curve_attn_mask.bool().unsqueeze(-1), remapped, backbone_output)
        return remapped
