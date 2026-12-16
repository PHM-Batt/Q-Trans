import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from layers.qtrans import QTrans


def main():
    torch.set_printoptions(precision=6, sci_mode=False)
    model = QTrans(2).double()
    with torch.no_grad():
        model.gamma.fill_(0.5)
    e = torch.tensor([[[1.0, 0.0], [1.0, 0.2]]], dtype=torch.float64)
    mask = torch.ones(1, 2, dtype=torch.bool)
    c = (e[:, 0] + e[:, 1]) / 2
    d = (e[:, 1] - e[:, 0]) / 2
    state = model.extract_shared_state(e, mask)
    direct = math.cos(0.5) * c + math.sin(0.5) * model._quarter_turn(d)
    torch.testing.assert_close(state, direct)
    identity = model.input_transform(e, state, mask)
    torch.testing.assert_close(identity, e)
    with torch.no_grad():
        first = model.coupling.g1.net[0]
        last = model.coupling.g1.net[-1]
        first.weight.zero_()
        first.bias.zero_()
        first.weight[0, 2] = 1
        last.weight.zero_()
        last.bias.zero_()
        last.bias[0] = math.log(2)
        last.weight[1, 0] = 1
    condition = model._expand_state(state, e)
    log_scale_1, shift_1 = model.coupling.coupling_parameters(model.coupling.g1, e[..., :1], condition)
    transformed = model.input_transform(e, state, mask)
    log_scale_2, shift_2 = model.coupling.coupling_parameters(model.coupling.g2, transformed[..., 1:], condition)
    backbone_output = transformed.mean(1) + e.new_tensor([0.0, 0.2])
    remapped = model.output_transform(backbone_output, state)
    prediction = remapped.sum(-1)
    restored = model.output_transform(transformed, state)
    torch.testing.assert_close(restored, e)
    torch.testing.assert_close(remapped, e.new_tensor([[1.0, 0.2]]))
    torch.testing.assert_close(prediction, e.new_tensor([1.2]))
    values = dict(example='two-cycle numerical illustration', embeddings=e, valid_mask=mask, shared_component=c, directed_component=d, quarter_turn=model._quarter_turn(d), temporal_span=e.new_tensor([1.0]), phase=model.gamma, Q=state, identity_initialization=identity, log_scale_1=log_scale_1, shift_1=shift_1, log_scale_2=log_scale_2, shift_2=shift_2, transformed_cycles=transformed, backbone_output=backbone_output, output_remapping=remapped, prediction=prediction, fixed_condition_round_trip=restored)
    print(json.dumps({k: v.detach().tolist() if isinstance(v, torch.Tensor) else v for k, v in values.items()}, indent=2))


if __name__ == '__main__':
    main()
