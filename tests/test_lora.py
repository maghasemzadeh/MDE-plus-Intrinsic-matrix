"""Unit tests for LoRA on the DINOv2 backbone (util/lora.py). CPU only, no weights."""

import os
import sys

import pytest

torch = pytest.importorskip('torch')

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_METRIC = os.path.join(_ROOT, 'models', 'raw_models', 'DepthAnythingV2-revised', 'metric_depth')
if _METRIC not in sys.path:
    sys.path.insert(0, _METRIC)

from util.lora import LoRALinear, inject_lora, is_lora_param, merged_state_dict  # noqa: E402
from depth_anything_v2.dpt import DepthAnythingV2  # noqa: E402

VITS = dict(encoder='vits', features=64, out_channels=[48, 96, 192, 384])


def build(use_k=True):
    torch.manual_seed(0)
    return DepthAnythingV2(**VITS, use_camera_intrinsics=use_k).eval()


def inputs():
    torch.manual_seed(1)
    x = torch.randn(1, 3, 70, 98)
    K = torch.tensor([[[500.0, 0, 49], [0, 500.0, 35], [0, 0, 1]]])
    return x, K


def randomize_lora(model):
    """Make the updates non-zero, as they are after training."""
    torch.manual_seed(2)
    for n, p in model.named_parameters():
        if n.endswith('.lora_B'):
            torch.nn.init.normal_(p, std=0.05)


def test_injection_is_identity_at_start():
    model = build()
    x, K = inputs()
    with torch.no_grad():
        before = model(x, K)
        n = inject_lora(model.pretrained, rank=4, targets='q,v')
        after = model(x, K)
    assert n == 12  # one fused qkv layer per ViT-S block
    assert torch.equal(before, after)


def test_only_lora_weights_are_new_and_trainable_in_backbone():
    model = build()
    keys_before = set(model.state_dict())
    for p in model.pretrained.parameters():
        p.requires_grad = False
    inject_lora(model.pretrained, rank=4, targets='q,v,proj,fc1,fc2')
    new = set(model.state_dict()) - keys_before
    assert new and all(is_lora_param(k) for k in new)
    trainable = [n for n, p in model.pretrained.named_parameters() if p.requires_grad]
    assert trainable and all(is_lora_param(n) for n in trainable)
    # 12 blocks x (qkv, proj, fc1, fc2) x (A, B)
    assert len(trainable) == 12 * 4 * 2


def test_qv_targets_leave_k_rows_untouched():
    model = build()
    inject_lora(model.pretrained, rank=4, targets='q,v')
    randomize_lora(model)
    layer = model.pretrained.blocks[0].attn.qkv
    assert isinstance(layer, LoRALinear)
    delta = layer.delta_weight()
    dim = layer.out_features // 3
    assert delta[:dim].abs().sum() > 0
    assert delta[dim:2 * dim].abs().sum() == 0
    assert delta[2 * dim:].abs().sum() > 0


def test_merged_checkpoint_loads_into_plain_model_with_same_output():
    model = build()
    plain_keys = set(model.state_dict())
    inject_lora(model.pretrained, rank=8, alpha=16, targets='q,k,v,proj,fc1,fc2')
    randomize_lora(model)
    x, K = inputs()
    with torch.no_grad():
        adapted = model(x, K)
    state = merged_state_dict(model)
    assert set(state) == plain_keys

    plain = build()
    with torch.no_grad():
        untouched = plain(x, K)
    plain.load_state_dict(state, strict=True)
    with torch.no_grad():
        merged = plain(x, K)
    assert not torch.allclose(untouched, adapted, atol=1e-4)  # the update does something
    assert torch.allclose(merged, adapted, rtol=1e-4, atol=1e-5)
    # merging did not alter the live model
    with torch.no_grad():
        assert torch.equal(model(x, K), adapted)


def test_gradients_reach_lora_but_not_base_weights():
    model = build().train()
    for p in model.pretrained.parameters():
        p.requires_grad = False
    inject_lora(model.pretrained, rank=4, targets='q,v')
    randomize_lora(model)
    x, K = inputs()
    model(x, K).mean().backward()
    layer = model.pretrained.blocks[0].attn.qkv
    assert layer.weight.grad is None
    assert layer.lora_A.grad is not None and layer.lora_A.grad.abs().sum() > 0
    assert layer.lora_B.grad is not None


def test_merged_state_dict_without_lora_is_plain_state_dict():
    model = build(use_k=False)
    state = merged_state_dict(model)
    ref = model.state_dict()
    assert set(state) == set(ref)
    assert all(torch.equal(state[k], ref[k]) for k in ref)


def test_bad_targets_raise():
    model = build(use_k=False)
    with pytest.raises(ValueError):
        inject_lora(model.pretrained, rank=4, targets='q,bogus')
    with pytest.raises(ValueError):
        inject_lora(model.pretrained, rank=0, targets='q')
