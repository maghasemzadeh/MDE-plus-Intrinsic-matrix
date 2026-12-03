"""LoRA (low-rank adaptation) for the DINOv2 backbone.

A LoRALinear keeps the pretrained weight W frozen and learns a low-rank update

    W' = W + (alpha / rank) * B @ A,     A: (rank, in),  B: (out, rank)

B starts at zero, so a freshly injected model computes exactly what the
pretrained model does. Only A and B are trained.

Checkpoints are written with the update folded into W (merged_state_dict), so
they have the ordinary DepthAnythingV2 key layout and every loader in the
project reads them without knowing LoRA was used.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Target name -> (attribute holding the nn.Linear, thirds of its output that are adapted).
# DINOv2 computes q, k and v with one fused Linear(dim, 3*dim): rows [0, dim) are
# q, [dim, 2*dim) are k and [2*dim, 3*dim) are v.
_QKV_SLOT = {'q': 0, 'k': 1, 'v': 2}
VALID_TARGETS = ('q', 'k', 'v', 'proj', 'fc1', 'fc2')


class LoRALinear(nn.Linear):
    """nn.Linear with a trainable low-rank update on a frozen weight.

    Subclasses nn.Linear so `weight` and `bias` keep their state-dict names.
    `row_mask` (out_features,) restricts the update to some output rows; it is
    how q/v are adapted inside the fused qkv layer while k is left untouched.
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float, row_mask=None):
        super().__init__(base.in_features, base.out_features, bias=base.bias is not None,
                         device=base.weight.device, dtype=base.weight.dtype)
        if rank <= 0:
            raise ValueError(f'LoRA rank must be positive, got {rank}')
        # Share the pretrained tensors rather than copy them.
        self.weight = base.weight
        self.bias = base.bias
        self.weight.requires_grad = False
        if self.bias is not None:
            self.bias.requires_grad = False

        self.rank = rank
        self.scaling = alpha / rank
        kw = dict(device=base.weight.device, dtype=base.weight.dtype)
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, **kw))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, **kw))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        if row_mask is None:
            row_mask = torch.ones(base.out_features, **kw)
        # Not persistent: it is fixed by the configuration, and checkpoints are
        # saved merged anyway.
        self.register_buffer('row_mask', row_mask.to(**kw).reshape(-1, 1), persistent=False)

    def delta_weight(self) -> torch.Tensor:
        """The update in the shape of `weight`."""
        return (self.lora_B * self.row_mask) @ self.lora_A * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight, self.bias)
        update = F.linear(F.linear(x, self.lora_A), self.lora_B * self.row_mask)
        return out + update * self.scaling

    def extra_repr(self) -> str:
        return f'{super().extra_repr()}, lora_rank={self.rank}, lora_scaling={self.scaling:g}'


def parse_targets(targets):
    """'q,v' or ['q', 'v'] -> validated list of target names."""
    if isinstance(targets, str):
        targets = [t.strip() for t in targets.split(',') if t.strip()]
    targets = list(dict.fromkeys(targets))
    bad = [t for t in targets if t not in VALID_TARGETS]
    if bad or not targets:
        raise ValueError(f'invalid LoRA targets {bad or targets}; choose from {VALID_TARGETS}')
    return targets


def inject_lora(backbone: nn.Module, rank: int, alpha: float = None, targets='q,v'):
    """Replace the targeted Linear layers of every transformer block by LoRALinear.

    backbone: the DINOv2 module (model.pretrained).
    targets:  any of q, k, v (slices of the fused attention qkv layer),
              proj (attention output projection), fc1, fc2 (block MLP).
    Returns the number of layers that were wrapped.
    """
    targets = parse_targets(targets)
    alpha = float(rank if alpha is None else alpha)
    qkv_slots = [_QKV_SLOT[t] for t in targets if t in _QKV_SLOT]
    wrapped = 0

    for module in list(backbone.modules()):
        qkv = getattr(module, 'qkv', None)
        is_attention = isinstance(qkv, nn.Linear)
        if is_attention and qkv_slots and not isinstance(qkv, LoRALinear):
            dim = qkv.out_features // 3
            mask = torch.zeros(qkv.out_features)
            for slot in qkv_slots:
                mask[slot * dim:(slot + 1) * dim] = 1.0
            module.qkv = LoRALinear(qkv, rank, alpha, row_mask=mask)
            wrapped += 1
        for name in ('proj', 'fc1', 'fc2'):
            if name not in targets:
                continue
            # 'proj' only inside attention modules (patch_embed.proj is a conv).
            if name == 'proj' and not is_attention:
                continue
            layer = getattr(module, name, None)
            if isinstance(layer, nn.Linear) and not isinstance(layer, LoRALinear):
                setattr(module, name, LoRALinear(layer, rank, alpha))
                wrapped += 1

    if wrapped == 0:
        raise RuntimeError(f'LoRA targets {targets} matched no layer in the backbone')
    return wrapped


def is_lora_param(name: str) -> bool:
    return name.endswith('.lora_A') or name.endswith('.lora_B')


def lora_parameters(model: nn.Module):
    return [p for n, p in model.named_parameters() if is_lora_param(n)]


@torch.no_grad()
def merged_state_dict(model: nn.Module):
    """state_dict with every LoRA update folded into its base weight.

    The result has no lora_* keys: it is an ordinary DepthAnythingV2 state dict.
    The live model is left unchanged, so training can continue. For a model
    without LoRA this is simply model.state_dict().
    """
    state = dict(model.state_dict())
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            state[f'{name}.weight'] = module.weight.detach() + module.delta_weight().to(module.weight.dtype)
            del state[f'{name}.lora_A'], state[f'{name}.lora_B']
    return state
