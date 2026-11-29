"""Build alpamini on top of the native Alpamayo2-Edge checkpoint.

  native Alpamayo2-Edge (LM, tokenizer, embeddings, lm_head: unchanged, loaded from the Hub)
  + alpamini vision tower + projector  (width-pruned: 12 heads, MLP 3200; rank-64 parallel adapter per block)
  + alpamini action expert
  + slot LoRA (rank 128) on every LM linear, ACTIVE ONLY during the one-shot slot pass, + 40 slot embeddings
  + frame cache on the vision tower (frame_cache.py) + torch.compile / CUDA graphs (accel.py)
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from . import config as C

LM_LINEARS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.fc1", "mlp.fc2")
DTYPE = torch.bfloat16


class VisionBlockAdapter(nn.Module):
    """up(gelu_tanh(down(LayerNorm(x)))) on a vision block's input x, added to the block output"""

    def __init__(self, dim: int, rank: int, eps: float = 1e-6, device=None, dtype=None):
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        self.adapter_norm = nn.LayerNorm(dim, eps=eps, **kw)
        self.adapter_down = nn.Linear(dim, rank, **kw)
        self.adapter_up = nn.Linear(rank, dim, **kw)
        self.active = True

    def forward(self, x):
        return self.adapter_up(F.gelu(self.adapter_down(self.adapter_norm(x)), approximate="tanh"))


def adapter_hook(module, args, out):
    a = module.adapter
    return out + a(args[0]).to(out.dtype) if a.active else out


class SlotLoRA(nn.Module):
    """y = base(x) + scale * B A x while SlotLoRA.active (the reasoning-slot pass only)."""
    active = False

    def __init__(self, base: nn.Linear, A: torch.Tensor, B: torch.Tensor, alpha: float):
        super().__init__()
        self.base = base
        self.register_buffer("A", A.to(base.weight.device, DTYPE))
        self.register_buffer("B", B.to(base.weight.device, DTYPE))
        self.scale = alpha / A.shape[0]

    def forward(self, x):
        y = self.base(x)
        if SlotLoRA.active:
            y = y + (F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype)) * self.scale).to(y.dtype)
        return y


def _set(root, name, module):
    parent, _, attr = name.rpartition(".")
    setattr(root.get_submodule(parent) if parent else root, attr, module)


def _install_vision(model, f, device):
    """Make the native vision tower match the stored (pruned + adapter) tensors, then load them strictly."""
    vis, proj = model.vlm.model.visual, model.vlm.model.projector
    pre_v, pre_p = "vlm.model.visual.", "vlm.model.projector."
    shapes = {k[len(pre_v):]: tuple(f.get_slice(k).get_shape()) for k in f.keys() if k.startswith(pre_v)}
    for name, mod in list(vis.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        w = shapes[f"{name}.weight"]
        has_bias = f"{name}.bias" in shapes
        if tuple(mod.weight.shape) == w and (mod.bias is not None) == has_bias:
            continue
        _set(vis, name, nn.Linear(w[1], w[0], bias=has_bias, device=device, dtype=DTYPE))
        if name.endswith(".q_proj"):                       # vision attention heads follow q_proj
            att = vis.get_submodule(name.rpartition(".")[0])
            att.num_heads = w[0] // att.head_dim
    for i, layer in enumerate(vis.encoder.layers):
        key = f"encoder.layers.{i}.adapter.adapter_down.weight"
        if key in shapes:
            rank, dim = shapes[key]
            layer.adapter = VisionBlockAdapter(dim, rank, device=device, dtype=DTYPE)
            layer.register_forward_hook(adapter_hook)
    vis.load_state_dict({k: f.get_tensor(pre_v + k) for k in shapes}, strict=True)
    proj.load_state_dict({k[len(pre_p):]: f.get_tensor(k) for k in f.keys() if k.startswith(pre_p)}, strict=True)


def _install_expert(model, f, device):
    ex = model.expert
    params, bufs = dict(ex.named_parameters()), dict(ex.named_buffers())
    p_keys = {k[len("expert."):] for k in f.keys() if k.startswith("expert.")}
    b_keys = {k[len("buffer.expert."):] for k in f.keys() if k.startswith("buffer.expert.")}
    assert p_keys == set(params), (sorted(set(params) ^ p_keys)[:5])
    assert b_keys == set(bufs), (sorted(set(bufs) ^ b_keys)[:5])
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(f.get_tensor("expert." + k).to(p.device, p.dtype))
    for k in b_keys:                                       # bit-identical to the evaluated expert
        mod_name, _, attr = k.rpartition(".")
        ex.get_submodule(mod_name)._buffers[attr] = f.get_tensor("buffer.expert." + k).to(device)


def _install_slots(model, f, device):
    lm = model.vlm.model.language_model
    for li, layer in enumerate(lm.layers):
        for path in LM_LINEARS:
            parent_name, leaf = path.rsplit(".", 1)
            parent = layer.get_submodule(parent_name)
            setattr(parent, leaf, SlotLoRA(getattr(parent, leaf), f.get_tensor(f"lora.{li}.{path}.A"),
                                           f.get_tensor(f"lora.{li}.{path}.B"), C.LORA_ALPHA))
    model._oneshot_slots = f.get_tensor("slots").to(device, DTYPE)
    cfg, ids = model.config, model.config.traj_ids
    mask = torch.zeros(model.vlm.lm_head.out_features, dtype=torch.bool, device=device)
    mask[ids["history_id0"]: ids["history_id0"] + cfg.history_vocab_size] = True
    mask[ids["future_id0"]: ids["future_id0"] + cfg.future_vocab_size] = True
    eos = model.vlm.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos or [])
    mask[[e for e in eos if e != ids["future_start"]]] = True
    model._oneshot_logit_mask = mask


def resolve_weights(weights=None) -> str:
    """Local file / dir holding WEIGHTS_FILE, the file next to the package (Hub repo clone), else the Hub (REPO_ID)."""
    w = weights or C.WEIGHTS_PATH
    beside = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), C.WEIGHTS_FILE)
    if w is None and os.path.isfile(beside):            # a clone of the Hub repo (pip install -e .)
        return beside
    if w is None:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(C.REPO_ID, C.WEIGHTS_FILE)
    w = os.path.expanduser(str(w))
    return os.path.join(w, C.WEIGHTS_FILE) if os.path.isdir(w) else w


def load(device: str = "cuda", native_checkpoint: str = C.NATIVE_CHECKPOINT, weights=None, accel: bool = C.ACCEL):
    """alpamini in bf16 on `device`, eval mode. accel: compile + CUDA-graph the decode (first calls capture)."""
    from alpamayo2_edge.checkpoint import load_model
    from huggingface_hub import constants as hf_constants

    from .frame_cache import install as install_frame_cache

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    local = os.path.isdir(os.path.expanduser(str(native_checkpoint)))
    kw = {} if local else {"revision": C.NATIVE_REVISION}
    model, _ = load_model(native_checkpoint, local_files_only=local or hf_constants.HF_HUB_OFFLINE, device=device,
                          dtype="bfloat16", attn_implementation="sdpa", **kw)
    weights = resolve_weights(weights)
    with safe_open(str(weights), framework="pt", device="cpu") as f:
        n_used = len(list(f.keys()))
        _install_vision(model, f, device)
        _install_expert(model, f, device)
        _install_slots(model, f, device)
    model.requires_grad_(False)
    model.eval()
    model._thin_exempt = tuple(C.THIN_EXEMPT)
    model.alpamini = {"weights": str(weights), "n_tensors": n_used}
    install_frame_cache(model)          # inactive unless predict() passes frame keys (config.FRAME_CACHE)
    torch.cuda.empty_cache()
    model._alpamini_accel = None
    if accel:
        from .accel import Accelerated

        model._alpamini_accel = Accelerated(model)
    return model
