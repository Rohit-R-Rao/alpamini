"""One-shot reasoning decode + action expert, eager (accel.py is the same computation compiled + CUDA-graphed).

  thinned prompt prefill (slot LoRA off) -> ONE bidirectional pass over the 40 slots (slot LoRA on)
  -> n = first slot whose argmax is <traj_future_start> (+1) -> the expert reads prompt KV + the first n slot KV
  -> 10 Euler steps of flow matching -> trajectory.
"""
from __future__ import annotations

import torch
from transformers import DynamicCache

from . import config as C
from .model import SlotLoRA
from .thin import thinned


def _expert_velocity(model, kv, x, t, prefix_len, rope_deltas):
    from alpamayo2_edge.models.expert_utils import build_expert_pos_ids_and_attn_mask

    b = x.shape[0]
    n_tok = model.expert.action_space.get_action_space_dims()[0]
    cache = DynamicCache(ddp_cache_data=[(k.expand(b, -1, -1, -1), v.expand(b, -1, -1, -1)) for k, v in kv])
    pos, mask = build_expert_pos_ids_and_attn_mask(
        offset=torch.full((b,), prefix_len, device=x.device), rope_deltas=rope_deltas.expand(b, -1),
        kv_cache_seq_len=prefix_len, n_diffusion_tokens=n_tok, b_star=b, device=x.device,
        prefix_mask=torch.ones(b, prefix_len, dtype=torch.long, device=x.device))
    ex = model.expert
    emb = ex.action_in_proj(x, t).reshape(b, n_tok, -1)
    hs = ex.expert(inputs_embeds=emb, position_ids=pos, past_key_values=cache, attention_mask=mask,
                   use_cache=True, is_causal=False).last_hidden_state
    return ex.action_out_proj(hs).reshape(b, *ex.action_space.get_action_space_dims())


@torch.inference_mode()
def sample(model, inputs: dict, num_samples: int = 1, steps: int = C.DIFFUSION_STEPS, keep_frac: float = C.KEEP_FRAC):
    """Call under bf16 autocast. Returns xyz (1, 1, S, T, 3), rot (1, 1, S, T, 3, 3), reasoning text."""
    from alpamayo2_edge.models.utils import fuse_traj_tokens

    vm, lm = model.vlm.model, model.vlm.model.language_model
    dev = inputs["ego_history_xyz"].device
    slots = model._oneshot_slots
    K = slots.shape[0]
    anchor = model.config.traj_ids["future_start"]
    hx, hr = inputs["ego_history_xyz"], inputs["ego_history_rot"]
    with thinned(model, inputs["tokenized_data"], keep_frac) as (td, _n_rm):
        ids = fuse_traj_tokens(model.history_traj_tokenizer, model.future_traj_tokenizer, td["input_ids"],
                               {"ego_history_xyz": hx, "ego_history_rot": hr}, model.config.traj_ids)
        SlotLoRA.active = False
        cache = DynamicCache()
        vm(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=td["pixel_values"],
           image_grid_thw=td["image_grid_thw"], mm_token_type_ids=td["mm_token_type_ids"],
           past_key_values=cache, use_cache=True)
        rd = vm.rope_deltas
    lp = ids.shape[1]
    # first CoT position (all 3 RoPE axes equal for text) = kept length + rope_deltas = full prompt length + deltas
    slot_pos = ((lp + rd.view(1, 1, 1)) + torch.arange(K, device=dev).view(1, 1, K)).expand(3, 1, K)
    SlotLoRA.active = True
    try:
        out = lm(inputs_embeds=slots[None], position_ids=slot_pos, past_key_values=cache, use_cache=True,
                 attention_mask=torch.ones(1, 1, K, lp + K, dtype=torch.bool, device=dev))
    finally:
        SlotLoRA.active = False
    logits = model.vlm.lm_head(out.last_hidden_state[0]).float().masked_fill(model._oneshot_logit_mask, float("-inf"))
    pred = logits.argmax(-1)
    hit = (pred == anchor).nonzero()
    n = int(hit[0, 0]) + 1 if hit.numel() else K
    L = lp + n
    kv = [(layer.keys[..., :L, :], layer.values[..., :L, :]) for layer in cache.layers]
    dims = model.expert.action_space.get_action_space_dims()
    x = torch.randn(num_samples, *dims, device=dev)
    ts = torch.linspace(0.0, 1.0, steps + 1, device=dev)
    for i in range(steps):
        x = x + (ts[i + 1] - ts[i]) * _expert_velocity(
            model, kv, x, ts[i].view(1, 1, 1).expand(num_samples, 1, 1), L, rd).float()
    xyz, rot = model.expert.action_space.action_to_traj(
        x, hx[:, -1].expand(num_samples, *hx.shape[2:]), hr[:, -1].expand(num_samples, *hr.shape[2:]))
    text = model.tokenizer.decode(pred[: n - 1 if hit.numel() else n].tolist(), skip_special_tokens=False)
    return xyz[None, None], rot[None, None], text
