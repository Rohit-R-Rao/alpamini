"""decode.sample, compiled + CUDA-graphed (the 93 ms configuration; same computation as decode.py).

Uses alpamayo2_edge.accel (mode "tuned", the native model's acceleration), applied to the one-shot path:
  prefill  the thinned prompt through accel's compiled PrefillStep into its FlashKVCache, one CUDA graph per
           KV_BUCKET-padded length
  slots    the ONE bidirectional slot pass (K slots, slot LoRA on), accel's decoder_block, compiled, one CUDA graph
  expert   accel's ExpertAccelerator: the whole Euler loop, one CUDA graph, over prompt + the first n slots
The vision tower runs eager (as for native). Random draws (thinning mask on the CPU RNG, expert noise on the CUDA
RNG) are the same as decode.sample's, so the two paths take the same seed; values differ only in bf16 kernel
rounding (flash attention vs SDPA). The first call of each new shape compiles and captures (~1 min).
"""
from __future__ import annotations

import torch

from . import config as C
from .model import SlotLoRA
from .thin import thinned


class Accelerated:
    def __init__(self, model):
        from alpamayo2_edge.accel import AccelConfig, enable_acceleration
        from alpamayo2_edge.accel.decode import decoder_block
        from alpamayo2_edge.accel.graphs import maybe_compile

        self.model = model
        self.handle = enable_acceleration(model, AccelConfig(mode="tuned", kv_bucket=C.KV_BUCKET))
        if self.handle.skipped:
            raise RuntimeError(f"acceleration unavailable: {self.handle.skipped} (needs flash-attn on a CUDA GPU)")
        self.dec, self.exp = self.handle.accelerators
        lm, head = model.vlm.model.language_model, model.vlm.lm_head

        class SlotStep(torch.nn.Module):
            """decode.sample's slot pass: K slot embeddings, bidirectional over prompt KV + slots, LM head."""

            def __init__(self):
                super().__init__()
                self.text, self.lm_head = lm, head

            def forward(self, hidden, positions, seqlens, k_caches, v_caches):
                cos, sin = self.text.rotary_emb(hidden, positions)
                for i, layer in enumerate(self.text.layers):
                    hidden = decoder_block(layer, hidden, cos, sin, k_caches[i], v_caches[i], seqlens, False)
                return self.lm_head(self.text.norm(hidden))

        self.compiled_slot = maybe_compile(SlotStep(), True, "default")
        self.graphs: dict = {}
        self.n_expert = model.expert.action_space.get_action_space_dims()[0]

    def _graphed(self, name, key, fn, static):
        from alpamayo2_edge.accel.graphs import GraphedCall

        g = self.graphs.get((name, key))
        if g is None:
            g = GraphedCall(name, key, fn, static, stats=self.handle.stats, warmup=self.dec.warmup, cuda_graph=True,
                            device=torch.device("cuda"))
            self.graphs[(name, key)] = g
        return g

    @torch.inference_mode()
    def sample(self, inputs: dict, num_samples: int = 1, steps: int = C.DIFFUSION_STEPS, keep_frac: float = C.KEEP_FRAC,
               timer=None):
        """decode.sample, graphed. Call under bf16 autocast. timer(name) marks the end of a stage (optional)."""
        from alpamayo2_edge.accel.graphs import bucket
        from alpamayo2_edge.models.expert_utils import build_expert_pos_ids_and_attn_mask
        from alpamayo2_edge.models.utils import fuse_traj_tokens

        if num_samples != 1:   # the graphed KV cache holds one row; decode.sample (eager) takes any num_samples
            raise ValueError("accelerated decode draws 1 trajectory per call; use load(accel=False) for more")
        model, vm, dec = self.model, self.model.vlm.model, self.dec
        mark = timer or (lambda _name: None)
        slots = model._oneshot_slots
        K = slots.shape[0]
        anchor = model.config.traj_ids["future_start"]
        hx, hr = inputs["ego_history_xyz"], inputs["ego_history_rot"]
        dev = hx.device
        with thinned(model, inputs["tokenized_data"], keep_frac) as (td, _n_rm):
            ids = fuse_traj_tokens(model.history_traj_tokenizer, model.future_traj_tokenizer, td["input_ids"],
                                   {"ego_history_xyz": hx, "ego_history_rot": hr}, model.config.traj_ids)
            mark("other")
            # Cosmos3EdgeModel.forward's own steps (as accel's _graph_prefill); the decoder stack is graphed
            embeds = vm.get_input_embeddings()(ids)
            img = vm.get_image_features(td["pixel_values"], td["image_grid_thw"], return_dict=True)
            mark("vision")
            img = torch.cat(img.pooler_output, 0).to(embeds.dtype)
            mask, _ = vm.get_placeholder_mask(ids, inputs_embeds=embeds, image_features=img)
            embeds = embeds.masked_scatter(mask, img)
            pos, rd = vm.get_rope_index(ids)            # thinned: the kept tokens' original positions
        lp = ids.shape[1]
        cache = dec._cache(1, bucket(lp + K + self.n_expert, dec.kv_bucket))
        padded = bucket(lp, dec.kv_bucket)
        g = self._graphed("prefill", (cache.max_len, padded), dec.compiled_prefill,
                          (embeds.new_zeros(1, padded, embeds.shape[-1]),
                           torch.zeros(3, 1, padded, dtype=pos.dtype, device=dev), cache.k, cache.v))
        h_in, p_in = g.args[:2]
        h_in[:, :lp].copy_(embeds)
        h_in[:, lp:].zero_()
        p_in[:, :, :lp].copy_(pos[:, :1])
        p_in[:, :, lp:].copy_(pos[:, :1, -1:])
        g()
        cache.start(lp, rd.reshape(-1))
        mark("prefill")
        # one-shot slot pass (slot LoRA on while compiling / capturing; replays need no Python state)
        key = (cache.max_len,)
        if ("slots", key) not in self.graphs:
            SlotLoRA.active = True
            try:
                self._graphed("slots", key, self.compiled_slot,
                              (slots[None].clone(), torch.zeros(3, 1, K, dtype=torch.long, device=dev),
                               torch.zeros(1, dtype=torch.int32, device=dev), cache.k, cache.v))
            finally:
                SlotLoRA.active = False
        g = self.graphs[("slots", key)]
        g.args[1].copy_((lp + rd.view(1, 1, 1)) + torch.arange(K, device=dev).view(1, 1, K))
        g.args[2].fill_(lp)
        logits = g().float().masked_fill(model._oneshot_logit_mask, float("-inf"))
        pred = logits[0].argmax(-1)
        hit = (pred == anchor).nonzero()
        n = int(hit[0, 0]) + 1 if hit.numel() else K
        L = lp + n
        mark("decode")
        # action expert over prompt + the first n slots (accel's graphed Euler loop; noise from the CUDA RNG)
        b = num_samples
        pos_e, mask_e = build_expert_pos_ids_and_attn_mask(
            offset=torch.full((b,), L, device=dev), rope_deltas=rd.view(1, -1).expand(b, -1), kv_cache_seq_len=L,
            n_diffusion_tokens=self.n_expert, b_star=b, device=dev,
            prefix_mask=torch.ones(b, L, dtype=torch.long, device=dev))
        x = self.exp.sample_actions(cache, L, pos_e, mask_e, b, dev, {"inference_step": steps})
        mark("expert")
        xyz, rot = model.expert.action_space.action_to_traj(
            x, hx[:, -1].expand(b, *hx.shape[2:]), hr[:, -1].expand(b, *hr.shape[2:]))
        text = model.tokenizer.decode(pred[: n - 1 if hit.numel() else n].tolist(), skip_special_tokens=False)
        mark("other")
        return xyz[None, None], rot[None, None], text
