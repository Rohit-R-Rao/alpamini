"""Raw sample -> model inputs at alpamini's per-camera resolution.

Raw sample = the dict alpamayo2_edge expects: image_frames (22, 1, 3, H, W) uint8, camera_indices (22,),
absolute_timestamps (22,) us, ego_history_xyz (1, 20, 3), ego_history_rot (1, 20, 3, 3), nav_text [str].
Frames: cameras 1 and 6 at t0 - 2.0 / 1.0 / 0.5 / 0.1 / 0 s, cameras 0, 2, 3, 5 at t0 - 1.0 / 0.1 / 0 s.
"""
from __future__ import annotations

from collections import OrderedDict

import torch

from .config import CAMERA_SIDES, FRAME_CACHE_MAX

GPU_RESIZE = True   # per-frame bicubic resize on the GPU (as in the sim runs); False = CPU path used in training
_PROCESSORS: dict = {}


def _install_processor_cache():
    from alpamayo2_edge import helper

    if getattr(helper.get_processor, "_cached", False):
        return
    orig = helper.get_processor

    def cached(tokenizer, model_config):
        if id(tokenizer) not in _PROCESSORS:
            _PROCESSORS[id(tokenizer)] = orig(tokenizer, model_config)
        return _PROCESSORS[id(tokenizer)]

    cached._cached = True
    helper.get_processor = cached


def pixel_bounds(bounds: dict | None = None) -> dict[int, tuple[int, int]]:
    from alpamayo2_edge.sample import CAMERA_PIXEL_BOUNDS

    base = {int(c): tuple(v) for c, v in (bounds or CAMERA_PIXEL_BOUNDS).items()}
    return {c: (int(lo * CAMERA_SIDES.get(c, 1.0) ** 2), int(hi * CAMERA_SIDES.get(c, 1.0) ** 2))
            for c, (lo, hi) in base.items()}


def frame_keys(raw: dict) -> list[tuple[int, int, int]]:
    """(camera, capture timestamp, content fingerprint) per image in prompt order (upstream sorts by camera, then
    timestamp). The fingerprint (sum of a sparse pixel grid) keeps two clips with equal timestamps apart."""
    from alpamayo2_edge.sample import canonical_frame_order

    order = canonical_frame_order(raw["camera_indices"], raw["absolute_timestamps"])
    fr = raw["image_frames"]
    return [(int(raw["camera_indices"][i]), int(raw["absolute_timestamps"][i]),
             int(fr[i, ..., ::37, ::41].sum())) for i in order.tolist()]


def prepare_inputs(model, raw: dict, device="cuda") -> dict:
    from alpamayo2_edge import helper

    _install_processor_cache()
    data = dict(raw)
    data["camera_pixel_bounds"] = pixel_bounds(raw.get("camera_pixel_bounds"))
    orig_resize = helper.resize
    if GPU_RESIZE and torch.device(device).type == "cuda":
        helper.resize = lambda frame, size, interpolation: orig_resize(
            frame.to(device, non_blocking=True), size, interpolation=interpolation).cpu()
    try:
        p = helper.prepare_model_inputs(data, model.config, model.tokenizer)
    finally:
        helper.resize = orig_resize
    td = {k: v.contiguous() for k, v in p["tokenized_data"].items()}
    td["pixel_values"] = td["pixel_values"].to(torch.bfloat16)
    return {"tokenized_data": {k: v.to(device) for k, v in td.items()},
            "ego_history_xyz": p["ego_history_xyz"].to(device),
            "ego_history_rot": p["ego_history_rot"].to(device)}


class GpuPreprocessor:
    """prepare_inputs with every pixel op on the GPU, cached prompt tokens and a per-frame cache of preprocessed
    patches (same math: GPU bicubic resize, the processor's patchify, float32 normalize, bf16 cast, equal to
    prepare_inputs). Frames are cached under (frame_keys, target size), LRU,
    FRAME_CACHE_MAX entries; at 10 Hz only the 6 new t0 frames of 22 are preprocessed per decision."""

    def __init__(self, model, device="cuda"):
        from alpamayo2_edge import helper

        _install_processor_cache()
        ip = helper.get_processor(model.tokenizer, model.config).image_processor
        self.model, self.device = model, torch.device(device)
        self.p, self.m, self.c, self.tp = ip.patch_size, ip.merge_size, len(ip.image_mean), ip.temporal_patch_size
        scale = 1.0 / ip.rescale_factor
        self.mean = (torch.tensor(ip.image_mean, dtype=torch.float32) * scale).to(self.device).reshape(1, 1, -1, 1)
        self.std = (torch.tensor(ip.image_std, dtype=torch.float32) * scale).to(self.device).reshape(1, 1, -1, 1)
        self.templates: dict = {}
        self.frames: OrderedDict = OrderedDict()
        self.stats = {"new": 0, "cached": 0}

    def clear(self):
        self.frames.clear()

    def _template(self, raw, order):
        from alpamayo2_edge.chat_template import relative_time_labels

        # the prompt only sees capture times as 0.1 s labels (<t=-0.1s>), so key on those: real camera timestamps
        # jitter by a few ms and would miss the cache at every decision
        key = (tuple(raw["nav_text"]), tuple(raw["camera_indices"][order].tolist()),
               tuple(relative_time_labels(raw["absolute_timestamps"][order])), tuple(raw["image_frames"].shape[-2:]))
        if key not in self.templates:   # once per prompt layout: the reference path (tokens identical by construction)
            td = prepare_inputs(self.model, raw, self.device)["tokenized_data"]
            g = td["image_grid_thw"].cpu()
            if len(self.templates) > 16:
                self.templates.clear()
            self.templates[key] = ({k: v for k, v in td.items() if k != "pixel_values"},
                                   [(int(h) * self.p, int(w) * self.p) for _, h, w in g.tolist()])
        return self.templates[key]

    def _patches(self, x):
        """(B, 3, H, W) uint8 -> list of (H/p * W/p, p*p*C*tp) normalized bf16, the processor's layout."""
        b, c, h, w = x.shape
        p, m = self.p, self.m
        gh, gw = h // p, w // p
        x = x.reshape(b, c, gh // m, m, p, gw // m, m, p).permute(0, 2, 5, 3, 6, 4, 7, 1)
        x = x.unsqueeze(-1).expand(*x.shape, self.tp).reshape(b, gh * gw, p * p, c, self.tp).float()
        x = (x - self.mean) / self.std
        return list(x.reshape(b, gh * gw, -1).to(torch.bfloat16).unbind(0))

    def __call__(self, raw, cache: bool = True):
        from alpamayo2_edge.sample import canonical_frame_order
        from torchvision.transforms.functional import InterpolationMode, resize

        order = canonical_frame_order(raw["camera_indices"], raw["absolute_timestamps"])
        td, sizes = self._template(raw, order)
        keys = [(*k, *sizes[j]) for j, k in enumerate(frame_keys(raw))]
        out = [self.frames.get(k) if cache else None for k in keys]
        todo = [j for j, o in enumerate(out) if o is None]
        by_size: dict = {}
        for j in todo:
            by_size.setdefault(sizes[j], []).append(j)
        for (h, w), js in by_size.items():
            fr = raw["image_frames"][[int(order[j]) for j in js]].reshape(len(js), 3, *raw["image_frames"].shape[-2:])
            x = resize(fr.to(self.device, non_blocking=True), [h, w], interpolation=InterpolationMode.BICUBIC)
            for j, pt in zip(js, self._patches(x)):
                out[j] = pt
        if cache:
            for k, o in zip(keys, out):
                self.frames[k] = o
                self.frames.move_to_end(k)
            while len(self.frames) > FRAME_CACHE_MAX:
                self.frames.popitem(last=False)
        self.stats = {"new": len(todo), "cached": len(keys) - len(todo)}
        return {"tokenized_data": {**td, "pixel_values": torch.cat(out, 0)},
                "ego_history_xyz": raw["ego_history_xyz"].reshape(1, 1, -1, 3).to(self.device),
                "ego_history_rot": raw["ego_history_rot"].reshape(1, 1, -1, 3, 3).to(self.device)}
