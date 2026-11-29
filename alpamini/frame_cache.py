"""Frame caching: each frame's vision-tower + projector output is stored under (frame_keys = camera, capture timestamp,
content fingerprint; + grid);
at the next decision only frames not seen before go through the tower (at 10 Hz: the 6 new t0 frames of 22).

The tower attends within each frame, so a cached frame's features are the same computation; the values can differ
in the last bf16 bit from a full 22-frame batch (different kernel shapes), max |diff| 0.03-0.06.
predict() sets model._fc_keys (prompt order) before the forward; None = no caching.
"""
from __future__ import annotations

from collections import OrderedDict

import torch
from transformers.modeling_outputs import BaseModelOutputWithPooling

from .config import FRAME_CACHE_MAX


def install(model):
    vm = model.vlm.model
    orig = vm.get_image_features                      # bound class method
    cache: OrderedDict = OrderedDict()
    model._fc_cache, model._fc_keys, model._fc_stats = cache, None, {"new": 0, "cached": 0}

    def get_image_features(pixel_values, image_grid_thw=None, **kw):
        keys = model._fc_keys
        if keys is None:
            return orig(pixel_values, image_grid_thw, **kw)
        grid = image_grid_thw.tolist()
        assert len(keys) == len(grid), (len(keys), len(grid))
        keys = [(*k, *g) for k, g in zip(keys, grid)]
        rows = image_grid_thw.prod(-1).tolist()
        starts = [0]
        for r in rows:
            starts.append(starts[-1] + r)
        miss = [i for i, k in enumerate(keys) if k not in cache]
        if miss:
            out = orig(torch.cat([pixel_values[starts[i]:starts[i + 1]] for i in miss]), image_grid_thw[miss], **kw)
            for i, feat in zip(miss, out.pooler_output):
                cache[keys[i]] = feat
        else:
            out = BaseModelOutputWithPooling()
        for k in keys:
            cache.move_to_end(k)
        while len(cache) > FRAME_CACHE_MAX:
            cache.popitem(last=False)
        model._fc_stats = {"new": len(miss), "cached": len(keys) - len(miss)}
        out.pooler_output = tuple(cache[k] for k in keys)
        return out

    vm.get_image_features = get_image_features


def clear(model):
    model._fc_cache.clear()
