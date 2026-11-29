"""alpamini: compressed Alpamayo2-Edge for low-latency driving (93 ms per decision on one GPU vs 264 ms native).

  native LM (unchanged) + width-pruned vision tower / projector at per-camera resolution + retrained action expert
  + one-shot reasoning decode (40 slots, one bidirectional pass, slot LoRA) + 25 % past-frame token thinning
  (front tele exempt) + frame caching + torch.compile / CUDA graphs.

  import alpamini
  model = alpamini.load()                          # downloads nvidia/Alpamayo2-Edge + alpamini weights
  out = alpamini.predict(model, raw_sample)        # raw sample: see preprocess.py
  out["xyz"] (S, 64, 3)  out["rot"] (S, 64, 3, 3)  out["cot_text"]     (6.4 s at 10 Hz, ego frame at t0)

Call predict once per decision, in time order, at 10 Hz: frames seen at earlier decisions come from the caches.
Settings: config.py. Latency: bench.py.
"""
from __future__ import annotations

import torch

from . import config
from .decode import sample
from .model import load
from .preprocess import GpuPreprocessor, frame_keys, prepare_inputs

__version__ = "1.0.0"
__all__ = ["clear_frame_cache", "config", "load", "predict", "prepare_inputs", "sample"]


def _preprocessor(model):
    if getattr(model, "_alpamini_pre", None) is None:
        model._alpamini_pre = GpuPreprocessor(model)
    return model._alpamini_pre


def clear_frame_cache(model):
    """Forget every cached frame (both caches). Not needed between clips (keys carry a content fingerprint)."""
    model._fc_cache.clear()
    _preprocessor(model).clear()


def predict(model, raw: dict, num_samples: int = 1, seed: int | None = None, device="cuda", timer=None) -> dict:
    """One driving decision. Accelerated (CUDA graphs) when the model was loaded with accel and num_samples == 1,
    else the eager path. timer(name): optional stage marks (bench.py)."""
    fc = config.FRAME_CACHE
    inputs = _preprocessor(model)(raw, cache=fc)
    if timer:
        timer("pre")
    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    model._fc_keys = frame_keys(raw) if fc else None
    acc = model._alpamini_accel
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            if acc is not None and num_samples == 1:
                xyz, rot, text = acc.sample(inputs, timer=timer)
            else:
                xyz, rot, text = sample(model, inputs, num_samples)
    finally:
        model._fc_keys = None
    return {"xyz": xyz[0, 0].float().cpu(), "rot": rot[0, 0].float().cpu(), "cot_text": text,
            "frame_cache": {"preprocess": dict(_preprocessor(model).stats), "vision": dict(model._fc_stats)}}
