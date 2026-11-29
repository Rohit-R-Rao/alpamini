#!/usr/bin/env python
"""Per-decision latency of the shipped configuration (CUDA graphs + frame caching), per stage.

  python -m alpamini.bench                 # one decision of a PhysicalAI-AV clip

Steady state at 10 Hz is emulated: before every timed call the 6 t0 frames are
evicted from both frame caches (they are new at every decision), the 16 past frames stay cached.
Per sample: WARMUP calls (compile + graph capture), then RUNS timed calls with per-stage syncs and RUNS plain calls
(end-to-end syncs only). Medians. Needs the PhysicalAI-AV access terms accepted on the Hub.
"""
from __future__ import annotations

import statistics as st
import time

import torch

import alpamini

CLIP = ("ea7bbd31-b7a5-4972-8dbd-7089e6b53de4", 4_000_000, "Turn right in 30m")   # upstream README's example clip
WARMUP = 3
RUNS = 10
SEED = 43
STAGES = ("pre", "vision", "prefill", "decode", "expert", "other")


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


class Timer:
    def __init__(self):
        self.t, self.ms = 0.0, {}

    def start(self):
        self.ms, self.t = {}, sync_time()

    def __call__(self, name):
        t = sync_time()
        self.ms[name] = self.ms.get(name, 0.0) + 1e3 * (t - self.t)
        self.t = t


def evict_t0(model, raw):
    keys = alpamini.frame_keys(raw)
    t0 = {max((k for k in keys if k[0] == c), key=lambda k: k[1]) for c in {k[0] for k in keys}}
    for cache in (model._fc_cache, model._alpamini_pre.frames):
        for k in [k for k in cache if k[:3] in t0]:
            del cache[k]


def raw_samples():
    from alpamayo2_edge.load_physical_aiavdataset import load_physical_aiavdataset

    clip, t0, nav = CLIP
    yield clip[:8], load_physical_aiavdataset(clip, t0_us=t0, nav_text=nav)


def main():
    model = alpamini.load()
    timer = Timer()
    print(f"| sample | {' | '.join(s + ' ms' for s in STAGES)} | end-to-end ms | max Hz | CoT |")
    print("|---|" + "---|" * (len(STAGES) + 3))
    for name, raw in raw_samples():
        alpamini.clear_frame_cache(model)
        for _ in range(WARMUP):
            alpamini.predict(model, raw, seed=SEED)
            evict_t0(model, raw)
        stage = {s: [] for s in STAGES}
        e2e = []
        for mode in ("timed", "plain"):
            for _ in range(RUNS):
                evict_t0(model, raw)
                t0 = sync_time()
                timer.start()
                out = alpamini.predict(model, raw, seed=SEED, timer=timer if mode == "timed" else None)
                t1 = sync_time()
                if mode == "timed":
                    for s in STAGES:
                        stage[s].append(timer.ms.get(s, 0.0))
                else:
                    e2e.append(1e3 * (t1 - t0))
        assert out["frame_cache"]["vision"] == {"new": 6, "cached": 16}, out["frame_cache"]
        m = st.median(e2e)
        print(f"| {name} | " + " | ".join(f"{st.median(stage[s]):.1f}" for s in STAGES) +
              f" | **{m:.1f}** | {1e3 / m:.1f} | {out['cot_text'][:40]!r} |", flush=True)
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, {torch.cuda.get_device_name()}")


if __name__ == "__main__":
    main()
