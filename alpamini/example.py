#!/usr/bin/env python
"""Out-of-box test: drive alpamini through a real PhysicalAI-AV clip at 10 Hz, as a car would call it.

  python -m alpamini.example

Needs the dataset extra (`pip install "alpamayo2-edge[dataset]"`) and the PhysicalAI-Autonomous-Vehicles access
terms accepted on the Hugging Face Hub (frames are streamed from the Hub; nothing of the dataset ships with alpamini).
Every 100 ms of clip time: load the 22 camera frames + ego history at t0, predict, print the decision's latency
(dataset loading excluded), frame-cache hits and reasoning. The first decisions compile + capture CUDA graphs and
fill the caches; the summary is over the steady state (every input frame already seen, 6 new per decision).
"""
from __future__ import annotations

import statistics as st
import time

import torch

import alpamini

CLIP = "ea7bbd31-b7a5-4972-8dbd-7089e6b53de4"   # the upstream Alpamayo 2 Edge README's example clip
NAV_TEXT = "Turn right in 30m"
T0_START_US = 4_000_000
DECISIONS = 40                                  # 4 s of driving at 10 Hz
STEADY_AFTER = 21                               # by then every input frame (up to 2 s back) was a t0 frame before
SEED = 43


def main():
    import physical_ai_av
    from alpamayo2_edge.load_physical_aiavdataset import load_physical_aiavdataset

    avdi = physical_ai_av.PhysicalAIAVDatasetInterface()
    model = alpamini.load()
    steady = []
    for i in range(DECISIONS):
        t0 = T0_START_US + 100_000 * i
        raw = load_physical_aiavdataset(CLIP, t0_us=t0, nav_text=NAV_TEXT, avdi=avdi)
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = alpamini.predict(model, raw, seed=SEED)
        torch.cuda.synchronize()
        ms = 1e3 * (time.perf_counter() - start)
        if i >= STEADY_AFTER:
            steady.append(ms)
        end = out["xyz"][0, -1]
        print(f"t0 {t0 / 1e6:5.1f} s  {ms:7.1f} ms  vision frames new/cached "
              f"{out['frame_cache']['vision']['new']:2d}/{out['frame_cache']['vision']['cached']:2d}  "
              f"6.4 s endpoint ({end[0]:6.1f}, {end[1]:5.1f}) m  {out['cot_text'].strip()[:60]!r}", flush=True)
    m = st.median(steady)
    print(f"\nsteady state ({len(steady)} decisions): median {m:.1f} ms = {1e3 / m:.1f} Hz on {torch.cuda.get_device_name()}")


if __name__ == "__main__":
    main()
