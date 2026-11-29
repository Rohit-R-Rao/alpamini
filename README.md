# alpamini

A compressed [NVIDIA Alpamayo 2 Edge](https://huggingface.co/nvidia/Alpamayo2-Edge). Same inputs, same outputs
(6 cameras, 22 frames, ego history and a navigation instruction in; a 6.4 s trajectory and a reasoning text out),
**~93 ms per driving decision instead of 264–305 ms**, at under a third of the FLOPs, with no loss of accuracy on
held-out data. Full bf16 PyTorch: no quantization, no TensorRT.

- Weights: [huggingface.co/Rohit-R-Rao/alpamini](https://huggingface.co/Rohit-R-Rao/alpamini) (downloaded automatically)
- Code: this repository

![Closed loop in AlpaSim, bird's-eye view: Alpamayo 2 Edge on the left, alpamini on the right](docs/closed_loop.gif)

*Closed loop in [AlpaSim](https://github.com/NVlabs/alpasim), bird's-eye view. Left: Alpamayo 2 Edge. Right: alpamini. The camera view is cropped out: AlpaSim's scenes are reconstructions of real drives from NVIDIA's dataset, and its license doesn't allow redistributing that footage. All 10 side-by-side videos are on the [model page](https://huggingface.co/Rohit-R-Rao/alpamini).*

| per decision, RTX 5090, bf16 | native Alpamayo 2 Edge | alpamini |
|---|---|---|
| end-to-end latency (CUDA graphs on both) | 264–305 ms | **92–94 ms** |
| speedup | 1.0× | **2.8–3.3×** |
| native with frame caching too | 159–207 ms | **1.7–2.3× faster than that** |
| decision rate | 3.3–3.8 Hz | **10.6–10.9 Hz** |
| compute per decision | 23.3 TFLOP | **6.6 TFLOP (3.6× fewer)** |
| LM prompt tokens | 3,256 | 1,548 |
| peak GPU memory | 5.9 GiB | 5.6 GiB |

## Setup

Tested on Linux with an RTX 5090: Python 3.12, CUDA 12.8, torch 2.8.0, transformers 5.17.0, flash-attn 2.8.3.
Any recent NVIDIA GPU with ~6 GB free should run it; the latency numbers above are for an RTX 5090.

**1. Create an environment** (conda shown; any Python ≥ 3.10 environment works)

```bash
conda create -n alpamini python=3.12 -y
conda activate alpamini
```

**2. Install PyTorch** for your CUDA version (CUDA 12.8 shown)

```bash
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

**3. Install alpamini.** This also installs NVIDIA's `alpamayo2-edge` package at the pinned commit alpamini was
built against.

```bash
git clone https://github.com/Rohit-R-Rao/alpamini
cd alpamini
pip install -e ".[dataset]"
```

**4. Install flash-attn** (needed for the fast, CUDA-graph path; skip it and use `alpamini.load(accel=False)` to run
the slower eager path)

```bash
pip install flash-attn==2.8.3 --no-build-isolation
```

**5. Hugging Face access.** The weights download on first use: `nvidia/Alpamayo2-Edge` (the unchanged language
model, ~5 GB) and `Rohit-R-Rao/alpamini` (everything alpamini changed, 1.7 GB). Neither needs a token. The example
and benchmark stream a clip from [PhysicalAI-Autonomous-Vehicles](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles),
which does: accept the dataset's terms on its Hub page, then log in.

```bash
hf auth login
```

**6. Run it**

```bash
python -m alpamini.example    # drives a PhysicalAI-AV clip at 10 Hz and prints per-decision latency
python -m alpamini.bench      # per-stage latency breakdown
```

The first few decisions compile and capture CUDA graphs (about a minute). After that, `example` prints one line per
decision and a steady-state median at the end.

## Use it in your own code

```python
import alpamini

model = alpamini.load()                       # nvidia/Alpamayo2-Edge (pinned revision) + alpamini weights
out = alpamini.predict(model, raw_sample)     # raw_sample = alpamayo2_edge's input dict, see alpamini/preprocess.py
out["xyz"]        # (1, 64, 3) trajectory, 10 Hz for 6.4 s, ego frame at t0
out["cot_text"]   # reasoning text
```

- Call `predict` once per decision, in time order, at 10 Hz. Frames seen at earlier decisions come from a cache, so
  only the 6 newest frames go through the vision tower.
- Inputs are those of Alpamayo 2 Edge: cameras 1 (front wide) and 6 (front tele) at t0 − 2 / 1 / 0.5 / 0.1 / 0 s,
  cameras 0, 2, 3 and 5 at t0 − 1 / 0.1 / 0 s.
- All settings are constants in `alpamini/config.py`.
- Offline or with a local weights file: set `ALPAMINI_WEIGHTS=/path/to/alpamini.safetensors` (or its folder), and
  pass `native_checkpoint=` a local copy of `nvidia/Alpamayo2-Edge`.

## What changed vs native

| part | native | alpamini |
|---|---|---|
| per-camera resolution | full for all 6 cameras | front tele full, front wide 75 %, the other 4 cameras 50 % |
| vision tower (27 blocks) | 16 heads, MLP 4,304 | width-pruned to 12 heads, MLP 3,200, + a rank-64 adapter per block, retrained |
| past-frame image tokens | all | 25 % kept at random (original positions); front tele and newest frames all kept |
| reasoning decode | autoregressive, one token per step | **one-shot**: 40 learned slots, one bidirectional pass (slot-only LoRA, rank 128) |
| language model | | unchanged (loaded from `nvidia/Alpamayo2-Edge`, not redistributed) |
| action expert | | retrained (10 Euler steps, as native) |
| frame caching | | vision features of frames seen at earlier decisions are reused |

Per stage (ms, RTX 5090):

| stage | native | alpamini |
|---|---|---|
| preprocessing | 40–42 | 10–13 |
| vision | 95 | 24–25 |
| LM prefill | 67 | 29–30 |
| reasoning decode | 25–76 (grows with length) | 5.5 (any length) |
| action expert | 20–22 | 17 |

## Quality

Open loop: 132 held-out PhysicalAI-AV samples, 12 for each of 11 driving situations, 4 flow seeds each. Errors vs
the recorded future, in metres:

| | native | alpamini |
|---|---|---|
| GT FDE (6.4 s) | 4.60 | 4.28 |
| lateral, 1 / 2 / 3 s | 0.019 / 0.073 / 0.150 | 0.019 / 0.069 / 0.142 |
| lateral, 6.4 s | 0.764 | 0.643 |
| lateral, mean over the horizon | 0.241 | 0.208 |

Native is teacher-forced on its own reasoning; alpamini runs its one-shot decode. At 1–3 s the differences are
within noise.

Closed loop: 10 [AlpaSim](https://github.com/NVlabs/alpasim) scenes, one rollout each. On 9 of them alpamini scores
1.00 everywhere (native 0.97 on average), with no collisions or offroad frames. The tenth (f41175b5) has a navigation
command of "continue straight" while the recorded driver turns left; alpamini follows the command and is scored 0 for
leaving the recorded corridor.

## Limitations

- Closed-loop evaluation covers 10 scenes with one seed each. That is evidence it works, not a safety validation.
- Not bit-identical to the eager path: frame caching and CUDA graphs change bf16 rounding. Trajectories move by at
  most 0.03 m, and the reasoning text can change.
- The one-shot reasoning text can come out garbled; the trajectory doesn't depend on its exact wording.
- About 2.68 B parameters vs 2.65 B for native. The speedup comes from fewer tokens, a narrower vision tower and
  one-shot decoding, not from a smaller model.
- Tuned on PhysicalAI-AV camera rigs; other rigs and resolutions are untested.
- Evaluated offline and in simulation only. Not for use in a vehicle on public roads.

## License

The code in this repository is Apache-2.0 (`LICENSE`). The weights on the Hugging Face Hub are a modification of
Alpamayo 2 Edge and are distributed there under NVIDIA's OpenMDW-1.1. See `NOTICE`. This is independent work, not
affiliated with or endorsed by NVIDIA.
