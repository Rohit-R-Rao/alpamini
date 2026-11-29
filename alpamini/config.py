"""alpamini settings (constants, as everywhere in alpamini)."""
from __future__ import annotations

import os

# ----------------------------------------------------------------------------- checkpoints
NATIVE_CHECKPOINT = "nvidia/Alpamayo2-Edge"     # native LM, tokenizer, config (HF id or local dir); not stored here
NATIVE_REVISION = "b92b6aa326bd3e2235db28f248ad5a30b5890e64"   # the native revision alpamini was trained / evaluated on
REPO_ID = "Rohit-R-Rao/alpamini"                  # this model on the Hugging Face Hub (weights file below)
WEIGHTS_FILE = "alpamini.safetensors"           # every tensor that differs from native (vision, projector, expert, slots)
# local weights file or directory instead of the Hub (for development / offline use); None = download REPO_ID
WEIGHTS_PATH = os.environ.get("ALPAMINI_WEIGHTS")

# ----------------------------------------------------------------------------- model
# per-camera input resolution: camera c's (min, max) pixel budget x side^2 (camera ids: 0 cross left, 1 front wide,
# 2 cross right, 3 rear left, 5 rear right, 6 front tele)
CAMERA_SIDES = {0: 0.5, 1: 0.75, 2: 0.5, 3: 0.5, 5: 0.5, 6: 1.0}
KEEP_FRAC = 0.25            # past-frame LM image tokens kept (random, original RoPE positions)
THIN_EXEMPT = (6,)          # front telephoto: never thinned
NUM_SLOTS = 40              # one-shot reasoning slots (one bidirectional pass)
LORA_ALPHA = 128.0          # slot LoRA (rank 128), active on the slots only
DIFFUSION_STEPS = 10        # Euler steps of the action expert

# ----------------------------------------------------------------------------- runtime (the 93 ms configuration)
ACCEL = True                # torch.compile + CUDA graphs: prefill, one-shot slot pass, expert loop (needs flash-attn)
FRAME_CACHE = True          # reuse per-frame preprocessing + vision-tower outputs of frames seen at earlier decisions
# frames kept per cache: at 10 Hz every input frame is an earlier decision's t0 frame up to 2 s back
# (20 decisions x 6 cameras = 120) plus the current 6
FRAME_CACHE_MAX = 160
KV_BUCKET = 256             # prefill length padded to a multiple of this (one CUDA graph per bucket)
