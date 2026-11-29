"""Past-frame token thinning at inference.

Each past-frame (non-t0) LM image token is kept with probability `keep_frac`; t0 frames stay full. Removed
tokens are deleted from the prompt; kept tokens keep their ORIGINAL 3D RoPE positions and rope_deltas is
shifted by the number removed, so CoT decode and expert positions equal those of the full prompt. The vision
tower still encodes every frame (thinning happens after it).

Usage: `with thinned(model, tokenized_data, keep_frac) as td: model.sample_trajectories_from_data({..., "tokenized_data": td})`.
The upstream generation code is untouched; inside the context the VLM's get_image_features / get_rope_index
are wrapped so the thinned prompt is consistent. keep_frac >= 1 is a no-op (identical to the full path).
"""
from __future__ import annotations

import contextlib

import torch

# frames per camera in prompt order (alpamayo2_edge CAMERA_FRAME_COUNTS order: 0, 1, 2, 3, 5, 6); last = t0
FRAME_COUNTS = (3, 5, 3, 3, 3, 5)
CAMERA_IDS = (0, 1, 2, 3, 5, 6)   # 6 = front telephoto


def past_token_mask(image_grid_thw: torch.Tensor, merge: int, exempt: tuple = ()) -> torch.Tensor:
    """Bool over the LM image tokens (prompt order): True = a past-frame (non-t0) token of a camera not in
    `exempt` (exempt cameras keep every frame)."""
    out, i = [], 0
    for cam, n in zip(CAMERA_IDS, FRAME_COUNTS):
        for k in range(n):
            t, h, w = image_grid_thw[i].tolist()
            out.append(torch.full((t * (h // merge) * (w // merge),), k < n - 1 and cam not in exempt,
                                  dtype=torch.bool))
            i += 1
    assert i == image_grid_thw.shape[0], f"expected {i} images, got {image_grid_thw.shape[0]}"
    return torch.cat(out)


_LAYOUTS: dict = {}   # prompt layout -> full-prompt 3D RoPE positions, image-token positions, past mask


def _layout(vm, ids, mm, grid, exempt=()):
    """Everything that depends only on the prompt layout (token types, image grids, length), computed once.
    Text token VALUES (nav text, history placeholders) do not enter the positions, only the types."""
    mm_cpu, grid_cpu = mm.cpu(), grid.cpu()
    key = (mm_cpu.numpy().tobytes(), grid_cpu.numpy().tobytes(), tuple(exempt))
    lay = _LAYOUTS.get(key)
    if lay is None:
        with torch.no_grad():
            pos, rd = vm.get_rope_index(ids.cpu(), mm_token_type_ids=mm_cpu, image_grid_thw=grid_cpu,
                                        attention_mask=torch.ones_like(mm_cpu))
        img_pos = (ids[0].cpu() == vm.config.image_token_id).nonzero().squeeze(1)
        past = past_token_mask(grid_cpu, vm.visual.config.spatial_merge_size, tuple(exempt))
        assert past.shape[0] == img_pos.shape[0], (past.shape, img_pos.shape)
        lay = {"pos": pos.to(ids.device), "rd": rd.to(ids.device), "img_pos": img_pos, "past": past}
        if len(_LAYOUTS) > 64:
            _LAYOUTS.clear()
        _LAYOUTS[key] = lay
    return lay


@contextlib.contextmanager
def thinned(model, tokenized_data: dict, keep_frac: float, generator: torch.Generator | None = None,
            exempt: tuple | None = None):
    """exempt: camera ids never thinned (default: model._thin_exempt, else none)."""
    exempt = tuple(getattr(model, "_thin_exempt", ()) if exempt is None else exempt)
    if keep_frac >= 1:
        yield tokenized_data, 0
        return
    vm = model.vlm.model
    ids, mm, grid = tokenized_data["input_ids"], tokenized_data["mm_token_type_ids"], tokenized_data["image_grid_thw"]
    assert ids.shape[0] == 1, "thinning supports batch 1"
    lay = _layout(vm, ids, mm, grid, exempt)
    u = torch.rand(lay["past"].shape[0], generator=generator)    # CPU: the only per-call work, no GPU sync
    drop_img = lay["past"] & (u >= keep_frac)                     # over image tokens
    keep_cpu = torch.ones(ids.shape[1], dtype=torch.bool)
    keep_cpu[lay["img_pos"][drop_img]] = False
    n_rm = int(drop_img.sum())
    keep_img = (~drop_img).to(ids.device, non_blocking=True)
    keep = keep_cpu.to(ids.device, non_blocking=True)
    pos_kept, rd_kept = lay["pos"][:, :, keep], lay["rd"] + n_rm

    td = dict(tokenized_data)
    td["input_ids"] = ids[:, keep]
    td["mm_token_type_ids"] = mm[:, keep]
    td["attention_mask"] = torch.ones_like(td["input_ids"])

    orig_feat, orig_rope = vm.get_image_features, vm.get_rope_index
    saved = {k: vars(vm)[k] for k in ("get_image_features", "get_rope_index") if k in vars(vm)}  # caller's wrappers

    def get_image_features(*a, **k):
        out = orig_feat(*a, **k)
        out.pooler_output = (torch.cat(out.pooler_output, 0)[keep_img],)
        return out

    def get_rope_index(input_ids, *a, **k):  # called on prefixes of the thinned prompt only
        n = input_ids.shape[1]
        return pos_kept[:, :, :n].expand(-1, input_ids.shape[0], -1), rd_kept.expand(input_ids.shape[0], -1)

    vm.get_image_features, vm.get_rope_index = get_image_features, get_rope_index
    try:
        yield td, n_rm
    finally:
        del vm.get_image_features, vm.get_rope_index  # restore the class methods / the caller's wrappers
        vars(vm).update(saved)
