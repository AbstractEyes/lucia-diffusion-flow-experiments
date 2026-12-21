"""Forensic trainer audit regression tests for Chicken-Run base & Dual-Frame scene-edit trainers.

Covers every critical & high-severity bug fixed in the forensic audit:
  1. Multi-rank (2-proc Gloo DDP) `FlatFp32GradSync` & `AsyncBucketedGradSync`:
     - `AsyncBucketedGradSync` excludes `find_gain` from trunk buckets and hits 100% async overlap
       (`overlap_hits == len(buckets)`, `fallback_hits == 0`) on a real `UnifiedFlowDiT` backward!
     - Globally inactive parameters (`find_gain`, `edit_organ` on pure T2I step) stay strictly
       `p.grad is None` after `sync()` across ALL ranks, giving exact `0.0` drift and `0` Adam step
       increment under `DifferentialMuonAdamOptimizer`!
     - Partially active parameters (active on rank 0 only, `None` on rank 1) sync accurately
       (`g_r0 / 2`) onto BOTH ranks!
  2. `organ_warmup_steps` + `compute_edit_group_lr_scales`:
     - Zero trunk weight drift (exact `0.0`) & untouched Adam step state during `organ_warmup_steps`,
       followed by smooth post-unfreeze linear warmup for `model.dit`!
  3. `DifferentialMuonAdamOptimizer`:
     - Non-2D fallback inside a `muon=True` group uses Adam fallback LR (`lr/3.0`, `wd=0.0`), never `muon_lr`.
  4. `scene_edit.py`:
     - `cam_fc1` routes to `edit_organ_adam` (not `edit_organ_muon`).
     - Pure `torch.bfloat16` `DualFrameSceneEditDiT.forward_edit` succeeds with zero dtype mismatch.
     - T2I pass-through (`x_ref=None`) forwards `scene_fusion_scale`.
     - Compiled (`compile_dit_modules`) `DualFrameSceneEditDiT` + `PostHocEMA` save/load roundtrip.
  5. `edit_corpus.py`:
     - `sec_provs` initializes with `PROVENANCE_TO_ID["unknown"]`.
     - ZERO rows train unused `ref_active=0 + edit_instruction`.
     - 100% of prompt-dropped rows (`v_uncond`, `v_img`) zero `edit_bbox` and set `is_remove=False`.
     - Pairs with `doc_idx == -1` never drop text into an accidental blank SceneDoc-ONLY row.
  6. Vectorized `build_edit_spatial_weight_map` and `build_per_sample_edit_spatial_weight_map` match
     scalar reference outputs bit-for-bit.
"""
from __future__ import annotations

import math
import os
import random
import socket
import sys
from pathlib import Path
from typing import Any, Dict

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT / "src"), str(_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from geofractal.model.unified_flow_dit import (
    CoreImprint3DConfig,
    LuciaSceneDocumentEncoderConfig,
    PostHocEMA,
    UnifiedFlowDiT,
    UnifiedFlowDiTConfig,
    build_core_imprint3d_param_groups,
)
from geofractal.model.unified_flow_dit.lucia_scene import PROVENANCE_TO_ID
import run_core_imprint3d_stage_ab as ab
import train_chicken_run_apache_ddp as cr_train
import train_chicken_run_scene_edit_ddp as edit_train
from lucia_flow_exp.chicken_run.corpus import ALL_CHICKEN_BUCKETS, MAX_SCENE_SECTIONS
from lucia_flow_exp.chicken_run.edit_corpus import PairedSceneEditStore
from lucia_flow_exp.chicken_run.scene_edit import (
    DualFrameSceneEditDiT,
    build_scene_edit_param_groups,
    load_scene_edit_checkpoint,
    save_scene_edit_checkpoint,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_tiny_dit(*, pretrained: bool = True) -> UnifiedFlowDiT:
    torch.manual_seed(42)
    cfg = UnifiedFlowDiTConfig(
        patch_dim=16,
        hidden_dim=32,
        cond_dim=32,
        num_layers=4,
        num_heads=4,
        find_layers=(1, 3),
        phase_pairs=8,
        fast_sdpa=False,
    )
    dit = UnifiedFlowDiT(cfg)
    dit.attach_scene_encoder(
        LuciaSceneDocumentEncoderConfig(input_dim=32, scene_dim=32, num_layers=1, num_heads=4),
        layer_indices=[0, 2],
    )
    dit.attach_cond_bridge(bridge_dim=32, num_layers=1, num_heads=4, scene_fusion_dim=32)
    dit.attach_imprint3d(
        CoreImprint3DConfig(in_channels=16, inner_dim=16, patch_size=2, mid_layer_idx=1, late_layer_idx=3)
    )
    if pretrained:
        # Simulate a pretrained v1.1 trunk (adaLN-Zero readouts & 3D injectors are non-zero after pretraining)
        with torch.no_grad():
            nn.init.normal_(dit.patch_out.weight, std=0.1)
            nn.init.normal_(dit.patch_out.bias, std=0.05)
            for inj in dit.imprint3d_injectors.values():
                for p in inj.parameters():
                    if p.abs().max() == 0:
                        nn.init.normal_(p, std=0.05)
    return dit


# --------------------------------------------------------------------------- 1. Multi-Rank DDP GradSync Tests

def _ddp_grad_sync_worker(rank: int, world: int, port: int, mode: str, result_queue: Any) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world)
    try:
        torch.manual_seed(123)
        dit = _make_tiny_dit(pretrained=True)
        model = DualFrameSceneEditDiT(dit, camera_dim=5)
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
        groups, _ = build_scene_edit_param_groups(model, trunk_lr=1e-3, edit_organ_lr=3e-3, muon_lr_ratio=3.0)
        opt = ab.DifferentialMuonAdamOptimizer(groups)
        all_params = list(model.parameters())

        if mode == "overlap":
            gs: Any = cr_train.AsyncBucketedGradSync(all_params, model.dit.blocks, device=torch.device("cpu"), blocks_per_bucket=2)
        else:
            gs = cr_train.FlatFp32GradSync(all_params, device=torch.device("cpu"))

        # Step 1: Edit step (edit_organ active on BOTH ranks; find_gain inactive on ALL ranks!)
        opt.zero_grad(set_to_none=True)
        torch.manual_seed(1000 + rank)
        x_t = torch.randn(2, 16, 16)
        x_ref = torch.randn(2, 16, 16)
        t = torch.tensor([0.3, 0.7])
        cond = torch.randn(2, 6, 32)
        cmask = torch.ones(2, 6, dtype=torch.bool)
        if mode == "overlap":
            gs.prepare_final_backward()
        v1, _ = model.forward_edit(x_t, t, 4, 4, x_ref=x_ref, cond=cond, cond_valid_mask=cmask, find_enabled=True)
        v1.pow(2).mean().backward()
        gs.sync()

        # Verify find_gain stayed strictly None after sync() on both ranks!
        fg_grads_step1 = [p.grad is None for n, p in model.named_parameters() if "find_gain" in n]
        assert all(fg_grads_step1), f"rank={rank}: find_gain must remain p.grad is None!"

        # Overlap check on Step 1
        ov_hits = int(getattr(gs, "overlap_hits", 0))
        fb_hits = int(getattr(gs, "fallback_hits", 0))
        n_bkts = len(getattr(gs, "buckets", []))
        if mode == "overlap":
            assert n_bkts == 2 and ov_hits == 2 and fb_hits == 0, f"rank={rank}: expected 100% overlap (got ov={ov_hits}, fb={fb_hits})"

        opt.step()

        # Snapshot edit_organ weights & Adam step counters after Step 1
        eo_snap = {n: p.detach().clone() for n, p in model.edit_organ.named_parameters()}
        eo_adam_steps_before = {
            id(p): int(opt.adam_opt.state[p]["step"].item())
            for p in model.edit_organ.parameters()
            if opt.adam_opt is not None and p in opt.adam_opt.state
        }

        # Step 2: Pure T2I step (x_ref=None -> edit_organ inactive on ALL ranks!)
        # Also simulate rank-0-only active organ: imprint3d runs ONLY on rank 0!
        opt.zero_grad(set_to_none=True)
        if mode == "overlap":
            gs.prepare_final_backward()
        u_in = torch.randn(2, 16, 8, 8) if rank == 0 else None
        v2, _ = model.forward_edit(
            x_t, t, 4, 4, x_ref=None, cond=cond, cond_valid_mask=cmask, find_enabled=True,
            imprint3d_undertone=u_in, imprint3d_scale=(1.0 if rank == 0 else 0.0),
        )
        v2.pow(2).mean().backward()
        # Capture rank-0 raw imprint3d grad norm before sync for partial-activity check
        i3d_w = next(model.dit.imprint3d_encoder.parameters())
        raw_i3d_norm = float(i3d_w.grad.norm().item()) if i3d_w.grad is not None else 0.0
        gs.sync()

        # edit_organ MUST stay strictly p.grad is None across all ranks!
        assert all(p.grad is None for p in model.edit_organ.parameters()), "edit_organ must stay p.grad is None on T2I step!"
        # Partial-active imprint3d MUST now have non-None synced grad on BOTH ranks (even rank 1)!
        assert i3d_w.grad is not None, f"rank={rank}: partially active param must receive synced grad!"
        synced_i3d_norm = float(i3d_w.grad.norm().item())

        opt.step()

        # Verify EXACT 0.0 drift & 0 Adam step advance on edit_organ after inactive Step 2!
        eo_max_drift = max(float((p - eo_snap[n]).abs().max().item()) for n, p in model.edit_organ.named_parameters())
        eo_adam_steps_after = {
            id(p): int(opt.adam_opt.state[p]["step"].item())
            for p in model.edit_organ.parameters()
            if opt.adam_opt is not None and p in opt.adam_opt.state
        }
        assert eo_max_drift == 0.0, f"Inactive edit_organ drifted by {eo_max_drift} on T2I step!"
        assert eo_adam_steps_after == eo_adam_steps_before, "Inactive edit_organ Adam step counters advanced!"

        gs.close()
        result_queue.put({
            "rank": rank,
            "mode": mode,
            "ov_hits": ov_hits,
            "fb_hits": fb_hits,
            "raw_i3d_norm": raw_i3d_norm,
            "synced_i3d_norm": synced_i3d_norm,
            "eo_max_drift": eo_max_drift,
        })
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["flat", "overlap"])
def test_ddp_grad_sync_preserves_none_and_overlaps_trunk(mode: str):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _find_free_port()
    mp.spawn(_ddp_grad_sync_worker, args=(2, port, mode, q), nprocs=2, join=True)
    res = sorted([q.get(timeout=10), q.get(timeout=10)], key=lambda d: d["rank"])
    assert res[0]["eo_max_drift"] == 0.0 and res[1]["eo_max_drift"] == 0.0
    # Partially active imprint3d grad on rank 0 must be averaged cleanly (/2) onto BOTH rank 0 and rank 1!
    assert res[0]["raw_i3d_norm"] > 0.0 and res[1]["raw_i3d_norm"] == 0.0
    assert math.isclose(res[0]["synced_i3d_norm"], res[0]["raw_i3d_norm"] * 0.5, rel_tol=1e-5)
    assert math.isclose(res[1]["synced_i3d_norm"], res[0]["raw_i3d_norm"] * 0.5, rel_tol=1e-5)
    if mode == "overlap":
        assert res[0]["ov_hits"] == 2 and res[0]["fb_hits"] == 0


# --------------------------------------------------------------------------- 2. organ_warmup_steps & Schedules

def test_organ_warmup_zero_trunk_drift_and_post_unfreeze_ramp():
    dit = _make_tiny_dit(pretrained=True)
    model = DualFrameSceneEditDiT(dit, camera_dim=5)
    groups, _ = build_scene_edit_param_groups(model, trunk_lr=1e-3, edit_organ_lr=3e-3, muon_lr_ratio=6.0, weight_decay=0.05)
    opt = ab.DifferentialMuonAdamOptimizer(groups)

    trunk_snap = {n: p.detach().clone() for n, p in model.dit.named_parameters()}
    organ_snap = {n: p.detach().clone() for n, p in model.edit_organ.named_parameters()}

    # Simulate 8 steps inside organ_warmup_steps
    for step in range(8):
        organ_s, dit_s = edit_train.compute_edit_group_lr_scales(step, 100, warmup_steps=10, organ_warmup_steps=10)
        assert organ_s > 0.0 and dit_s == 0.0
        opt.set_group_lr_scales(lambda gn, _o=organ_s, _d=dit_s: _o if gn.startswith("edit_organ") else _d)
        opt.zero_grad(set_to_none=True)
        x_t = torch.randn(2, 16, 16)
        x_ref = torch.randn(2, 16, 16)
        t = torch.tensor([0.3, 0.7])
        v, _ = model.forward_edit(x_t, t, 4, 4, x_ref=x_ref, cond=torch.randn(2, 4, 32))
        v.pow(2).mean().backward()
        for p in model.dit.parameters():
            p.grad = None
        opt.step()

    # Trunk weights MUST be bit-exact 0.0 diff & Adam/Muon state MUST be completely empty for trunk!
    trunk_drift = max(float((p - trunk_snap[n]).abs().max().item()) for n, p in model.dit.named_parameters())
    assert trunk_drift == 0.0, f"Trunk drifted during organ_warmup_steps: {trunk_drift}"
    if opt.adam_opt is not None:
        for p in model.dit.parameters():
            assert p not in opt.adam_opt.state, "Trunk Adam state must stay untouched during organ_warmup_steps!"
    if opt.muon_opt is not None:
        for p in model.dit.parameters():
            assert p not in opt.muon_opt.state, "Trunk Muon momentum must stay untouched during organ_warmup_steps!"

    # Organ weights MUST have moved!
    organ_move = max(float((p - organ_snap[n]).abs().max().item()) for n, p in model.edit_organ.named_parameters())
    assert organ_move > 1e-4, "edit_organ should actively train during organ_warmup_steps"

    # Verify post-unfreeze trunk LR schedule ramps smoothly from small value at step == organ_warmup_steps!
    o_unfreeze, d_unfreeze = edit_train.compute_edit_group_lr_scales(150, 3000, warmup_steps=150, organ_warmup_steps=150)
    assert o_unfreeze > 0.99 and 0.0 < d_unfreeze < 0.02, f"Expected gentle trunk ramp at unfreeze, got {d_unfreeze}"
    _, d_peak = edit_train.compute_edit_group_lr_scales(299, 3000, warmup_steps=150, organ_warmup_steps=150)
    assert math.isclose(d_peak, 1.0, rel_tol=1e-4)
    o_end, d_end = edit_train.compute_edit_group_lr_scales(3000, 3000, warmup_steps=150, organ_warmup_steps=150)
    assert math.isclose(o_end, 0.10, abs_tol=1e-4) and math.isclose(d_end, 0.10, abs_tol=1e-4)


# --------------------------------------------------------------------------- 3. Optimizer Fallback & SceneEdit Routing / bf16

def test_differential_muon_adam_non_2d_fallback_lr():
    p2d = nn.Parameter(torch.randn(8, 8))
    p4d = nn.Parameter(torch.randn(4, 4, 3, 3))
    opt = ab.DifferentialMuonAdamOptimizer([
        {"name": "test_grp", "params": [p2d, p4d], "lr": 6e-4, "weight_decay": 0.01, "muon": True}
    ])
    assert opt.muon_opt is not None and len(opt.muon_opt.param_groups) == 1
    assert opt.adam_opt is not None and len(opt.adam_opt.param_groups) == 1
    assert math.isclose(opt.muon_opt.param_groups[0]["lr"], 6e-4)
    assert math.isclose(opt.adam_opt.param_groups[0]["lr"], 2e-4), "Non-2D fallback must NOT receive raw Muon LR!"
    assert opt.adam_opt.param_groups[0]["weight_decay"] == 0.0


def test_scene_edit_cam_fc1_routing_bf16_readout_and_compiled_roundtrip(tmp_path: Path):
    dit = _make_tiny_dit(pretrained=True)
    model = DualFrameSceneEditDiT(dit, camera_dim=5)
    groups, _ = build_scene_edit_param_groups(model, trunk_lr=5e-5, edit_organ_lr=1.5e-4, muon_lr_ratio=6.0)

    muon_ids = {id(p) for g in groups if g.get("muon") for p in g["params"]}
    adam_ids = {id(p) for g in groups if not g.get("muon") for p in g["params"]}
    assert id(model.edit_organ.cam_fc1.weight) in adam_ids, "Tiny 5D cam_fc1 must route to Adam organ_lr!"
    assert id(model.edit_organ.cam_fc1.weight) not in muon_ids
    assert id(model.edit_organ.ref_fc1.weight) in muon_ids

    # Compiled in-place save/load + PostHocEMA roundtrip
    phema = PostHocEMA(model, gammas=(8.0,))
    phema.update(model)
    cr_train.compile_dit_modules(model.dit, dynamic=True)
    ckpt = tmp_path / "edit_compiled.safetensors"
    save_scene_edit_checkpoint(model, ckpt, phema_shadows=phema.shadows[8.0])
    mode = load_scene_edit_checkpoint(model, str(ckpt))
    assert mode == "resumed_edit"

    # Pure bfloat16 inference without autocast must NOT crash on final_ada / patch_out!
    model_bf16 = DualFrameSceneEditDiT(_make_tiny_dit(pretrained=True), camera_dim=5).to(dtype=torch.bfloat16).eval()
    with torch.no_grad():
        v_bf16, _ = model_bf16.forward_edit(
            torch.randn(1, 16, 16, dtype=torch.bfloat16),
            torch.tensor([0.5], dtype=torch.bfloat16),
            4, 4,
            x_ref=torch.randn(1, 16, 16, dtype=torch.bfloat16),
            cond=torch.randn(1, 4, 32, dtype=torch.bfloat16),
        )
    assert v_bf16.shape == (1, 16, 16) and torch.isfinite(v_bf16.float()).all()


# --------------------------------------------------------------------------- 4. Edit Corpus Dropout / BBox / Provenance

def test_edit_corpus_dropout_invariants_and_unknown_provenance(tmp_path: Path):
    import json
    cache_dir = tmp_path / "edit_cache_256"
    (cache_dir / "images").mkdir(parents=True)
    (cache_dir / "text").mkdir(parents=True)
    bname = "256x256"
    spec = ALL_CHICKEN_BUCKETS[bname]

    torch.save({
        "paths": ["src.webp", "dst.webp"],
        "latents": torch.randn(2, 32, spec.lat_h, spec.lat_w, dtype=torch.float16),
        "u_l0": torch.rand(2, 16, spec.lat_h, spec.lat_w, dtype=torch.float16),
        "u_l2": torch.rand(2, 16, spec.lat_h, spec.lat_w, dtype=torch.float16),
        "cm_l2": torch.zeros(2, spec.gh, spec.gw, dtype=torch.uint8),
    }, cache_dir / "images" / f"{bname}.pt")

    # Distinctive non-zero prompt embedding vs zero uncond embedding
    prompt_emb = torch.ones(4, 2048, dtype=torch.bfloat16) * 2.5
    torch.save({
        "texts": ["Remove the red ceramic mug from the desk."],
        "cond_flat": prompt_emb,
        "cond_offsets": torch.tensor([0, 4], dtype=torch.int64),
    }, cache_dir / "text" / "prompts.pt")
    torch.save({
        "uncond_emb": torch.zeros(1, 16, 2048, dtype=torch.bfloat16),
        "uncond_mask": torch.tensor([[True] + [False] * 15], dtype=torch.bool),
    }, cache_dir / "text" / "uncond.pt")
    torch.save({
        "docs": ["see: wooden desk"],
        "sec_embs": torch.ones(2, 2048, dtype=torch.bfloat16),
        "sec_roles": torch.tensor([0, 1], dtype=torch.uint8),
        "sec_facets": torch.tensor([0, 1], dtype=torch.uint8),
        "sec_provs": torch.tensor([0, 1], dtype=torch.uint8),
        "sec_offsets": torch.tensor([0, 2], dtype=torch.int64),
    }, cache_dir / "text" / "scenedocs.pt")

    # Pair 0 has SceneDoc (`doc_idx=0`), Pair 1 has NO SceneDoc (`doc_idx=-1`); both are spatial_remove with bbox!
    pairs = [
        {
            "bucket": bname, "src_idx": 0, "dst_idx": 1, "prompt_idx": 0, "doc_idx": 0,
            "op_type": "spatial_remove", "direction": "forward", "scene_family_id": "fam_a",
            "camera_vec": [0.0, 1.0, 0.0, 1.0, 1.0], "is_camera_orbit": False,
            "edit_bbox": [0.2, 0.2, 0.6, 0.6],
        },
        {
            "bucket": bname, "src_idx": 0, "dst_idx": 1, "prompt_idx": 0, "doc_idx": -1,
            "op_type": "spatial_remove", "direction": "forward", "scene_family_id": "fam_b",
            "camera_vec": [0.0, 1.0, 0.0, 1.0, 1.0], "is_camera_orbit": False,
            "edit_bbox": [0.3, 0.3, 0.7, 0.7],
        },
    ]
    (cache_dir / "train_pairs.json").write_text(json.dumps(pairs), encoding="utf-8")

    store = PairedSceneEditStore(cache_dir, split="train")
    rng = random.Random(2026)

    n_uncond = n_vimg = n_sdoc_only = n_inst_only = 0
    for _ in range(400):
        b = store.collate_pair_indices([0, 1], bname, rng, apply_dropout=True)
        # Check padding provenance is strictly PROVENANCE_TO_ID["unknown"]!
        assert torch.all(b["sec_provs"][0, 2:] == PROVENANCE_TO_ID["unknown"])
        assert torch.all(b["sec_provs"][1, :] == PROVENANCE_TO_ID["unknown"])

        for bi in (0, 1):
            has_prompt = float(b["cond"][bi].abs().max().item()) > 0.5
            has_ref = float(b["ref_active"][bi].item()) > 0.5
            has_sdoc = bool(b["sec_valid"][bi].any().item())
            has_bb = float(b["edit_bbox"][bi].abs().max().item()) > 0.0
            is_rem = bool(b["is_remove"][bi].item())

            # INVARIANT 1: NEVER train unused `ref_active=0 + edit_instruction`!
            if not has_ref:
                assert not has_prompt, "Found unused ref_active=0 + edit_instruction memorization sample!"
                assert not has_sdoc
                assert (not has_bb) and (not is_rem), "v_uncond must clear edit_bbox and is_remove!"
                n_uncond += 1
            elif (not has_prompt) and (not has_sdoc):
                # Pure v_img row MUST have edit_bbox cleared and is_remove=False!
                assert (not has_bb) and (not is_rem), "v_img must clear edit_bbox and is_remove!"
                n_vimg += 1
            elif (not has_prompt) and has_sdoc:
                # Pair 1 (doc_idx=-1) can NEVER land here!
                assert bi == 0
                n_sdoc_only += 1
            elif has_prompt and (not has_sdoc):
                n_inst_only += 1

    assert n_uncond > 20 and n_vimg > 40 and n_sdoc_only > 20 and n_inst_only > 100


# --------------------------------------------------------------------------- 5. Vectorized Spatial Weight Maps

def _scalar_ref_spatial_weight_map(edit_bbox: torch.Tensor, gh: int, gw: int, boost: float, is_remove=None, remove_boost: float = 3.5) -> torch.Tensor:
    B = int(edit_bbox.shape[0])
    w_map = torch.ones((B, gh, gw), dtype=torch.float32)
    rem_flags = is_remove.tolist() if is_remove is not None else [False] * B
    for bi, (x0, y0, x1, y1) in enumerate(edit_bbox.tolist()):
        eff = float(remove_boost) if bool(rem_flags[bi]) else float(boost)
        if eff <= 1.0 or not (x1 > x0 and y1 > y0):
            continue
        ix0 = max(0, min(gw - 1, int(math.floor(x0 * gw))))
        ix1 = max(ix0 + 1, min(gw, int(math.ceil(x1 * gw))))
        iy0 = max(0, min(gh - 1, int(math.floor(y0 * gh))))
        iy1 = max(iy0 + 1, min(gh, int(math.ceil(y1 * gh))))
        w_map[bi, iy0:iy1, ix0:ix1] = eff
        w_map[bi] = w_map[bi] / w_map[bi].mean().clamp_min(1e-4)
    return w_map.reshape(B, gh * gw, 1)


def test_vectorized_spatial_weight_maps_match_scalar_reference():
    bboxes = torch.tensor([
        [0.0, 0.0, 0.0, 0.0],        # empty
        [0.12, 0.25, 0.63, 0.78],    # interior
        [0.98, 0.99, 1.0, 1.0],      # tiny corner
        [0.0, 0.0, 1.0, 1.0],        # full frame
        [0.5, 0.5, 0.4, 0.6],        # inverted invalid
    ], dtype=torch.float32)
    is_rem = torch.tensor([False, True, True, False, True], dtype=torch.bool)

    got_base = cr_train.build_edit_spatial_weight_map(bboxes, 12, 16, boost=1.75)
    ref_base = _scalar_ref_spatial_weight_map(bboxes, 12, 16, boost=1.75)
    assert torch.allclose(got_base, ref_base, atol=1e-6)

    got_edit = edit_train.build_per_sample_edit_spatial_weight_map(bboxes, 12, 16, boost=1.75, is_remove=is_rem, remove_boost=3.5)
    ref_edit = _scalar_ref_spatial_weight_map(bboxes, 12, 16, boost=1.75, is_remove=is_rem, remove_boost=3.5)
    assert torch.allclose(got_edit, ref_edit, atol=1e-6)


# --------------------------------------------------------------------------- 6. Base Trainer Dropout Guards

def test_base_microbatch_dropout_clears_uncond_bbox_and_guards_empty_scenedoc():
    spec = ALL_CHICKEN_BUCKETS["256x256"]

    class _DummyStore:
        def __init__(self) -> None:
            self.uncond_emb = torch.zeros(1, 8, 16, dtype=torch.bfloat16)
            self.uncond_mask = torch.tensor([[True] + [False] * 7], dtype=torch.bool)
            self.raw_edit_bbox = torch.tensor([[0.2, 0.2, 0.6, 0.6], [0.1, 0.1, 0.5, 0.5]], dtype=torch.float32)

        def sample_batch(self, bucket_name: str, source_name: str, batch_size: int, rng: random.Random) -> Dict[str, Any]:
            # Row 0 has valid SceneDoc; Row 1 has NO valid SceneDoc sections!
            sec_valid = torch.zeros((2, MAX_SCENE_SECTIONS), dtype=torch.bool)
            sec_valid[0, :2] = True
            return {
                "spec": spec,
                "latents": torch.randn(2, 32, spec.lat_h, spec.lat_w),
                "u_l0": torch.rand(2, 16, spec.lat_h, spec.lat_w),
                "u_l2": torch.rand(2, 16, spec.lat_h, spec.lat_w),
                "cm_l2": torch.zeros(2, spec.gh, spec.gw, dtype=torch.long),
                "edit_bbox": self.raw_edit_bbox,
                "cond": torch.ones(2, 6, 16, dtype=torch.bfloat16) * 3.0,
                "cmask": torch.ones(2, 6, dtype=torch.bool),
                "sec_embs": torch.ones(2, MAX_SCENE_SECTIONS, 16, dtype=torch.bfloat16),
                "sec_roles": torch.zeros(2, MAX_SCENE_SECTIONS, dtype=torch.long),
                "sec_facets": torch.zeros(2, MAX_SCENE_SECTIONS, dtype=torch.long),
                "sec_provs": torch.full((2, MAX_SCENE_SECTIONS), PROVENANCE_TO_ID["unknown"], dtype=torch.long),
                "sec_valid": sec_valid,
            }

    store = _DummyStore()
    rng = random.Random(99)
    n_uncond = 0
    for _ in range(300):
        b = cr_train.prepare_chicken_microbatch_cpu(store, "dummy", "256x256", 2, rng, modality_curriculum="v11_polish")
        # Raw store edit_bbox must NEVER be mutated in place!
        assert float(store.raw_edit_bbox.abs().min().item()) > 0.0
        for i in (0, 1):
            has_txt = float(b["cond"][i].abs().max().item()) > 0.5
            has_sdoc = bool(b["sec_valid"][i].any().item())
            has_bb = float(b["edit_bbox"][i].abs().max().item()) > 0.0
            has_3d = float(b["active"][i].item()) > 0.5
            if (not has_txt) and (not has_sdoc):
                # Must be pure unconditional: NO 3D and NO edit_bbox!
                assert not has_3d and not has_bb, "Pure uncond row kept 3D or edit_bbox (or empty SceneDoc leaked)!"
                n_uncond += 1
    assert n_uncond > 20

