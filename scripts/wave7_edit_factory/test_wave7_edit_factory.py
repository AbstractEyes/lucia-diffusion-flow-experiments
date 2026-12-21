from __future__ import annotations

import random
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
from PIL import Image

_W7_DIR = Path(__file__).resolve().parent
if str(_W7_DIR) not in sys.path:
    sys.path.insert(0, str(_W7_DIR))

import wave7_blueprint_builder as w7bp
import wave7_fast_worker as w7fw


def _textured_image(w: int = 256, h: int = 256, seed: int = 42) -> Image.Image:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = 0.25 + 0.45 * (xx / max(w - 1, 1)) + 0.12 * np.sin(yy / 14.0)
    g = 0.25 + 0.45 * (yy / max(h - 1, 1)) + 0.12 * np.cos(xx / 16.0)
    b = 0.30 + 0.35 * np.sin((xx + yy) / 24.0)
    arr = np.stack([r, g, b], axis=-1) + rng.normal(0.0, 0.015, size=(h, w, 3)).astype(np.float32)
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _paint_box(im: Image.Image, box_norm: tuple[float, float, float, float], rgb: tuple[int, int, int]) -> Image.Image:
    arr = np.asarray(im, dtype=np.uint8).copy()
    h, w = arr.shape[:2]
    x0, y0, x1, y1 = (
        int(round(box_norm[0] * w)),
        int(round(box_norm[1] * h)),
        int(round(box_norm[2] * w)),
        int(round(box_norm[3] * h)),
    )
    arr[y0:y1, x0:x1] = np.array(rgb, dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_evaluate_edit_qc_integrity_noop_and_speckle_robust_bbox():
    base = _textured_image(256, 256, seed=7)

    # 1. Identity copy -> rejected as noop_diff
    ev_noop = w7fw.evaluate_edit_qc(base, base.copy(), op_type="spatial_add", tier="tier1_atomic", depth_src=None, depth_dst=None)
    assert not ev_noop["passed"]
    assert ev_noop["reject_reason"].startswith("noop_diff")

    # 2. Pure black / pure white / flat mid-gray collapses -> rejected
    black = Image.new("RGB", (256, 256), (0, 0, 0))
    ev_blk = w7fw.evaluate_edit_qc(base, black, op_type="optics_shift", tier="tier2_style9", depth_src=None, depth_dst=None)
    assert not ev_blk["passed"]
    assert ev_blk["reject_reason"].startswith(("collapse_flat", "collapse_black"))

    white = Image.new("RGB", (256, 256), (255, 255, 255))
    ev_wht = w7fw.evaluate_edit_qc(base, white, op_type="optics_shift", tier="tier2_style9", depth_src=None, depth_dst=None)
    assert not ev_wht["passed"]
    assert ev_wht["reject_reason"].startswith(("collapse_flat", "collapse_white"))

    flat = Image.new("RGB", (256, 256), (128, 128, 128))
    ev_flt = w7fw.evaluate_edit_qc(base, flat, op_type="optics_shift", tier="tier2_style9", depth_src=None, depth_dst=None)
    assert not ev_flt["passed"]
    assert ev_flt["reject_reason"].startswith("collapse_flat")

    # 3. High-frequency pure noise explosion -> rejected
    rng = np.random.default_rng(99)
    noise = Image.fromarray(rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8), mode="RGB")
    ev_noise = w7fw.evaluate_edit_qc(base, noise, op_type="optics_shift", tier="tier2_style9", depth_src=None, depth_dst=None)
    assert not ev_noise["passed"]
    assert ev_noise["reject_reason"].startswith("noise_explosion")

    # 4. Unwanted letterbox black bars on top + bottom -> rejected as border_artifact
    arr_bar = np.asarray(base, dtype=np.uint8).copy()
    arr_bar[:14, :] = 0
    arr_bar[-14:, :] = 0
    ev_bar = w7fw.evaluate_edit_qc(base, Image.fromarray(arr_bar), op_type="optics_shift", tier="tier2_style9", depth_src=None, depth_dst=None)
    assert not ev_bar["passed"]
    assert ev_bar["reject_reason"].startswith("border_artifact")

    # 5. Valid localized spatial_remove + isolated corner speckles -> passes & edit_bbox stays tight!
    edited = _paint_box(base, (0.25, 0.30, 0.55, 0.60), (245, 25, 25))
    arr_sp = np.asarray(edited, dtype=np.uint8).copy()
    arr_sp[2, 2] = (255, 255, 255)
    arr_sp[253, 253] = (0, 0, 0)
    ev_ok = w7fw.evaluate_edit_qc(base, Image.fromarray(arr_sp), op_type="spatial_remove", tier="tier1_atomic", depth_src=None, depth_dst=None)
    assert ev_ok["passed"], ev_ok
    x0, y0, x1, y1 = ev_ok["edit_bbox"]
    assert 0.22 <= x0 <= 0.28 and 0.27 <= y0 <= 0.33
    assert 0.52 <= x1 <= 0.58 and 0.57 <= y1 <= 0.63
    assert ev_ok["diff_l1"] == ev_ok["mean_l1"] > 0.02
    assert ev_ok["bg_preservation_l1"] == ev_ok["bg_stability_l1"] < 0.01

    # 5b. Sticky spatial_remove (tiny weak delta < 0.008 area or low fg_l1) -> rejected
    arr_st = np.asarray(base, dtype=np.float32).copy()
    arr_st[120:136, 120:136] = np.clip(arr_st[120:136, 120:136] + 22.0, 0, 255)
    ev_sticky = w7fw.evaluate_edit_qc(base, Image.fromarray(arr_st.astype(np.uint8)), op_type="spatial_remove", tier="tier1_atomic", depth_src=None, depth_dst=None)
    assert not ev_sticky["passed"]
    assert ev_sticky["reject_reason"].startswith(("sticky_remove", "noop_diff"))

    # 6. Depth correlation threshold differentiates style9 (>=0.45) vs relight (>=0.82)
    d_src = np.linspace(0.0, 1.0, 128 * 128, dtype=np.float32).reshape(128, 128)
    d_src_z = (d_src - d_src.mean()) / d_src.std()
    ortho = np.sin(np.arange(128 * 128, dtype=np.float32).reshape(128, 128) / 3.0)
    ortho_z = (ortho - ortho.mean()) / ortho.std()
    d_mid = 0.65 * d_src_z + 0.76 * ortho_z  # exact Pearson corr ~0.65
    global_shift = Image.fromarray(np.clip(255 - np.asarray(base, dtype=np.int32), 0, 255).astype(np.uint8))
    ev_s9 = w7fw.evaluate_edit_qc(base, global_shift, op_type="optics_shift", tier="tier2_style9", depth_src=d_src, depth_dst=d_mid)
    ev_rl = w7fw.evaluate_edit_qc(base, global_shift, op_type="optics_shift", tier="tier2_facet", depth_src=d_src, depth_dst=d_mid)
    assert ev_s9["passed"], ev_s9
    assert not ev_rl["passed"] and ev_rl["reject_reason"].startswith("depth_corr_low")


class _FakeEditPipe:
    def __init__(self, *, bleed: bool = False, fail_first_seed: int | None = None):
        self.bleed = bleed
        self.fail_first_seed = fail_first_seed
        self.calls: List[Dict[str, Any]] = []

    def _render_one(self, base_im: Image.Image, prompt: str, seed: int, width: int, height: int) -> Image.Image:
        if self.fail_first_seed is not None and seed == self.fail_first_seed:
            return base_im.resize((width, height))
        # Deterministic localized edit box keyed by prompt + seed so serial & batched match exactly
        h_val = sum(ord(c) for c in prompt) + (seed % 97)
        cx = 0.25 + (h_val % 30) / 100.0
        cy = 0.25 + ((h_val // 7) % 30) / 100.0
        color = ((h_val * 37) % 200 + 40, (h_val * 53) % 200 + 40, (h_val * 71) % 200 + 40)
        return _paint_box(base_im.resize((width, height)), (cx, cy, cx + 0.25, cy + 0.25), color)

    def __call__(self, *, image, prompt, width, height, num_inference_steps, generator, **kwargs):
        prompts = prompt if isinstance(prompt, list) else [prompt]
        gens = generator if isinstance(generator, list) else [generator]
        is_shared_src = isinstance(image, list) and len(image) == 1 and isinstance(image[0], Image.Image) and len(prompts) > 1
        self.calls.append({
            "batch_size": len(prompts),
            "shared_src": is_shared_src,
            "prompts": list(prompts),
            "seeds": [int(g.initial_seed()) for g in gens],
        })
        out_imgs: List[Image.Image] = []
        for idx, (pr, g) in enumerate(zip(prompts, gens)):
            if is_shared_src:
                b_im = image[0]
            elif isinstance(image, list) and isinstance(image[idx], list):
                b_im = image[idx][0]
            elif isinstance(image, list):
                b_im = image[idx]
            else:
                b_im = image
            im_out = self._render_one(b_im, pr, int(g.initial_seed()), width, height)
            if self.bleed and len(prompts) > 1 and idx == 0:
                # Simulate cross-batch attention bleed on item 0
                im_out = Image.new("RGB", (width, height), (250, 10, 250))
            out_imgs.append(im_out)
        return types.SimpleNamespace(images=out_imgs)


def test_run_pass_on_jobs_same_source_batch_aspect_batch_prefetch_and_bleed_guard(tmp_path, monkeypatch):
    import torch

    # Write 3 base WebP files to disk so PrefetchBaseCache is exercised
    p_a = tmp_path / "scene_a__base.webp"
    p_b = tmp_path / "scene_b__base.webp"
    p_c = tmp_path / "scene_c__base.webp"
    _textured_image(128, 128, seed=1).save(p_a, format="WEBP")
    _textured_image(128, 128, seed=2).save(p_b, format="WEBP")
    _textured_image(128, 128, seed=3).save(p_c, format="WEBP")

    jobs = [
        # 3 edits sharing scene_a -> same-source star-burst batch (single base decode + single src encode!)
        {"job_idx": 0, "scene_key": "scene_a", "op_id": "op0", "op_type": "spatial_add", "tier": "tier1_atomic", "width": 128, "height": 128, "base_local_path": str(p_a), "instruction": "add red mug"},
        {"job_idx": 1, "scene_key": "scene_a", "op_id": "op1", "op_type": "spatial_add", "tier": "tier1_atomic", "width": 128, "height": 128, "base_local_path": str(p_a), "instruction": "add blue lamp"},
        {"job_idx": 2, "scene_key": "scene_a", "op_id": "op2", "op_type": "spatial_add", "tier": "tier1_atomic", "width": 128, "height": 128, "base_local_path": str(p_a), "instruction": "add brass clock"},
        # 2 singleton scenes in same 128x128 aspect bucket -> aspect-bucket batch!
        {"job_idx": 3, "scene_key": "scene_b", "op_id": "cam0", "op_type": "spatial_add", "tier": "tier1_atomic", "width": 128, "height": 128, "base_local_path": str(p_b), "instruction": "add glass bowl"},
        {"job_idx": 4, "scene_key": "scene_c", "op_id": "cam1", "op_type": "spatial_add", "tier": "tier1_atomic", "width": 128, "height": 128, "base_local_path": str(p_c), "instruction": "add green plant"},
    ]

    open_counts: Dict[str, int] = {}
    orig_load = w7fw.PrefetchBaseCache._load_rgb

    @staticmethod
    def _counting_load(path: str) -> Image.Image:
        open_counts[path] = open_counts.get(path, 0) + 1
        return orig_load(path)

    monkeypatch.setattr(w7fw.PrefetchBaseCache, "_load_rgb", _counting_load)

    pipe_batched = _FakeEditPipe(bleed=False)
    out_batched, stats_b = w7fw.run_pass_on_jobs(
        pipe_batched,
        jobs,
        batch_size=4,
        steps=8,
        seed_base=1000,
        device=torch.device("cpu"),
        wave_pinned=False,
        batch_mode="auto",
        max_retries=0,
        return_stats=True,
    )

    # Every base file on disk decoded ONCE across all 3 star-burst edits of scene_a!
    assert open_counts[str(p_a)] == 1
    assert open_counts[str(p_b)] == 1
    assert open_counts[str(p_c)] == 1

    # Confirm same-source batch (bs=3, shared_src=True) AND aspect-bucket batch (bs=2) both ran
    assert any(c["batch_size"] == 3 and c["shared_src"] for c in pipe_batched.calls)
    assert any(c["batch_size"] == 2 and not c["shared_src"] for c in pipe_batched.calls)

    # Parity check vs serial mode
    pipe_serial = _FakeEditPipe(bleed=False)
    out_serial = w7fw.run_pass_on_jobs(
        pipe_serial,
        jobs,
        batch_size=1,
        steps=8,
        seed_base=1000,
        device=torch.device("cpu"),
        wave_pinned=False,
        batch_mode="serial",
        max_retries=0,
    )
    for j in jobs:
        idx = j["job_idx"]
        assert np.array_equal(np.asarray(out_batched[idx]), np.asarray(out_serial[idx]))

    # Bleed guard check: when batched item 0 bleeds, guard detects diff > 0.035 & falls back cleanly to bs=1!
    pipe_bleed = _FakeEditPipe(bleed=True)
    out_safe = w7fw.run_pass_on_jobs(
        pipe_bleed,
        jobs[:3],
        batch_size=4,
        steps=8,
        seed_base=1000,
        device=torch.device("cpu"),
        wave_pinned=False,
        batch_mode="auto",
        max_retries=0,
    )
    for idx in (0, 1, 2):
        assert np.array_equal(np.asarray(out_safe[idx]), np.asarray(out_serial[idx]))


def test_run_pass_on_jobs_inline_retry_recovers_noop():
    import torch

    base = _textured_image(128, 128, seed=11)
    seed_base = 2000
    first_seed = seed_base + 5 * 19  # job_idx=5
    pipe = _FakeEditPipe(bleed=False, fail_first_seed=first_seed)
    jobs = [
        {
            "job_idx": 5,
            "scene_key": "scene_retry",
            "op_id": "op_rm",
            "op_type": "spatial_remove",
            "tier": "tier1_atomic",
            "width": 128,
            "height": 128,
            "base_im": base,
            "instruction": "remove red ceramic vase",
        }
    ]
    outs, stats = w7fw.run_pass_on_jobs(
        pipe,
        jobs,
        batch_size=1,
        steps=8,
        seed_base=seed_base,
        device=torch.device("cpu"),
        wave_pinned=False,
        batch_mode="serial",
        max_retries=1,
        return_stats=True,
    )
    assert stats["retried"] == 1
    assert stats["recovered"] == 1
    assert stats["retry_map"][5] == 1
    assert len(pipe.calls) == 2
    assert pipe.calls[1]["seeds"] == [first_seed + 7919]
    ev = w7fw.evaluate_edit_qc(base, outs[5], op_type="spatial_remove", tier="tier1_atomic", depth_src=None, depth_dst=None)
    assert ev["passed"], ev


def test_async_chunk_shipper_overlap_cleanup_and_error_propagation(tmp_path):
    shipped_log: List[str] = []

    def _fake_ship(chunk_dir: Path, chunk_tag: str, *, primary_repo: str, hf_token: str):
        time.sleep(0.03)
        shipped_log.append(chunk_tag)
        return primary_repo, f"https://hf.co/commit/{chunk_tag}"

    shipper = w7fw.AsyncChunkShipper(max_inflight=1, ship_fn=_fake_ship)
    for ci in range(2):
        cdir = tmp_path / f"chunk_{ci}"
        cdir.mkdir()
        (cdir / "records.jsonl").write_text("{}\n", encoding="utf-8")
        (cdir / "contact_sheet.png").write_bytes(b"PNGDATA")
        base_f = tmp_path / f"base_{ci}.webp"
        base_f.write_bytes(b"WEBP")
        sheet_dst = tmp_path / f"saved_sheet_{ci}.png"
        shipper.submit(
            chunk_dir=cdir,
            chunk_tag=f"RE_wave7_c{ci:02d}",
            summary={"verified_edits": 10 + ci, "scenes_kept": 3},
            primary_repo="owner/prep",
            hf_token="",
            contact_sheet_dst=sheet_dst,
            cleanup_base_paths=[str(base_f)],
        )

    done = shipper.wait_all()
    assert [d["chunk_tag"] for d in done] == ["RE_wave7_c00", "RE_wave7_c01"]
    assert shipped_log == ["RE_wave7_c00", "RE_wave7_c01"]
    for ci in range(2):
        assert (tmp_path / f"saved_sheet_{ci}.png").read_bytes() == b"PNGDATA"
        assert not (tmp_path / f"chunk_{ci}").exists()
        assert not (tmp_path / f"base_{ci}.webp").exists()

    # Error propagation check
    def _failing_ship(*args, **kwargs):
        raise RuntimeError("hub down")

    bad_shipper = w7fw.AsyncChunkShipper(max_inflight=1, ship_fn=_failing_ship)
    bad_dir = tmp_path / "chunk_bad"
    bad_dir.mkdir()
    bad_shipper.submit(
        chunk_dir=bad_dir,
        chunk_tag="RE_wave7_bad",
        summary={"verified_edits": 1, "scenes_kept": 1},
        primary_repo="owner/prep",
        hf_token="",
    )
    with pytest.raises(RuntimeError, match="hub down"):
        bad_shipper.wait_all()


def test_commit_caption9b_chunk_atomic_single_commit_with_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(w7fw.time, "sleep", lambda _s: None)
    rec_p = tmp_path / "records.jsonl"
    mk_p = tmp_path / "lucia9b_captioned.json"
    rec_p.write_text('{"scene_key":"s1"}\n', encoding="utf-8")
    mk_p.write_text('{"chunk_tag":"tag1"}\n', encoding="utf-8")

    commits: List[Dict[str, Any]] = []

    class _FakeApi:
        def __init__(self):
            self.attempts = 0

        def create_commit(self, *, repo_id, repo_type, operations, commit_message):
            self.attempts += 1
            if self.attempts == 1:
                raise RuntimeError("transient 503")
            commits.append({
                "repo_id": repo_id,
                "repo_type": repo_type,
                "paths": [op.path_in_repo for op in operations],
                "msg": commit_message,
            })

    api = _FakeApi()
    w7fw._commit_caption9b_chunk_atomic(
        api,
        repo_id="owner/prep",
        chunk_tag="RE_wave7_c00",
        rec_p=rec_p,
        mk_p=mk_p,
        commit_message="Attach 9B captions",
        retries=3,
    )
    assert api.attempts == 2
    assert len(commits) == 1
    assert commits[0]["paths"] == [
        f"{w7fw.OUT_PREFIX}/RE_wave7_c00/records.jsonl",
        f"{w7fw.OUT_PREFIX}/RE_wave7_c00/lucia9b_captioned.json",
    ]


def test_wave7_blueprint_builder_taxonomy_and_avoid_terms():
    rng = random.Random(1234)
    for dom, hint in (
        ("human_portrait", "adult portrait of a woman holding a glossy red ceramic vase in a sunlit studio"),
        ("tabletop_object", "wooden cafe table with a brass desk lamp and porcelain teapot"),
        ("outdoor_scene", "city street with a vintage bicycle parked by a stone wall"),
    ):
        edits = w7bp.build_4_edits_for_base(
            scene_key=f"s_{dom}",
            domain=dom,
            caption_hint=hint,
            rng=rng,
            edits_per_scene=4,
        )
        assert len(edits) == 4
        for ed in edits:
            assert ed["edit_family"] in ("spatial", "style", "optics", "camera", "mobility", "precision")
            assert isinstance(ed["edit_subtask"], str) and ed["edit_subtask"]
            assert isinstance(ed["avoid_terms"], list)

    # Specific verified-absent avoid_terms checks
    assert "glossy red ceramic vase" in w7bp.derive_avoid_terms("spatial_remove", target_entity="a glossy red ceramic vase")
    assert w7bp.derive_avoid_terms("spatial_remove", target_entity="main foreground prop") == []
    assert "color" in w7bp.derive_avoid_terms(
        "optics_shift",
        op_id="w7_s9_pure_trix_bw_monochrome",
        tier="tier2_style9",
        instruction="pure 100% black-and-white 35mm Tri-X monochrome film",
    )
    assert "2d flat illustration" in w7bp.derive_avoid_terms(
        "optics_shift",
        op_id="w7_s9_polymer_claymation_studio",
        tier="tier2_style9",
        instruction="handcrafted stop-motion 3D polymer claymation miniature diorama",
    )
    assert "beard" in w7bp.derive_avoid_terms(
        "style_spectrum",
        op_id="w7_groom_clean_shaven",
        instruction="make the person completely clean-shaven with zero facial hair",
    )
    assert "extra fingers" in w7bp.derive_avoid_terms(
        "hand_repair",
        direction_policy="reverse_only_to_base",
    )
