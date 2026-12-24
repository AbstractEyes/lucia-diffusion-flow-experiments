"""End-to-end CPU unit & integration tests for `scripts/run_3level_reasoning_crucible.py`.

Exercises every critical path on tiny synthetic tensors & a real tiny `UnifiedFlowDiT` BEFORE any GPU spend:
  1. Counterfactual SceneDoc builders (`truncated_to_quick_budget` + `without_optics` pre-encoding strip).
  2. Stratified shard roster & disjoint holdout selection (`select_crucible_shards_and_holdout`).
  3. Zero-copy image-first `TripleDepthCrucibleStore` multi-depth sampling.
  4. Real `UnifiedFlowDiT` + `enable_reasoning_strength()` + `DifferentialMuonAdamOptimizer` +
     `clear_frozen_grads_to_none` proving bit-exact trunk SHA-256 freeze while toggle weights update.
  5. `evaluate_paired_val_mse_for_model` across `matched_geometry_3d_off`, `matched_geometry_3d_on`,
     `full_uncond_inference_reference`, and counterfactuals `CF1`–`CF5`.
  6. `sample_reasoning_ode` across `unified`, `3branch`, `4corner`, `neg_cond` (`standard`/`apg`), and
     `depth_contrast_scale`.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import run_3level_reasoning_crucible as r3
import run_core_imprint3d_stage_ab as ab
from geofractal.model.unified_flow_dit import (
    CoreImprint3DConfig,
    LuciaSceneDocumentEncoderConfig,
    UnifiedFlowDiT,
    UnifiedFlowDiTConfig,
    build_core_imprint3d_param_groups,
)
from geofractal.model.unified_flow_dit.imprint_3d import UNDERTONE_CHANNELS
from geofractal.model.unified_flow_dit.lucia_scene import FACET_TO_ID, PROVENANCE_TO_ID
from lucia_flow_exp.chicken_run.reasoning_crucible import (
    clear_frozen_grads_to_none,
    compute_param_fingerprint,
)
from lucia_flow_exp.imprint_3d.hip_adapter import _patchify_4d


def _build_tiny_dit() -> UnifiedFlowDiT:
    L, D, H = 4, 64, 4
    cfg = UnifiedFlowDiTConfig(
        patch_dim=128,
        hidden_dim=D,
        cond_dim=2048,
        num_layers=L,
        num_heads=H,
        mlp_ratio=2.0,
        rotary_kind="golden_irrational",
        rotary_theta=10000.0,
        find_layers=(1, 3),
        phase_pairs=8,
        init_find_gain=4.0,
        fast_sdpa=True,
        flow_shift=1.5,
    )
    dit = UnifiedFlowDiT(cfg)
    dit.attach_scene_encoder(
        LuciaSceneDocumentEncoderConfig(input_dim=2048, scene_dim=D, num_layers=1, num_heads=4, mlp_ratio=2.0, use_facet_tokens=True),
        layer_indices=(0, 2),
    )
    dit.attach_cond_bridge(bridge_dim=D, num_layers=1, num_heads=4, mlp_ratio=2.0, scene_fusion_dim=D)
    dit.attach_imprint3d(
        CoreImprint3DConfig(
            inner_dim=32,
            patch_size=2,
            encoder_layers=1,
            mlp_ratio=2.0,
            inject_early=True,
            mid_layer_idx=2,
            late_layer_idx=3,
            with_subpredictor=True,
            use_looseness_taper=True,
        )
    )
    return dit


def test_counterfactual_scenedoc_builders_truncate_and_strip_optics():
    quick_txt = (
        "see: A red fox in a pine forest.\n"
        "place: Fox stands centered on mossy ground.\n"
        "tags: fox, forest, autumn"
    )
    deep_txt = (
        "see: A red fox with thick rust fur in a pine forest.\n"
        "place: Fox stands centered on mossy ground between dark trunks.\n"
        "light: Warm golden-hour shafts cutting diagonally from the left.\n"
        "colour: Burnt orange fur against deep emerald pine needles.\n"
        "feel: Crisp autumn stillness.\n"
        "critique: Sharp eyes and fur texture.\n"
        "tags: fox, forest, autumn, golden hour"
    )

    r_trunc, spans_trunc = r3.render_scenedoc_truncated_to_quick_budget(deep_txt, quick_txt)
    assert len(spans_trunc) == 3  # 2 thoughts + 1 tags wording matching quick budget
    assert "golden-hour" not in r_trunc

    r_no_opt, spans_no_opt = r3.render_scenedoc_without_optics(deep_txt)
    assert "golden-hour" not in r_no_opt
    assert "Burnt orange" not in r_no_opt
    assert all(sec.facet != "optics" for sec, _, _ in spans_no_opt)
    assert any(sec.facet == "entity" for sec, _, _ in spans_no_opt)


def test_select_crucible_shards_and_holdout_stratified_and_wf_only(tmp_path: Path):
    sids, splits, repos, shards, ridxs, wq, wm, wd = [], [], [], [], [], [], [], []
    for sp in ("megalith_cc0_v3", "wave_c_z_anime_clear", "infinigen_3d_v2_clean", "wave_d_z_text_scenes"):
        for sh_i in range(3):
            for ri in range(20):
                sid = f"{sp}_sh{sh_i}_r{ri}"
                sids.append(sid)
                splits.append(sp)
                repos.append("AbstractPhil/lucia-diffusion-train-set")
                shards.append(f"data/{sp}/shard_{sh_i:04d}.parquet")
                ridxs.append(ri)
                # Mark row 0 as non-well-formed in deep to prove holdout excludes non-wf rows!
                wq.append(True)
                wm.append(True)
                wd.append(ri != 0)

    corp_pq = tmp_path / "corpus_text_columns.parquet"
    td_pq = tmp_path / "all_417k_triple_depth.parquet"
    pq.write_table(pa.table({"sample_id": sids, "split_name": splits}), corp_pq)
    pq.write_table(
        pa.table({
            "sample_id": sids,
            "repo_id": repos,
            "split_name": splits,
            "shard_path": shards,
            "row_index": pa.array(ridxs, type=pa.int32()),
            "wf_quick": wq,
            "wf_medium": wm,
            "wf_deep": wd,
        }),
        td_pq,
    )
    roster = r3.select_crucible_shards_and_holdout(
        corpus_parquet=corp_pq,
        triple_depth_parquet=td_pq,
        out_dir=tmp_path / "out",
        shards_per_split=2,
        val_size=16,
        seed=42,
    )
    assert roster["n_shards"] == 8  # 4 splits * 2 shards
    assert roster["val_size"] == 16
    assert all(cnt == 4 for cnt in roster["holdout_by_split"].values())
    hold_ids = [ln.strip() for ln in Path(roster["holdout_ids_file"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(hold_ids) == 16 and len(set(hold_ids)) == 16
    assert all(not sid.endswith("_r0") for sid in hold_ids)


def test_store_warmup_freeze_paired_mse_and_ode_sampler_on_tiny_dit(tmp_path: Path):
    torch.manual_seed(7)
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    N = 6
    lat_h, lat_w = 8, 8
    gh, gw = 4, 4

    def _mk_sec(n_rows: int, n_sec: int, include_optics: bool = True) -> dict:
        tot = n_rows * n_sec
        facets = [FACET_TO_ID["optics"] if (include_optics and j % 3 == 0) else FACET_TO_ID["entity"] for j in range(tot)]
        return {
            "sec_embs": torch.randn((tot, 2048), dtype=torch.bfloat16),
            "sec_roles": torch.zeros((tot,), dtype=torch.uint8),
            "sec_facets": torch.tensor(facets, dtype=torch.uint8),
            "sec_provs": torch.full((tot,), PROVENANCE_TO_ID["thought"], dtype=torch.uint8),
            "sec_offsets": torch.arange(0, tot + 1, n_sec, dtype=torch.int64),
        }

    torch.save({
        "uncond_emb": torch.randn((1, 8, 2048), dtype=torch.bfloat16),
        "uncond_mask": torch.tensor([[True, True, False, False, False, False, False, False]], dtype=torch.bool),
    }, shards_dir / "uncond.pt")

    torch.save({
        "latents": torch.randn((N, 32, lat_h, lat_w), dtype=torch.float16),
        "u_l0": torch.randn((N, UNDERTONE_CHANNELS, lat_h, lat_w), dtype=torch.float16),
        "u_l2": torch.randn((N, UNDERTONE_CHANNELS, lat_h, lat_w), dtype=torch.float16),
        "cm_l2": torch.zeros((N, gh, gw), dtype=torch.uint8),
        "nat_cond": torch.randn((N * 4, 2048), dtype=torch.bfloat16),
        "nat_offsets": torch.arange(0, N * 4 + 1, 4, dtype=torch.int64),
        "weights_v2": torch.linspace(0.5, 2.0, N, dtype=torch.float32),
        "wf_qmd": torch.ones((N, 3), dtype=torch.bool),
        "sec_quick": _mk_sec(N, 2),
        "sec_medium": _mk_sec(N, 3),
        "sec_deep": _mk_sec(N, 5),
    }, shards_dir / "part_r0.pt")

    store = r3.TripleDepthCrucibleStore(shards_dir)
    batch = store.sample_batch(4, random.Random(123), torch.device("cpu"))
    assert batch["x0"].shape == (4, 32, lat_h, lat_w)
    assert batch["reasoning_level"].shape == (4,)

    # Real tiny DiT (simulate loaded trained stage_256px checkpoint where readout & scene bridges are awake)
    dit = _build_tiny_dit()
    with torch.no_grad():
        for n_p, p in dit.named_parameters():
            if any(k in n_p for k in ("patch_out", "final_ada", "scene_conditioners", "scene_fusers")):
                if p.abs().max().item() == 0.0:
                    p.normal_(0.0, 0.05)
    dit.scene_encoder.enable_reasoning_strength()
    warmup_ids = {id(dit.scene_encoder.level_emb.weight), id(dit.scene_encoder.level_facet_gate)}
    warmup_p = [p for p in dit.parameters() if id(p) in warmup_ids]
    frozen_p = [p for p in dit.parameters() if id(p) not in warmup_ids]
    groups, info = build_core_imprint3d_param_groups(
        dit, trunk_lr=1e-3, imprint3d_lr=1e-3, scene_lr=1e-3, coop_lr=1e-3, train_find_gain=True, weight_decay=0.05
    )
    assert "scene_encoder.level_emb.weight" in info["manifest"]["scene_adam"]
    assert "scene_encoder.level_facet_gate" in info["manifest"]["scene_adam"]

    opt = ab.DifferentialMuonAdamOptimizer(groups)
    fp_frozen_0 = compute_param_fingerprint(frozen_p)
    fp_toggle_0 = compute_param_fingerprint(warmup_p)

    # Run 1 training step with active reasoning_level=[1,2,3,3]
    dit.train()
    opt.zero_grad(set_to_none=True)
    x_tok, _, _ = _patchify_4d(batch["x0"], 2)
    t_v = torch.full((4,), 0.5)
    lvls = torch.tensor([1, 2, 3, 3], dtype=torch.long)
    sc_enc = dit.scene_encoder(
        batch["sec_embs"], batch["sec_roles"], batch["sec_facets"],
        batch["sec_provs"], torch.ones_like(batch["sec_valid"]), reasoning_level=lvls,
    )
    v_pred, _, _ = dit.forward_with_imprint3d(
        x_tok, t_v, gh, gw,
        cond=batch["cond"], cond_valid_mask=batch["cmask"],
        scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask,
        scene_global=sc_enc.scene_global, scene_scale=1.0,
        imprint3d_undertone=batch["u_in"], imprint3d_looseness=batch["loose"],
        imprint3d_active_mask=batch["active"], imprint3d_token_cluster_map=batch["cm_l2"],
        scene_blob_coop_scale=0.0, return_imprint3d_pred=False, return_imprint3d_writes=False,
    )
    (v_pred.pow(2).mean()).backward()
    clear_frozen_grads_to_none(frozen_p)
    opt.step()

    assert compute_param_fingerprint(frozen_p) == fp_frozen_0, "Frozen trunk drifted under DifferentialMuonAdamOptimizer!"
    assert compute_param_fingerprint(warmup_p) != fp_toggle_0, "Zero-born toggle parameters failed to wake up!"

    # Test paired val MSE + CF1–CF5 + provenance-stratified fresh-vs-fresh readouts!
    val_data = {
        "sample_ids": [f"val_{i}" for i in range(4)],
        "repo_ids": ["AbstractPhil/lucia-diffusion-train-set"] * 2 + ["AbstractPhil/synth-image"] * 2,
        "split_names": ["megalith_cc0_v3", "wave_c_z_anime_clear", "pd12m_modern_w2", "qwen_deepfashion_fused"],
        "existing_depths": ["medium", "medium", "deep", "deep"],
        "latents": torch.randn((4, 32, lat_h, lat_w), dtype=torch.float16),
        "u_l0": torch.randn((4, UNDERTONE_CHANNELS, lat_h, lat_w), dtype=torch.float16),
        "cm_l2": torch.zeros((4, gh, gw), dtype=torch.uint8),
        "nat_cond": torch.randn((4 * 4, 2048), dtype=torch.bfloat16),
        "nat_offsets": torch.arange(0, 4 * 4 + 1, 4, dtype=torch.int64),
        "sec_quick": _mk_sec(4, 2),
        "sec_medium": _mk_sec(4, 3),
        "sec_deep": _mk_sec(4, 5),
        "sec_deep_trunc": _mk_sec(4, 2),
        "sec_deep_no_optics": _mk_sec(4, 4, include_optics=False),
    }
    u_pt = torch.load(shards_dir / "uncond.pt", map_location="cpu", weights_only=True)
    ev = r3.evaluate_paired_val_mse_for_model(
        dit, val_data, u_pt["uncond_emb"], u_pt["uncond_mask"],
        has_reasoning_toggle=True, device=torch.device("cpu"), batch_size=2,
    )
    assert len(ev["noise_digest_full_sha256"]) == 64
    assert ev["matched_geometry_3d_off"]["valid"] is True
    assert ev["matched_geometry_3d_off"]["geometry_mode"] == "3d_off"
    assert ev["matched_geometry_3d_on"]["valid"] is True
    assert ev["matched_geometry_3d_on"]["geometry_mode"] == "3d_on"
    assert ev["full_uncond_inference_reference"]["geometry_mode"] == "full_uncond_3d_off"
    strat = ev["stratified_by_existing_depth_and_source"]["by_repo_and_existing_depth"]
    assert strat["AbstractPhil/lucia-diffusion-train-set::orig_medium"]["fresh_vs_fresh_contrast"]["label"] == "fresh_deep_vs_fresh_quick_on_orig_medium"
    assert strat["AbstractPhil/synth-image::orig_deep"]["fresh_vs_fresh_contrast"]["label"] == "fresh_medium_vs_fresh_quick_on_orig_deep"
    assert ev["cf1_shuffled_depth_label"]["applicable"] is True
    assert len(ev["cf4_continuous_scene_scale_sweep"]) == 6
    assert ev["cf5_blind_3d_spine_zero_regression"]["n_checked"] == 4

    # Test 4-corner / 3-branch / negative / cross-depth ODE sampler on CPU (3 steps)
    dit.eval()
    c2 = torch.randn((2, 8, 2048), dtype=torch.float32)
    m2 = torch.ones((2, 8), dtype=torch.bool)
    sc_t = (sc_enc.scene_tokens[:2].detach(), sc_enc.scene_mask[:2].detach(), sc_enc.scene_global[:2].detach())
    for decomp, gmode, dcs, nscale in (
        ("unified", "apg", 0.0, 0.0),
        ("3branch", "standard", 0.0, 1.5),
        ("4corner", "apg", 0.5, 1.5),
    ):
        z_out = r3.sample_reasoning_ode(
            dit, lat_h=lat_h, lat_w=lat_w, cond=c2, cmask=m2,
            uncond=u_pt["uncond_emb"].float(), umask=u_pt["uncond_mask"],
            scene_tuple=sc_t, low_scene_tuple=sc_t, neg_cond=(c2 if nscale > 0 else None),
            neg_mask=(m2 if nscale > 0 else None), neg_scale=nscale,
            depth_contrast_scale=dcs, decomposition=decomp, guidance_mode=gmode,
            steps=3, seed=42, device=torch.device("cpu"),
        )
        assert z_out.shape == (2, 32, lat_h, lat_w)
        assert torch.isfinite(z_out).all()


def test_fail_closed_swapped_parquet_row_and_manifest_digest_mismatch(tmp_path: Path):
    """bmo gate: reordered same-path Parquet shard MUST fail closed on sample_id check, and stale manifest hashes reject."""
    import io
    import pytest
    from PIL import Image

    def _png_bytes(rgb: tuple[int, int, int]) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (16, 16), rgb).save(buf, format="PNG")
        return buf.getvalue()

    pq_p = tmp_path / "shard_0000.parquet"
    b_red, b_blue = _png_bytes((220, 20, 20)), _png_bytes((20, 20, 220))
    pq.write_table(
        pa.table({"sample_id": ["img_a", "img_b"], "image_bytes": [b_red, b_blue]}),
        pq_p,
    )
    # Exact aligned read succeeds
    pils = r3.read_verified_shard_images(pq_p, [(0, "img_a", "sp"), (1, "img_b", "sp")], resolution=16)
    assert len(pils) == 2 and pils[0].getpixel((8, 8))[0] > 200 and pils[1].getpixel((8, 8))[2] > 200

    # Swap rows inside the SAME Parquet path -> MUST fail closed BEFORE VAE encoding!
    pq.write_table(
        pa.table({"sample_id": ["img_b", "img_a"], "image_bytes": [b_blue, b_red]}),
        pq_p,
    )
    with pytest.raises(ValueError, match="alignment MISMATCH"):
        r3.read_verified_shard_images(pq_p, [(0, "img_a", "sp"), (1, "img_b", "sp")], resolution=16)

    # Manifest digest & frozen holdout equality fail-closed test
    f_sw2 = tmp_path / "sw2.parquet"
    f_td = tmp_path / "td.parquet"
    f_corp = tmp_path / "corp.parquet"
    f_hold = tmp_path / "holdout.txt"
    f_sw2.write_bytes(b"sw2_v1")
    f_td.write_bytes(b"td_v1")
    f_corp.write_bytes(b"corp_v1")
    f_hold.write_text("h1\nh2\n", encoding="utf-8")

    man = {
        "outputs": {"sample_weights_v2_parquet_sha256": r3._sha256_file(f_sw2)},
        "inputs": {
            "all_417k_triple_depth_parquet_sha256": r3._sha256_file(f_td),
            "corpus_text_columns_parquet_sha256": r3._sha256_file(f_corp),
        },
    }
    res = r3.verify_rebalance_v2_manifest_against_files(
        sw2_manifest=man, sw2_parquet=f_sw2, triple_depth_parquet=f_td, corpus_parquet=f_corp,
        holdout_ids_file=f_hold, sw2_holdout_ids=["h2", "h1"],
    )
    assert len(res["sample_weights_v2_sha256"]) == 64

    # Mutate 1 byte of sw2 -> fails closed!
    f_sw2.write_bytes(b"sw2_v2")
    with pytest.raises(ValueError, match="sample_weights_v2.parquet SHA-256 mismatch"):
        r3.verify_rebalance_v2_manifest_against_files(
            sw2_manifest=man, sw2_parquet=f_sw2, triple_depth_parquet=f_td, corpus_parquet=f_corp,
            holdout_ids_file=f_hold, sw2_holdout_ids=["h1", "h2"],
        )

    # Restore sw2, mismatch frozen holdout IDs -> fails closed!
    f_sw2.write_bytes(b"sw2_v1")
    with pytest.raises(ValueError, match="Frozen holdout ID mismatch"):
        r3.verify_rebalance_v2_manifest_against_files(
            sw2_manifest=man, sw2_parquet=f_sw2, triple_depth_parquet=f_td, corpus_parquet=f_corp,
            holdout_ids_file=f_hold, sw2_holdout_ids=["h1", "h3"],
        )


def test_select_crucible_holdout_cli_is_strictly_torch_free(tmp_path: Path):
    """bmo orchestrator gate: CPU holdout selector MUST run with torch/safetensors/geofractal blocked."""
    import subprocess

    b1 = tmp_path / "bal_v1"
    b1.mkdir()
    td_pq = tmp_path / "td.parquet"
    out_d = tmp_path / "cruc_out"
    sids = [f"s_{i:02d}" for i in range(12)]
    splits = ["megalith_cc0_v3"] * 6 + ["wave_c_z_anime_clear"] * 6
    pq.write_table(pa.table({"sample_id": sids, "split_name": splits}), b1 / "corpus_text_columns.parquet")
    pq.write_table(
        pa.table({
            "sample_id": sids,
            "repo_id": ["AbstractPhil/lucia-diffusion-train-set"] * 12,
            "split_name": splits,
            "shard_path": ["data/a/sh0.parquet"] * 6 + ["data/b/sh0.parquet"] * 6,
            "row_index": pa.array(list(range(6)) + list(range(6)), type=pa.int32()),
            "wf_quick": [True] * 12,
            "wf_medium": [True] * 12,
            "wf_deep": [True] * 12,
        }),
        td_pq,
    )
    script_p = _ROOT / "scripts" / "core_v2_factory" / "select_crucible_holdout.py"
    code = (
        "import runpy, sys\n"
        "for mod in ('torch', 'safetensors', 'geofractal', 'diffusers', 'transformers'):\n"
        "    sys.modules[mod] = None\n"
        f"sys.argv = [{str(script_p)!r}, '--balancer-v1-dir', {str(b1)!r}, '--triple-depth-parquet', {str(td_pq)!r}, "
        f"'--out-dir', {str(out_d)!r}, '--val-size', '4', '--shards-per-split', '1']\n"
        f"runpy.run_path({str(script_p)!r}, run_name='__main__')\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"Torch-free selector failed: {res.stderr}"
    assert (out_d / "crucible_holdout_ids.txt").is_file()
    assert (out_d / "crucible_shard_roster.json").is_file()
    assert len((out_d / "crucible_holdout_ids.txt").read_text(encoding="utf-8").splitlines()) == 4


def test_cross_arm_paired_contrasts_and_did_fail_closed():
    """bmo paired outcome gate: R1-R0 and stratified fresh-vs-fresh DiD compute exact paired stats & fail closed on mismatch."""
    import pytest

    base_meta = {
        "n_val": 4,
        "noise_digest_full_sha256": "a" * 64,
        "sample_ids": ["s0", "s1", "s2", "s3"],
        "repo_ids": ["repo_a", "repo_a", "repo_b", "repo_b"],
        "split_names": ["sp_m", "sp_m", "sp_d", "sp_d"],
        "existing_depths": ["medium", "medium", "deep", "deep"],
        "pairing_digests": {
            "3d_off": {"uncond": "d0", "text_only": "d1", "quick": "d2", "medium": "d3", "deep": "d4"},
            "3d_on": {"uncond": "e0", "text_only": "e1", "quick": "e2", "medium": "e3", "deep": "e4"},
        },
    }
    # R0 has deep-quick = -0.05; R1 has deep-quick = -0.10 -> DiD = -0.05 (favoring R1)
    r0_mse = {
        "uncond": [1.0, 1.0, 1.0, 1.0],
        "text_only": [0.9, 0.9, 0.9, 0.9],
        "quick": [0.80, 0.80, 0.80, 0.80],
        "medium": [0.77, 0.77, 0.76, 0.76],
        "deep": [0.75, 0.75, 0.75, 0.75],
    }
    r1_mse = {
        "uncond": [1.0, 1.0, 1.0, 1.0],
        "text_only": [0.9, 0.9, 0.9, 0.9],
        "quick": [0.80, 0.80, 0.80, 0.80],
        "medium": [0.75, 0.75, 0.73, 0.73],
        "deep": [0.70, 0.70, 0.70, 0.70],
    }
    per_img = {
        "arm_r0_content": {**base_meta, "has_reasoning_toggle": False, "mse_by_mode": {"3d_off": r0_mse, "3d_on": r0_mse}},
        "arm_r1_toggle": {**base_meta, "has_reasoning_toggle": True, "mse_by_mode": {"3d_off": r1_mse, "3d_on": r1_mse}},
    }
    out = r3.compute_cross_arm_paired_contrasts(per_img)
    assert out["applicable"] is True
    assert out["conditional_on_single_training_seed"] is True
    g0 = out["by_geometry_mode"]["3d_off"]
    assert abs(g0["direct_arm_a_minus_arm_b"]["deep"]["mean_delta"] - (-0.05)) < 1e-6
    assert abs(g0["difference_in_differences_all"]["deep_minus_quick_did"]["mean_delta"] - (-0.05)) < 1e-6
    # Stratified fresh-vs-fresh DiDs:
    # orig_medium -> deep-quick DiD = -0.05; orig_deep -> medium-quick DiD = (-0.07) - (-0.04) = -0.03
    strat = g0["stratified_by_repo_and_existing_depth"]
    assert abs(strat["repo_a::orig_medium"]["fresh_vs_fresh_did"]["mean_delta"] - (-0.05)) < 1e-6
    assert abs(strat["repo_b::orig_deep"]["fresh_vs_fresh_did"]["mean_delta"] - (-0.03)) < 1e-6

    # Fail-closed on noise_digest mismatch
    bad = {
        "arm_r0_content": per_img["arm_r0_content"],
        "arm_r1_toggle": {**per_img["arm_r1_toggle"], "noise_digest_full_sha256": "b" * 64},
    }
    with pytest.raises(ValueError, match="noise_digest mismatch"):
        r3.compute_cross_arm_paired_contrasts(bad)


def test_stage_pinned_init_checkpoint_local_sha256(tmp_path: Path):
    """bmo init-pinning gate: stage_pinned_init_checkpoint hashes local init snapshot and fails closed if missing."""
    import pytest

    ckpt = tmp_path / "init.safetensors"
    ckpt.write_bytes(b"pinned_weights_v1")
    cache_d = tmp_path / "cache"
    p_out, prov = r3.stage_pinned_init_checkpoint(str(ckpt), cache_d, resolution=256, rank=0)
    assert Path(p_out) == ckpt.resolve()
    assert prov["file_sha256"] == r3._sha256_file_local(ckpt)
    assert (cache_d / "pinned_init_256px.provenance.json").is_file()

    with pytest.raises(FileNotFoundError):
        r3.stage_pinned_init_checkpoint(str(tmp_path / "missing.safetensors"), cache_d, resolution=256, rank=0)


def test_common_init_fingerprint_gate_uses_returned_receipt_key():
    """bmo gate: verify_arm_common_init_fingerprints must match the exact key emitted by train_3level_arm_ddp."""
    import pytest

    fp = "f1f51d5f46f6" + "0" * 52
    rec_r0 = {
        "arm": "arm_r0_content",
        "resolution": 256,
        "common_init_param_fingerprint": fp,
        "use_reasoning_toggle": False,
    }
    rec_r1 = {
        "arm": "arm_r1_toggle",
        "resolution": 256,
        "common_init_param_fingerprint": fp,
        "use_reasoning_toggle": True,
    }
    assert r3.verify_arm_common_init_fingerprints({"arm_r0_content": rec_r0, "arm_r1_toggle": rec_r1}) == fp

    with pytest.raises(RuntimeError, match="mismatch"):
        r3.verify_arm_common_init_fingerprints({
            "arm_r0_content": rec_r0,
            "arm_r1_toggle": {**rec_r1, "common_init_param_fingerprint": "deadbeef" + "0" * 56},
        })

    with pytest.raises(RuntimeError, match="Missing common_init_param_fingerprint"):
        r3.verify_arm_common_init_fingerprints({"arm_r0_content": {"arm": "arm_r0_content"}})


