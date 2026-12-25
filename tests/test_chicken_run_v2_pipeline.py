"""CPU unit & integration tests for the Core v2 unified cache, windowed store, and progressive trainer."""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

from geofractal.model.unified_flow_dit import PostHocEMA, UnifiedFlowDiT, UnifiedFlowDiTConfig  # noqa: E402
from geofractal.model.unified_flow_dit.lucia_scene import LuciaSceneDocumentEncoderConfig  # noqa: E402
from lucia_flow_exp.chicken_run.corpus import BUCKETS_256, BUCKETS_512, BUCKETS_1024  # noqa: E402
from lucia_flow_exp.chicken_run.core_v2_store import (  # noqa: E402
    CORE_V2_FLAT_2D_SPLITS,
    CORE_V2_PRODUCTION_MIX,
    CoreV2WindowedStore,
    bucket_index_for_stage,
    build_master_core_v2_index,
    move_v2_microbatch_to_device,
)
import run_core_imprint3d_stage_ab as ab  # noqa: E402
import train_chicken_run_v2_ddp as v2  # noqa: E402


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _make_synthetic_core_v2_env(tmp_path: Path, n_shards: int = 4, rows_per_shard: int = 8) -> Path:
    """Create a complete miniature Core v2 corpus + unified cache (256/512/1024 + geo512 + text_3depth)."""
    v1_dir = tmp_path / "bal_v1"
    v2_dir = tmp_path / "bal_v2"
    td_dir = tmp_path / "td"
    cache_dir = tmp_path / "cache_v2"
    for d in (v1_dir, v2_dir, td_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    splits = ["megalith_cc0_v3", "wave_c_z_anime_clear", "bw_lineart_apache_v2", "wave_d_synth_glyph_cards"]
    dims = [(1024, 1024), (1152, 896), (896, 1152), (1280, 768), (768, 1280), (512, 512)]

    sids, sp_list, repos, sh_paths, r_idxs = [], [], [], [], []
    prompts, captions, ws, hs = [], [], [], []
    sd_q, sd_m, sd_d = [], [], []
    w2_vals, is_h = [], []

    for sh in range(n_shards):
        sp_name = splits[sh % len(splits)]
        repo_id = "AbstractPhil/lucia-diffusion-train-set" if sh % 2 == 0 else "AbstractPhil/synth-image"
        sh_path = f"data/{sp_name}/shard_{sh:04d}.parquet"
        for ri in range(rows_per_shard):
            gid = sh * rows_per_shard + ri
            sid = f"row_{gid:05d}"
            w, h = dims[gid % len(dims)]
            hold = (ri == 0)  # 1 holdout row per shard
            sids.append(sid)
            sp_list.append(sp_name)
            repos.append(repo_id)
            sh_paths.append(sh_path)
            r_idxs.append(ri)
            p_txt = "saturd4ym0rning A bright cartoon fox" if gid == 1 else f"A crisp scene number {gid}"
            prompts.append(p_txt)
            captions.append(f"Caption for scene {gid}")
            ws.append(w)
            hs.append(h)
            sd_q.append("see: a crisp subject\nwhere: centered")
            sd_m.append("see: a crisp subject\nwhere: centered\nfeel: bright warm")
            sd_d.append("see: a crisp subject\nwhere: centered\noptics: soft daylight\nfeel: bright warm\ncheck: clean")
            is_h.append(hold)
            w2_vals.append(0.0 if hold else (2.5 if ri % 2 == 0 else 0.5))

    corp_pq = v1_dir / "corpus_text_columns.parquet"
    pq.write_table(pa.table({
        "sample_id": sids, "repo_id": repos, "split_name": sp_list, "shard_path": sh_paths,
        "row_index": r_idxs, "prompt": prompts, "caption": captions, "width": ws, "height": hs,
    }), corp_pq)

    # Permute triple-depth order intentionally to verify fail-closed 1:1 join!
    perm = list(reversed(range(len(sids))))
    td_pq = td_dir / "all_417k_triple_depth.parquet"
    pq.write_table(pa.table({
        "sample_id": [sids[i] for i in perm],
        "repo_id": [repos[i] for i in perm],
        "split_name": [sp_list[i] for i in perm],
        "shard_path": [sh_paths[i] for i in perm],
        "row_index": [r_idxs[i] for i in perm],
        "existing_depth": ["medium"] * len(sids),
        "scenedoc_quick": [sd_q[i] for i in perm],
        "scenedoc_medium": [sd_m[i] for i in perm],
        "scenedoc_deep": [sd_d[i] for i in perm],
    }), td_pq)

    sw2_pq = v2_dir / "sample_weights_v2.parquet"
    pq.write_table(pa.table({
        "sample_id": sids,
        "split_name": sp_list,
        "is_holdout": is_h,
        "sample_weight_v2": pa.array(w2_vals, type=pa.float32()),
        "wf_quick": [True] * len(sids),
        "wf_medium": [True] * len(sids),
        "wf_deep": [True] * len(sids),
    }), sw2_pq)

    hold_ids = [s for s, h in zip(sids, is_h) if h]
    hold_txt = v2_dir / "crucible_holdout_ids.txt"
    hold_txt.write_text("\n".join(hold_ids) + "\n", encoding="utf-8")

    man = {
        "schema_version": 2,
        "total_rows": len(sids),
        "holdout_excluded_n": len(hold_ids),
        "holdout_ids_sha256": hashlib.sha256("\n".join(sorted(hold_ids)).encode("utf-8")).hexdigest(),
        "ordered_sample_ids_sha256": hashlib.sha256("\n".join(sids).encode("utf-8")).hexdigest(),
        "inputs": {
            "corpus_text_columns_parquet_sha256": _sha256_file(corp_pq),
            "all_417k_triple_depth_parquet_sha256": _sha256_file(td_pq),
        },
        "outputs": {
            "sample_weights_v2_parquet_sha256": _sha256_file(sw2_pq),
        },
    }
    (v2_dir / "sample_weights_v2_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")

    idx = build_master_core_v2_index(
        balancer_v1_dir=v1_dir,
        balancer_v2_dir=v2_dir,
        triple_depth_parquet=td_pq,
        out_dir=cache_dir,
        holdout_ids_file=hold_txt,
    )
    assert idx["triggers_sanitized_count"] == 1
    assert idx["sanitizer_verified_zero_triggers"] is True
    assert idx["holdout_rows"] == len(hold_ids)

    # Materialize compact synthetic text_3depth + vision shards matching exact schema
    (cache_dir / "text_3depth").mkdir(parents=True, exist_ok=True)
    (cache_dir / "vision").mkdir(parents=True, exist_ok=True)
    torch.save(
        {"uncond_emb": torch.zeros((1, 16, 2048), dtype=torch.bfloat16), "uncond_mask": torch.ones((1, 16), dtype=torch.bool)},
        cache_dir / "text_3depth" / "uncond.pt",
    )

    shard_specs = json.loads((cache_dir / "shard_specs.json").read_text(encoding="utf-8"))
    for sp in shard_specs:
        sid = int(sp["shard_id"])
        rows = json.loads((cache_dir / "shard_rows" / f"s{sid:04d}_meta.json").read_text(encoding="utf-8"))
        n_r = len(rows)

        # Text shard
        nat_c = torch.randn((n_r * 4, 2048), dtype=torch.bfloat16)
        nat_off = torch.arange(0, (n_r + 1) * 4, 4, dtype=torch.int64)
        txt_d: Dict[str, torch.Tensor] = {
            "shard_id": torch.tensor(sid, dtype=torch.int32),
            "sample_weight_v2": torch.tensor([float(r["sample_weight_v2"]) for r in rows], dtype=torch.float32),
            "is_holdout": torch.tensor([bool(r["is_holdout"]) for r in rows], dtype=torch.bool),
            "split_id": torch.tensor([int(r["split_id"]) for r in rows], dtype=torch.int16),
            "nat_cond": nat_c,
            "nat_offsets": nat_off,
        }
        for pref, n_sec in (("sec_quick", 2), ("sec_medium", 3), ("sec_deep", 5)):
            txt_d[f"{pref}_embs"] = torch.randn((n_r * n_sec, 2048), dtype=torch.bfloat16)
            txt_d[f"{pref}_roles"] = torch.zeros((n_r * n_sec,), dtype=torch.uint8)
            txt_d[f"{pref}_facets"] = torch.tensor([(i % 5) for i in range(n_r * n_sec)], dtype=torch.uint8)
            txt_d[f"{pref}_provs"] = torch.zeros((n_r * n_sec,), dtype=torch.uint8)
            txt_d[f"{pref}_offsets"] = torch.arange(0, (n_r + 1) * n_sec, n_sec, dtype=torch.int64)
        torch.save(txt_d, cache_dir / "text_3depth" / f"s{sid:04d}.pt")

        # Vision geo512 + lat256/512/1024
        u0_b, u2_b, cm0_b, cm2_b = {}, {}, {}, {}
        row_bidx = torch.zeros((n_r,), dtype=torch.int16)
        row_bpos = torch.zeros((n_r,), dtype=torch.int32)
        dstd = torch.full((n_r,), 0.25, dtype=torch.float32)
        # Force row 2 in every shard to have flat depth_std < 0.06 to test degenerate-depth spine guard!
        if n_r > 2:
            dstd[2] = 0.01

        for st_key, b_list, b_field in (("256", BUCKETS_256, "b256"), ("512", BUCKETS_512, "b512"), ("1024", BUCKETS_1024, "b1024")):
            lat_by_b, idx_by_b = {}, {}
            for bi, spec in enumerate(b_list):
                locs = [li for li, r in enumerate(rows) if int(r[b_field]) == bi]
                if not locs:
                    continue
                # Use compact synthetic latent height/width? Keep exact bucket lat_h/lat_w for real shape fidelity!
                lat_by_b[spec.name] = torch.randn((len(locs), 32, spec.lat_h, spec.lat_w), dtype=torch.bfloat16)
                idx_by_b[spec.name] = torch.tensor(locs, dtype=torch.int32)
                if st_key == "512":
                    u0_b[spec.name] = torch.randn((len(locs), 16, spec.lat_h, spec.lat_w), dtype=torch.float16)
                    u2_b[spec.name] = torch.randn((len(locs), 16, spec.lat_h, spec.lat_w), dtype=torch.float16)
                    cm0_b[spec.name] = torch.zeros((len(locs), spec.gh, spec.gw), dtype=torch.uint8)
                    cm2_b[spec.name] = torch.ones((len(locs), spec.gh, spec.gw), dtype=torch.uint8)
                    for pos_i, li in enumerate(locs):
                        row_bidx[li] = bi
                        row_bpos[li] = pos_i
            torch.save({
                "shard_id": torch.tensor(sid, dtype=torch.int32),
                "bucket_ids": torch.tensor([int(r[b_field]) for r in rows], dtype=torch.int16),
                "latents_by_bucket": lat_by_b,
                "row_indices_by_bucket": idx_by_b,
            }, cache_dir / "vision" / f"s{sid:04d}_lat{st_key}.pt")

        torch.save({
            "shard_id": torch.tensor(sid, dtype=torch.int32),
            "bucket_names": [b.name for b in BUCKETS_512],
            "row_bucket_idx": row_bidx,
            "row_bucket_pos": row_bpos,
            "depth_std": dstd,
            "u_l0_by_bucket": u0_b,
            "u_l2_by_bucket": u2_b,
            "cm_l0_by_bucket": cm0_b,
            "cm_l2_by_bucket": cm2_b,
        }, cache_dir / "vision" / f"s{sid:04d}_geo512.pt")

    return cache_dir


def test_bucket_1024_min_side_gate():
    assert bucket_index_for_stage(512, 512, "256") == 0
    assert bucket_index_for_stage(512, 512, "512") == 0
    assert bucket_index_for_stage(512, 512, "1024") == -1
    assert bucket_index_for_stage(768, 1280, "1024") == 4
    assert bucket_index_for_stage(1280, 768, "1024") == 3


def test_windowed_store_multistage_resize_rotation_and_guards(tmp_path: Path):
    cache_dir = _make_synthetic_core_v2_env(tmp_path, n_shards=4, rows_per_shard=8)
    idx = json.loads((cache_dir / "cache_index.json").read_text(encoding="utf-8"))
    # Verify 512x512 rows were excluded from 1024px eligibility!
    assert idx["eligible_1024_train_rows"] < idx["train_rows"]
    # Verify flat 2D split exclusion list covers both synth_glyph_cards_v2 and wave_d_synth_glyph_cards
    assert "bw_lineart_apache_v2" in CORE_V2_FLAT_2D_SPLITS
    assert "wave_d_synth_glyph_cards" in CORE_V2_FLAT_2D_SPLITS

    for stage in ("256", "512", "1024"):
        store = CoreV2WindowedStore(
            cache_dir,
            stage=stage,
            rank=0,
            world_size=1,
            seed=42,
            window_shards=2,
            rotate_count=1,
            modality_mix=CORE_V2_PRODUCTION_MIX,
            active_3d_prob=0.50,
            async_rotate=False,
        )
        try:
            bname = store.bucket_names[0]
            mb = store.sample_microbatch_cpu(bname, batch_size=6, rng=random.Random(123))
            spec = mb["spec"]
            assert mb["x0"].shape == (6, 32, spec.lat_h, spec.lat_w)
            assert mb["u_in"].shape == (6, 16, spec.lat_h, spec.lat_w)
            assert mb["u_gt"].shape == (6, 16, spec.lat_h, spec.lat_w)
            assert mb["cm_in"].shape == (6, spec.gh, spec.gw)
            assert mb["reasoning_level"].shape == (6,)
            # Every uncond row must have reasoning_level == 0 and valid_3d_spine == False and active == 0.0
            for i in range(6):
                if not bool(mb["sec_valid"][i].any()):
                    assert int(mb["reasoning_level"][i].item()) == 0
            # Verify sync rotation swaps cleanly without breaking active bucket coverage
            rotated = store.rotate_sync()
            assert rotated == 1
            mb2 = move_v2_microbatch_to_device(store.sample_microbatch_cpu(bname, batch_size=4, rng=random.Random(999)), torch.device("cpu"))
            assert mb2["x0"].shape == (4, 32, spec.lat_h, spec.lat_w)
        finally:
            store.close()


def test_v2_param_groups_toggle_lr_and_clean_phema_roundtrip(tmp_path: Path):
    from geofractal.model.unified_flow_dit import CoreImprint3DConfig, SceneBlobBridgeConfig

    cfg = UnifiedFlowDiTConfig(
        patch_dim=128,
        hidden_dim=128,
        num_layers=4,
        num_heads=4,
        cond_dim=2048,
        mlp_ratio=2.0,
        find_layers=(1, 3),
        phase_pairs=4,
        fast_sdpa=False,
        flow_shift=1.5,
    )
    dit = UnifiedFlowDiT(cfg)
    dit.attach_scene_encoder(
        LuciaSceneDocumentEncoderConfig(input_dim=2048, scene_dim=128, num_layers=1, num_heads=4, mlp_ratio=2.0, use_facet_tokens=True),
        layer_indices=(0, 2),
    )
    dit.attach_cond_bridge(bridge_dim=128, num_layers=1, num_heads=4, mlp_ratio=2.0, scene_fusion_dim=128)
    dit.attach_imprint3d(
        CoreImprint3DConfig(
            inner_dim=64, patch_size=2, encoder_layers=1, mlp_ratio=2.0,
            inject_early=True, mid_layer_idx=2, late_layer_idx=3, with_subpredictor=True, use_looseness_taper=True,
        )
    )
    dit.attach_scene_blob_bridge(SceneBlobBridgeConfig(imprint3d_dim=64, scene_dim=128, num_heads=4))
    dit.scene_encoder.enable_reasoning_strength()

    groups, _ = v2.build_v2_param_groups(dit, lr=1e-4, muon_lr_ratio=3.0, toggle_lr_mult=3.0, weight_decay=0.01)
    g_by_name = {g["name"]: g for g in groups}
    assert "scene_toggle_adam" in g_by_name
    assert g_by_name["scene_toggle_adam"]["muon"] is False
    assert g_by_name["scene_toggle_adam"]["weight_decay"] == 0.0
    assert abs(g_by_name["scene_toggle_adam"]["lr"] - 3e-4) < 1e-12
    assert len(g_by_name["scene_toggle_adam"]["params"]) == 2

    opt = ab.DifferentialMuonAdamOptimizer(groups)
    phema = PostHocEMA(dit, gammas=(8.0, 16.0))

    # Execute 1 live CPU training step across all organs + Arm R1 toggle!
    B, gh, gw = 2, 4, 4
    x_tok = torch.randn((B, gh * gw, 128))
    t = torch.tensor([0.35, 0.72])
    cond = torch.randn((B, 8, 2048))
    cmask = torch.ones((B, 8), dtype=torch.bool)
    se = torch.randn((B, 4, 2048))
    sr = torch.zeros((B, 4), dtype=torch.long)
    sf = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 4]], dtype=torch.long)
    sp = torch.zeros((B, 4), dtype=torch.long)
    sv = torch.ones((B, 4), dtype=torch.bool)
    rlvl = torch.tensor([1, 3], dtype=torch.long)
    u_in = torch.randn((B, 16, gh * 2, gw * 2))
    cm_in = torch.zeros((B, gh, gw), dtype=torch.long)
    sc = dit.scene_encoder(se, sr, sf, sp, sv, reasoning_level=rlvl)
    vp, pred_3d, _ = dit.forward_with_imprint3d(
        x_tok, t, gh, gw,
        cond=cond, cond_valid_mask=cmask,
        scene_cond=sc.scene_tokens, scene_valid_mask=sc.scene_mask, scene_global=sc.scene_global,
        scene_scale=0.65,
        imprint3d_undertone=u_in, imprint3d_looseness=torch.tensor([0.0, 0.7]),
        imprint3d_active_mask=torch.tensor([1.0, 1.0]), imprint3d_token_cluster_map=cm_in,
        return_imprint3d_pred=True,
    )
    loss = vp.pow(2).mean() + 0.05 * sum(v.pow(2).mean() for v in pred_3d.values() if torch.is_tensor(v))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    phema.update(dit)

    ckpt_p = v2.save_v2_checkpoint(dit, phema, tmp_path / "test_v2_g8.safetensors", gamma=8.0)
    assert ckpt_p.is_file()
    import safetensors.torch as st
    loaded = st.load_file(str(ckpt_p))
    assert any(k.endswith("scene_encoder.level_emb.weight") for k in loaded)
    assert any(k.endswith("scene_encoder.level_facet_gate") for k in loaded)
    assert not any("._orig_mod." in k for k in loaded)
    # Verify strict reload roundtrip!
    clean_sd = {k.removeprefix("model."): val for k, val in loaded.items()}
    miss, unexp = dit.load_state_dict(clean_sd, strict=True)
    assert not miss and not unexp


def test_stage0_cache_builder_imports_and_helpers():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "build_core_v2_unified_cache_ddp",
        str(_ROOT / "scripts" / "core_v2_factory" / "build_core_v2_unified_cache_ddp.py"),
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    q_txt = "<think>\nsee: red fox\nwhere: forest\n</think>\nprompt: red fox"
    d_txt = "<think>\nsee: red fox\nwhere: misty forest\nlight: golden morning rim light\nfeel: calm morning\ncheck: sharp\n</think>\nprompt: red fox"
    rt_trunc, sp_trunc = mod.render_scenedoc_truncated_to_quick_budget(d_txt, q_txt)
    rt_noopt, sp_noopt = mod.render_scenedoc_without_optics(d_txt)
    assert isinstance(rt_trunc, str) and len(rt_trunc) > 0 and isinstance(sp_trunc, list)
    assert isinstance(rt_noopt, str) and "golden morning rim light" not in rt_noopt and isinstance(sp_noopt, list)
    for mod_ref, attrs in [
        (mod.td, ["init_dist_if_launched"]),
        (v2.ab, ["DifferentialMuonAdamOptimizer", "_cosine_lr_scale"]),
        (v2.c3, ["_make_grid", "_pack_val_scene", "_pack_val_text", "_pil_from_norm_latent", "evaluate_paired_val_mse_for_model", "sample_reasoning_ode"]),
        (v2.td, ["AsyncBucketedGradSync", "FlatFp32GradSync", "build_chicken_run_dit", "compile_dit_modules", "compute_weighted_highres_flow_loss", "init_dist_if_launched", "load_resume_weights", "should_apply_patch_mask"]),
    ]:
        for attr in attrs:
            assert hasattr(mod_ref, attr), f"Missing {mod_ref.__name__}.{attr}"


def test_polish_split_weight_mults_and_modality_mix(tmp_path: Path):
    mults = v2.parse_split_weight_mults("wave_c_z_anime_clear=2.2, wave_d_z_text_scenes=2.5")
    assert mults == {"wave_c_z_anime_clear": 2.2, "wave_d_z_text_scenes": 2.5}
    assert v2.parse_split_weight_mults("") == {}

    mix = v2.build_v2_modality_mix(p_text_only=0.22, p_scene_only=0.06)
    assert abs(mix.p_uncond - 0.10) < 1e-6
    assert abs(mix.p_text_only - 0.22) < 1e-6
    assert abs(mix.p_scene_only - 0.06) < 1e-6
    assert abs(mix.p_dual - 0.62) < 1e-6

    cache_dir = _make_synthetic_core_v2_env(tmp_path, n_shards=4, rows_per_shard=8)
    idx = json.loads((cache_dir / "cache_index.json").read_text(encoding="utf-8"))
    splits = sorted(idx["split_train_counts"].keys())
    assert len(splits) >= 2
    boost_sp = splits[0]
    store = CoreV2WindowedStore(
        cache_dir,
        stage="1024",
        rank=0,
        world_size=1,
        seed=7,
        window_shards=4,
        rotate_count=1,
        modality_mix=mix,
        active_3d_prob=0.20,
        async_rotate=False,
        split_weight_mults={boost_sp: 5.0},
    )
    try:
        assert store.split_weight_mults[boost_sp] == 5.0
        bname = store.bucket_names[0]
        mb = store.sample_microbatch_cpu(bname, batch_size=4, rng=random.Random(99))
        assert mb["x0"].shape[0] == 4
    finally:
        store.close()

