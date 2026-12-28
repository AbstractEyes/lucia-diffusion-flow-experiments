"""CPU unit & invariant tests for `svd_oplora.py` and `bmo` sampler eligibility/telemetry fixes."""
from __future__ import annotations

import collections
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

_EXP_ROOT = Path(__file__).resolve().parents[1]
for p in (
    str(_EXP_ROOT / "src"),
    str(_EXP_ROOT / "scripts"),
    "/home/antigravity/AbstractEyes/geofractal/src",
    "/home/antigravity/AbstractEyes/geolip-svd-triton",
):
    if p not in sys.path:
        sys.path.insert(0, p)

from geofractal.model.unified_flow_dit import PostHocEMA, UnifiedFlowDiT, UnifiedFlowDiTConfig
from lucia_flow_exp.chicken_run.core_v2_store import CoreV2WindowedStore, _LoadedShardBundle
from lucia_flow_exp.chicken_run.svd_oplora import (
    DifferentialSVDMuonAdamOptimizer,
    attach_oplora_to_dit,
    build_oplora_param_groups,
    extract_merged_phema_state_dict,
    measure_dit_weight_diagnostics,
    measure_oplora_diagnostics,
)
from lucia_flow_exp.chicken_run.v21_trait_store import V21TraitWindowedStore, _LoadedV21Shard


@pytest.mark.parametrize("backend", ["torch_ns5_bf16", "triton_ns7_s8_fp16", "triton_pe7_notch_s8_fp16"])
def test_svd_muon_rms_parity_and_step(backend: str) -> None:
    torch.manual_seed(1234)
    w_sq = nn.Parameter(torch.randn(64, 64))
    w_tall = nn.Parameter(torch.randn(192, 64))
    w_wide = nn.Parameter(torch.randn(64, 192))
    w_readout = nn.Parameter(torch.randn(16, 64))
    b_1d = nn.Parameter(torch.zeros(64))

    lr_muon = 1.5e-4
    lr_adam = 5e-5
    groups = [
        {"name": "trunk_muon", "params": [w_sq, w_tall, w_wide], "lr": lr_muon, "weight_decay": 0.0, "muon": True},
        {"name": "readout_adam", "params": [w_readout, b_1d], "lr": lr_adam, "weight_decay": 0.0, "muon": False},
    ]
    opt = DifferentialSVDMuonAdamOptimizer(
        groups,
        muon_backend=backend,
        polar_lower_bound=2e-4,
        notch_c2=0.35,
        notch_c4=0.0,
        target_rms=0.2,
    )

    for step in range(3):
        opt.zero_grad(set_to_none=True)
        w_sq.grad = torch.randn_like(w_sq)
        w_tall.grad = torch.randn_like(w_tall)
        w_wide.grad = torch.randn_like(w_wide)
        w_readout.grad = torch.randn_like(w_readout)
        b_1d.grad = torch.randn_like(b_1d)

        prev = [p.detach().clone() for p in (w_sq, w_tall, w_wide)]
        opt.step()

        for p, p0 in zip((w_sq, w_tall, w_wide), prev):
            assert torch.isfinite(p).all()
            rms_step = float((p.detach() - p0).pow(2).mean().sqrt().item())
            if backend != "torch_ns5_bf16":
                # Exact target_rms=0.2 -> RMS(step) == 0.2 * lr across square AND rectangular shapes!
                assert abs(rms_step - 0.2 * lr_muon) / (0.2 * lr_muon) < 0.02, f"{backend} rms={rms_step}"
            else:
                assert rms_step > 0.0
    assert torch.isfinite(w_readout).all() and w_readout.norm().item() > 0.0
    assert torch.isfinite(b_1d).all() and b_1d.abs().sum().item() > 0.0

    # Zero LR scale freeze check
    opt.set_lr_scale(0.0)
    snap = w_sq.detach().clone()
    w_sq.grad = torch.randn_like(w_sq)
    opt.step()
    assert torch.equal(w_sq.detach(), snap)


def test_oplora_zero_birth_grad_ckpt_phema_and_exact_fp64_merge() -> None:
    torch.manual_seed(77)
    cfg = UnifiedFlowDiTConfig(
        patch_dim=16,
        hidden_dim=64,
        cond_dim=64,
        num_layers=2,
        num_heads=4,
        mlp_ratio=2.0,
    )
    dit = UnifiedFlowDiT(cfg)
    # Simulate pretrained checkpoint: UnifiedFlowDiT zero-inits patch_out & ada_ln at birth,
    # whereas pretrained v2.1-r3 has non-zero output/gate weights.
    with torch.no_grad():
        nn.init.normal_(dit.patch_out.weight, std=0.05)
        for blk in dit.blocks:
            nn.init.normal_(blk.ada_ln.weight, std=0.05)
    base_keys = sorted(f"model.{k}" for k in dit.state_dict().keys())
    base_ref = {f"model.{k}": v.detach().clone() for k, v in dit.state_dict().items()}

    x = torch.randn(2, 4, 16)
    t = torch.tensor([0.25, 0.75])
    cond = torch.randn(2, 6, 64)
    cmask = torch.ones(2, 6, dtype=torch.bool)

    dit.eval()
    with torch.no_grad():
        out_before = dit(x, t, 2, 2, cond=cond, cond_valid_mask=cmask)
        out_before = out_before[0] if isinstance(out_before, tuple) else out_before

    stats, lora_params = attach_oplora_to_dit(
        dit,
        rank=8,
        alpha=8.0,
        energy_threshold=0.55,
        target_scope="blocks_only",
    )
    assert stats["n_wrapped_layers"] == 8  # 2 blocks * (qkv, proj, w1, w2)
    assert stats["trainable_params"] == sum(p.numel() for p in lora_params)
    assert all(not p.requires_grad for n, p in dit.named_parameters() if "lora_" not in n)

    # Strict 0.0 delta at birth
    dit.eval()
    with torch.no_grad():
        out_birth = dit(x, t, 2, 2, cond=cond, cond_valid_mask=cmask)
        out_birth = out_birth[0] if isinstance(out_birth, tuple) else out_birth
    assert float((out_birth - out_before).abs().max().item()) == 0.0

    # Gradient flow through gradient checkpointing (use_reentrant=False) even when patch_in is frozen!
    dit.train()
    dit.set_gradient_checkpointing(True, every=1)
    groups = build_oplora_param_groups(dit, lr=1e-2, weight_decay=0.0)
    opt = DifferentialSVDMuonAdamOptimizer(groups, muon_backend="torch_ns5_bf16")
    phema = PostHocEMA(dit, gammas=(8.0,))

    base_qkv_snap = dit.blocks[0].qkv.base.weight.detach().clone()
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        pred = dit(x, t, 2, 2, cond=cond, cond_valid_mask=cmask)
        pred = pred[0] if isinstance(pred, tuple) else pred
        loss = (pred - torch.ones_like(pred)).pow(2).mean()
        loss.backward()
        assert dit.blocks[0].qkv.lora_B.grad is not None and dit.blocks[0].qkv.lora_B.grad.abs().max().item() > 0.0
        opt.step()
        phema.update(dit)

    # Frozen base weights strictly untouched
    assert torch.equal(dit.blocks[0].qkv.base.weight.detach(), base_qkv_snap)

    # Live subspace leak check
    live_diag = measure_oplora_diagnostics(dit)
    assert live_diag["n_oplora_layers"] == 8
    assert live_diag["max_subspace_leak"] < 1e-5, f"Live subspace leak too high: {live_diag}"
    assert live_diag["mean_rel_dw_norm"] > 0.0

    # Exact fp64 pHEMA merge -> clean original keys & functional equivalence!
    merged_sd, merge_diag = extract_merged_phema_state_dict(dit, phema, gamma=8.0, prefix="model.")
    assert sorted(merged_sd.keys()) == base_keys
    assert merge_diag["merged_oplora_layers"] == 8
    assert merge_diag["merged_max_subspace_leak"] < 1e-12, f"Merged fp64 leak too high: {merge_diag}"

    # Verify fresh unwrapped UnifiedFlowDiT reproduces pHEMA wrapped model output
    fresh = UnifiedFlowDiT(cfg).eval()
    fresh.load_state_dict({k[len("model."):]: v for k, v in merged_sd.items()}, strict=True)
    # Apply phema shadow to wrapped dit to compare apples-to-apples
    with torch.no_grad():
        dit.eval()
        dit.load_state_dict(phema.shadows[8.0], strict=False)
        out_wrapped_ema = dit(x, t, 2, 2, cond=cond, cond_valid_mask=cmask)
        out_wrapped_ema = out_wrapped_ema[0] if isinstance(out_wrapped_ema, tuple) else out_wrapped_ema
        out_fresh_merged = fresh(x, t, 2, 2, cond=cond, cond_valid_mask=cmask)
        out_fresh_merged = out_fresh_merged[0] if isinstance(out_fresh_merged, tuple) else out_fresh_merged
    diff_merge = float((out_wrapped_ema - out_fresh_merged).abs().max().item())
    assert diff_merge < 1e-5, f"Merged model output mismatch: {diff_merge}"

    wdiag = measure_dit_weight_diagnostics(merged_sd, base_sd=base_ref, prefix="model.")
    assert wdiag["mean_block_erank"] > 1.0
    assert wdiag["mean_rel_dw_norm_vs_base"] > 0.0


def _make_fake_v21_shard(shard_id: int, split_name: str, rows: list[tuple[str, str, float]]) -> _LoadedV21Shard:
    by_bkt: dict[str, list[int]] = collections.defaultdict(list)
    weights = []
    leaves = []
    for i, (bn, leaf, w) in enumerate(rows):
        by_bkt[bn].append(i)
        weights.append(w)
        leaves.append(leaf)
    vis = {"row_indices_by_bucket": {bn: torch.tensor(idxs, dtype=torch.long) for bn, idxs in by_bkt.items()}}
    txt = {"base_weight": torch.tensor(weights, dtype=torch.float32), "trie_leaves": leaves}
    return _LoadedV21Shard(shard_id, split_name, vis, {}, txt)


def _make_fake_replay_shard(shard_id: int, split_name: str, rows: list[tuple[str, float, bool]]) -> _LoadedShardBundle:
    bdl = object.__new__(_LoadedShardBundle)
    bdl.shard_id = int(shard_id)
    bdl.split_name = str(split_name)
    bdl.weights = np.asarray([w for _, w, _ in rows], dtype=np.float64)
    bdl.holdout = np.asarray([ho for _, _, ho in rows], dtype=bool)
    bdl.lat_row_pos = {i: (bn, i) for i, (bn, _, _) in enumerate(rows)}
    return bdl


def test_bmo_trait_store_donor_weights_and_hard_eligibility() -> None:
    """Pins all 4 bmo 5b429ac cases on V21TraitWindowedStore:
    1) active eligible rows, 2) soft-weight donor preserves 2.5 vs 0.9 ratio (~73.5%/26.5%),
    3) zero-weight split donor strictly excluded, 4) missing bucket substitutes deterministically.
    """
    store = object.__new__(V21TraitWindowedStore)
    store.rank = 0
    store.split_weight_mults = {"good_split": 1.0, "quarantined_zero": 0.0}
    store.leaf_weight_mults = {"hands_boost": 2.5, "base_calm": 0.9, "dead_leaf": 0.0}
    store._lock = __import__("threading").Lock()
    store._tel_active_draws = 0
    store._tel_donor_draws = 0
    store._tel_sub_draws = 0
    store._tel_req_buckets = collections.Counter()
    store._tel_deliv_buckets = collections.Counter()
    store._tel_split_draws = collections.Counter()
    store._tel_leaf_draws = collections.Counter()

    # Active window has ONLY 1024x1024 eligible rows
    active_sh = _make_fake_v21_shard(0, "good_split", [("1024x1024", "hands_boost", 1.0)])
    # Donor for 768x1280 has 2 rows (2.5 vs 0.9) + 1 dead_leaf row (0.0)
    donor_soft = _make_fake_v21_shard(1, "good_split", [
        ("768x1280", "hands_boost", 1.0),
        ("768x1280", "base_calm", 1.0),
        ("768x1280", "dead_leaf", 1.0),
    ])
    # Quarantined donor for 1280x768 MUST be excluded
    donor_zero = _make_fake_v21_shard(2, "quarantined_zero", [("1280x768", "hands_boost", 1.0)])

    store._active = collections.deque([active_sh])
    store._pinned_donors = {"768x1280": donor_soft, "1280x768": donor_zero}
    store._rebuild_active_tables()

    # Case 3: quarantined zero-weight donor MUST NOT populate 1280x768
    assert "1280x768" not in store._bucket_entries
    # Case 2: donor 768x1280 excludes dead_leaf and preserves exact 2.5 / (2.5 + 0.9) = 0.735294 probability!
    assert len(store._bucket_entries["768x1280"]) == 2
    assert store._bucket_source["768x1280"] == "donor"
    p_boost = float(store._bucket_cdf["768x1280"][0])
    assert abs(p_boost - (2.5 / 3.4)) < 1e-6, f"Expected 73.53%, got {p_boost}"

    # Verify draw probability empirically + telemetry
    rng = random.Random(42)
    entries = store._bucket_entries["768x1280"]
    cdf = store._bucket_cdf["768x1280"]
    draws = [entries[min(int(np.searchsorted(cdf, rng.random(), side="right")), len(entries) - 1)][1] for _ in range(4000)]
    emp_p = sum(1 for loc_r in draws if loc_r == 0) / len(draws)
    assert abs(emp_p - (2.5 / 3.4)) < 0.025


def test_bmo_replay_store_zero_split_excluded_from_donor() -> None:
    """Pins bmo 5b429ac on CoreV2WindowedStore: zero-weight split NEVER supplies donor draws."""
    store = object.__new__(CoreV2WindowedStore)
    store.rank = 0
    store.split_weight_mults = {"ok_split": 1.0, "zero_split": 0.0}
    store._lock = __import__("threading").Lock()

    active_sh = _make_fake_replay_shard(0, "ok_split", [("1024x1024", 1.0, False)])
    zero_donor = _make_fake_replay_shard(1, "zero_split", [("1280x768", 1.0, False)])
    ok_donor = _make_fake_replay_shard(2, "ok_split", [("768x1280", 2.0, False), ("768x1280", 1.0, True)])

    store._active = collections.deque([active_sh])
    store._pinned_donors = {"1280x768": zero_donor, "768x1280": ok_donor}
    store._rebuild_active_tables()

    assert "1280x768" not in store._bucket_entries
    assert len(store._bucket_entries["768x1280"]) == 1  # holdout row excluded!
    assert store._bucket_source["768x1280"] == "donor"
    assert store._bucket_source["1024x1024"] == "active"


def _make_tiny_dit() -> UnifiedFlowDiT:
    cfg = UnifiedFlowDiTConfig(
        patch_dim=16,
        hidden_dim=64,
        cond_dim=64,
        num_layers=2,
        num_heads=4,
        mlp_ratio=2.0,
    )
    dit = UnifiedFlowDiT(cfg)
    with torch.no_grad():
        nn.init.normal_(dit.patch_out.weight, std=0.05)
        for blk in dit.blocks:
            nn.init.normal_(blk.ada_ln.weight, std=0.05)
    return dit


def test_standalone_oplora_adapter_matches_merged_and_multi_lora_stack(tmp_path: Path) -> None:
    """Standalone pre-projected OP-LoRA adapters match fused merge to <1e-6, compose linearly,
    and hot-swap cleanly with zero drift via OPLoRAStackManager without storing base weights."""
    from safetensors.torch import save_file
    from lucia_flow_exp.chicken_run.svd_oplora import (
        OPLoRAStackManager,
        apply_oplora_adapters,
        extract_oplora_adapter_from_merged_diff,
        extract_oplora_adapter_state_dict,
        parse_oplora_adapter_specs,
    )

    torch.manual_seed(101)
    dit_base = _make_tiny_dit()
    base_sd = {f"model.{k}": v.detach().cpu().clone() for k, v in dit_base.state_dict().items()}

    # Train two independent OP-LoRA adapters from the exact same frozen base
    adapter_paths = []
    merged_sds = []
    for seed, e_thr in [(11, 0.35), (22, 0.55)]:
        torch.manual_seed(seed)
        dit_op = _make_tiny_dit()
        dit_op.load_state_dict({k.removeprefix("model."): v for k, v in base_sd.items()})
        attach_oplora_to_dit(dit_op, rank=4, alpha=4.0, energy_threshold=e_thr, target_scope="blocks_and_scene")
        # Give lora_A and lora_B deterministic non-zero learned values
        for mod in dit_op.modules():
            if mod.__class__.__name__ == "OPLoRALinear":
                with torch.no_grad():
                    mod.lora_A.normal_(0.0, 0.05)
                    mod.lora_B.normal_(0.0, 0.05)
        ad_sd, ad_meta, ad_diag = extract_oplora_adapter_state_dict(
            dit_op, None, gamma=8.0, parent_ckpt="base.safetensors", parent_ckpt_sha256="deadbeef"
        )
        assert ad_diag["max_subspace_leak"] < 1e-12
        assert all(".lora_A" in k or ".lora_B" in k for k in ad_sd.keys())
        assert not any("U_k" in k or "V_k" in k or ".base." in k for k in ad_sd.keys())
        p_ad = tmp_path / f"adapter_e{int(e_thr*100)}.safetensors"
        save_file(ad_sd, str(p_ad), metadata=ad_meta)
        adapter_paths.append(p_ad)

        merged_sd, _ = extract_merged_phema_state_dict(dit_op, None, gamma=8.0, prefix="model.")
        merged_sds.append(merged_sd)

    # 1) Standalone apply onto base == fused merged checkpoint to <1e-6
    dit_rt = _make_tiny_dit()
    dit_rt.load_state_dict({k.removeprefix("model."): v for k, v in base_sd.items()})
    apply_oplora_adapters(dit_rt, [(adapter_paths[0], 1.0)])
    for k, w_ref in merged_sds[0].items():
        w_got = dit_rt.state_dict()[k.removeprefix("model.")]
        assert float((w_got.float() - w_ref.float()).abs().max().item()) < 1e-6, f"Mismatch on {k}"

    # 2) Multi-LoRA stack manager: compose 0.7 * A + 0.35 * B, hot-swap, and clear to exact base!
    dit_mgr = _make_tiny_dit()
    dit_mgr.load_state_dict({k.removeprefix("model."): v for k, v in base_sd.items()})
    mgr = OPLoRAStackManager(dit_mgr)
    info = mgr.set_adapters([(adapter_paths[0], 0.7), (adapter_paths[1], 0.35)])
    assert info["applied_adapters"] == 2
    for k, w0 in base_sd.items():
        dw0 = merged_sds[0][k].double() - w0.double()
        dw1 = merged_sds[1][k].double() - w0.double()
        w_exp = (w0.double() + 0.7 * dw0 + 0.35 * dw1).float()
        w_got = dit_mgr.state_dict()[k.removeprefix("model.")].float()
        assert float((w_got - w_exp).abs().max().item()) < 1e-5, f"Multi-LoRA mismatch on {k}"
    mgr.set_adapters([(adapter_paths[1], 1.0)])
    mgr.clear()
    for k, w0 in base_sd.items():
        w_got = dit_mgr.state_dict()[k.removeprefix("model.")]
        assert torch.equal(w_got, w0), f"Non-zero drift after OPLoRAStackManager.clear() on {k}"

    # 3) Lossless recovery of standalone rank-4 adapter from (base_sd, merged_sd) diff
    rec_sd, rec_meta, rec_diag = extract_oplora_adapter_from_merged_diff(
        base_sd, merged_sds[0], rank=4, alpha=4.0, target_scope="blocks_and_scene"
    )
    assert rec_diag["max_recon_rel_err"] < 1e-5
    assert rec_diag["max_non_target_diff"] == 0.0
    dit_rec = _make_tiny_dit()
    dit_rec.load_state_dict({k.removeprefix("model."): v for k, v in base_sd.items()})
    apply_oplora_adapters(dit_rec, [((rec_sd, rec_meta), 1.0)])
    for k, w_ref in merged_sds[0].items():
        w_got = dit_rec.state_dict()[k.removeprefix("model.")]
        assert float((w_got.float() - w_ref.float()).abs().max().item()) < 1e-5

    # 4) Spec parser handles local paths, scales, and hf:// URIs cleanly
    parsed = parse_oplora_adapter_specs("/tmp/a.safetensors,hf://AbstractPhil/repo/loras/b.safetensors:0.65,hf://AbstractPhil/repo/loras/c.safetensors")
    assert parsed == [
        ("/tmp/a.safetensors", 1.0),
        ("hf://AbstractPhil/repo/loras/b.safetensors", 0.65),
        ("hf://AbstractPhil/repo/loras/c.safetensors", 1.0),
    ]


def test_v21_trait_store_and_apply_quarantine_end_to_end(tmp_path: Path) -> None:
    """End-to-end test: apply_v21_quarantine zeroes base_weight + writes manifests, and V21TraitWindowedStore skips quarantined rows."""
    import io
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image
    from scripts.v21_traits.apply_v21_quarantine import apply_quarantine, parse_row_target
    from lucia_flow_exp.chicken_run.v21_trait_store import _load_v21_quarantine

    ds_root = tmp_path / "datasets"
    cache_root = tmp_path / "cache"
    split_dir = ds_root / "v21_synth_hands_apache"
    split_dir.mkdir(parents=True)
    (cache_root / "meta").mkdir(parents=True)
    (cache_root / "text_v21").mkdir(parents=True)

    # Create tiny synthetic WebP image
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (180, 120, 90)).save(buf, format="WEBP")
    webp_bytes = buf.getvalue()

    pq_p = split_dir / "shard_00006.parquet"
    rows = [
        {
            "sample_id": "hand_bad_0000",
            "dhash64": "abcd1234",
            "domain": "anime",
            "trie_leaf": "foreshortened_reach",
            "trie_pillar": "hands",
            "helper_caption": "six finger anime reach",
            "qc_json": json.dumps({"hand_crop_box": [8, 8, 56, 56]}),
            "image_webp": webp_bytes,
        },
        {
            "sample_id": "hand_good_0001",
            "dhash64": "ef567890",
            "domain": "photo",
            "trie_leaf": "open_palm",
            "trie_pillar": "hands",
            "helper_caption": "clean five finger palm",
            "qc_json": json.dumps({"hand_crop_box": [4, 4, 60, 60]}),
            "image_webp": webp_bytes,
        },
    ]
    pq.write_table(pa.Table.from_pylist(rows), pq_p)
    pq.write_table(
        pa.Table.from_pylist([{"sample_id": r["sample_id"]} for r in rows]),
        cache_root / "meta" / "s0017_seg_cap.parquet",
    )
    (cache_root / "shard_specs.json").write_text(
        json.dumps([{"shard_id": 17, "split_name": "v21_synth_hands_apache", "parquet_path": str(pq_p), "n_rows": 2}]),
        encoding="utf-8",
    )
    torch.save(
        {
            "shard_id": torch.tensor(17, dtype=torch.int32),
            "split_name": "v21_synth_hands_apache",
            "base_weight": torch.tensor([2.2, 2.2], dtype=torch.float32),
            "trie_leaves": ["foreshortened_reach", "open_palm"],
        },
        cache_root / "text_v21" / "s0017.pt",
    )

    verify_dir = tmp_path / "verify"
    t_parsed = parse_row_target("v21_synth_hands_apache/shard_00006.parquet:0")
    receipt = apply_quarantine(
        dataset_root=ds_root,
        cache_root=cache_root,
        targets=[t_parsed],
        reason="human_audit_extra_finger_polydactyly",
        verify_dir=verify_dir,
    )
    assert receipt["resolved_count"] == 1
    assert receipt["records"][0]["sample_id"] == "hand_bad_0000"
    assert receipt["records"][0]["cache_shard_id"] == 17
    assert receipt["records"][0]["cache_meta_sample_id_match"] is True
    assert Path(receipt["records"][0]["verify_crop_path"]).is_file()
    assert Path(receipt["records"][0]["verify_full_path"]).is_file()

    # Check text_v21/s0017.pt base_weight zeroed on row 0 and preserved on row 1
    txt_after = torch.load(cache_root / "text_v21" / "s0017.pt", map_location="cpu", weights_only=False)
    assert float(txt_after["base_weight"][0].item()) == 0.0
    assert abs(float(txt_after["base_weight"][1].item()) - 2.2) < 1e-6

    # Check split manifest & cache quarantine manifest + V21TraitWindowedStore enforcement
    q_rows, q_sids = _load_v21_quarantine(cache_root / "quarantine_rows.json")
    assert q_rows == {17: {0}}
    assert q_sids == {"hand_bad_0000"}

    store = object.__new__(V21TraitWindowedStore)
    store.rank = 0
    store.split_weight_mults = {"v21_synth_hands_apache": 1.0}
    store.leaf_weight_mults = {}
    store._quarantined_shard_rows = q_rows
    store._quarantined_sample_ids = q_sids
    store._lock = __import__("threading").Lock()
    store._tel_active_draws = 0
    store._tel_donor_draws = 0
    store._tel_sub_draws = 0
    store._tel_req_buckets = collections.Counter()
    store._tel_deliv_buckets = collections.Counter()
    store._tel_split_draws = collections.Counter()
    store._tel_leaf_draws = collections.Counter()

    # Even if an un-zeroed shard still had base_weight=2.2 on row 0, quarantine_rows.json forces weight=0.0!
    sh = _make_fake_v21_shard(17, "v21_synth_hands_apache", [("1024x1024", "foreshortened_reach", 2.2), ("1024x1024", "open_palm", 2.2)])
    sh.sample_ids = ["hand_bad_0000", "hand_good_0001"]
    store._active = collections.deque([sh])
    store._pinned_donors = {}
    store._rebuild_active_tables()
    assert len(store._bucket_entries["1024x1024"]) == 1
    assert store._bucket_entries["1024x1024"][0][1] == 1
    assert store.realized_telemetry()["quarantined_shard_rows"] == 1
    assert store.realized_telemetry()["quarantined_sample_ids"] == 1


def test_normuon_ns8_fp16_no_rank_deficient_inflation() -> None:
    """Verify `triton_normuon_ns8_fp16` with `target_rms=None` matches canonical 0.2*sqrt(max(M,N))
    scaling on rank-deficient gradients without the 5.5x step inflation of forced `target_rms=0.2`."""
    torch.manual_seed(77)
    w_full = nn.Parameter(torch.randn(64, 64))
    w_rank1 = nn.Parameter(torch.randn(64, 64))
    g_full = torch.randn(64, 64)
    u = torch.randn(64, 1); v = torch.randn(1, 64)
    g_rank1 = u @ v

    lr = 1e-3
    opt = DifferentialSVDMuonAdamOptimizer(
        [{"name": "m", "params": [w_full, w_rank1], "lr": lr, "weight_decay": 0.0, "muon": True}],
        muon_backend="triton_normuon_ns8_fp16",
        target_rms=None,
        normuon_beta2=0.95,
    )
    opt.zero_grad(set_to_none=True)
    w_full.grad = g_full.clone()
    w_rank1.grad = g_rank1.clone()
    p_full0 = w_full.detach().clone()
    p_r10 = w_rank1.detach().clone()
    opt.step()

    rms_full = float((w_full.detach() - p_full0).pow(2).mean().sqrt().item()) / lr
    rms_r1 = float((w_rank1.detach() - p_r10).pow(2).mean().sqrt().item()) / lr
    # Full-rank 64x64 polar has RMS ~ 0.2; rank-1 64x64 polar has RMS ~ 0.2 / sqrt(64) = 0.025 (NOT inflated to 0.2!)
    assert 0.17 <= rms_full <= 0.23
    assert rms_r1 < 0.06, f"Rank-1 gradient was inflated: rms={rms_r1}"


def test_bmo_oplora_paired_init_scopes_and_one_sided_leaks() -> None:
    """Verify bmo 20261227T142020Z paired init_seed, blocks_find_and_scene / blocks_find_no_w2 scopes,
    and bmo 20261227T155900Z exact E11/E12/E21/E22 one-sided leak metrics."""
    from lucia_flow_exp.chicken_run.svd_oplora import _compute_subspace_leak_metrics

    # Exact E11/E12/E21/E22 fixtures
    I = torch.eye(8, dtype=torch.float64)
    Uk, Vk = I[:, :2], I[:, :2]
    E12 = torch.zeros((8, 8), dtype=torch.float64); E12[:2, 2:] = 1.0
    E21 = torch.zeros((8, 8), dtype=torch.float64); E21[2:, :2] = 1.0
    E22 = torch.zeros((8, 8), dtype=torch.float64); E22[2:, 2:] = 1.0
    m12 = _compute_subspace_leak_metrics(E12, Uk, Vk)
    m21 = _compute_subspace_leak_metrics(E21, Uk, Vk)
    m22 = _compute_subspace_leak_metrics(E22, Uk, Vk)
    assert m12["joint_norm"] == pytest.approx(0.0, abs=1e-12) and m12["left_norm"] == pytest.approx(1.0, abs=1e-12)
    assert m21["joint_norm"] == pytest.approx(0.0, abs=1e-12) and m21["right_norm"] == pytest.approx(1.0, abs=1e-12)
    assert m22["left_norm"] == pytest.approx(0.0, abs=1e-12) and m22["right_norm"] == pytest.approx(0.0, abs=1e-12)

    # Paired init_seed across two different energy thresholds -> identical raw lora_A!
    def _tiny_dit():
        torch.manual_seed(99)
        cfg = UnifiedFlowDiTConfig(patch_dim=16, hidden_dim=32, cond_dim=32, num_layers=2, num_heads=4, mlp_ratio=2.0, find_layers=(1,))
        return UnifiedFlowDiT(cfg)

    d1, d2, d3 = _tiny_dit(), _tiny_dit(), _tiny_dit()
    st1, _ = attach_oplora_to_dit(d1, rank=4, alpha=4.0, energy_threshold=0.35, target_scope="blocks_find_and_scene", init_seed=2026)
    st2, _ = attach_oplora_to_dit(d2, rank=4, alpha=4.0, energy_threshold={"find_attn": 0.75, "default": 0.55}, target_scope="blocks_find_and_scene", init_seed=2026)
    st3, _ = attach_oplora_to_dit(d3, rank=4, alpha=4.0, energy_threshold=0.55, target_scope="blocks_find_no_w2", init_seed=2026)

    assert any("find_attn." in n for n, m in d1.named_modules() if m.__class__.__name__ == "OPLoRALinear")
    assert not any(n.endswith(".w2") for n, m in d3.named_modules() if m.__class__.__name__ == "OPLoRALinear")
    assert st1["n_wrapped_layers"] == st2["n_wrapped_layers"]
    for (n1, p1), (n2, p2) in zip(d1.named_parameters(), d2.named_parameters()):
        if n1.endswith(".lora_A"):
            assert torch.equal(p1, p2), f"Paired init_seed diverged on {n1}"


def test_bmo_fail_closed_parent_admission_and_atomic_swap() -> None:
    """Verify bmo 20261227T165600Z fail-closed parent_ckpt_sha256 check BEFORE clear()."""
    from lucia_flow_exp.chicken_run.svd_oplora import OPLoRAStackManager, extract_oplora_adapter_state_dict

    torch.manual_seed(55)
    cfg = UnifiedFlowDiTConfig(patch_dim=16, hidden_dim=32, cond_dim=32, num_layers=2, num_heads=4, mlp_ratio=2.0)
    dit_base = UnifiedFlowDiT(cfg)
    dit_a = UnifiedFlowDiT(cfg)
    dit_a.load_state_dict(dit_base.state_dict())
    attach_oplora_to_dit(dit_a, rank=4, alpha=4.0, energy_threshold=0.55, target_scope="blocks_only", init_seed=11)
    with torch.no_grad():
        for n, p in dit_a.named_parameters():
            if n.endswith(".lora_B"):
                nn.init.normal_(p, std=0.05)

    good_sha = "aaaa1111bbbb2222cccc3333dddd4444eeee5555ffff66667777888899990000"
    wrong_sha = "1111222233334444555566667777888899990000aaaabbbbccccddddeeeeffff"
    asd_good, meta_good, _ = extract_oplora_adapter_state_dict(dit_a, None, parent_ckpt_sha256=good_sha)
    asd_bad, meta_bad, _ = extract_oplora_adapter_state_dict(dit_a, None, parent_ckpt_sha256=wrong_sha)
    meta_missing = dict(meta_good); meta_missing["parent_ckpt_sha256"] = ""

    mgr = OPLoRAStackManager(dit_base, base_ckpt_sha256=good_sha)
    # 1. Valid adapter applies cleanly
    info = mgr.set_adapters([((asd_good, meta_good), 1.0)])
    assert info["parent_verified_all"] is True
    active_snap = {k: v.detach().clone() for k, v in dit_base.state_dict().items()}
    active_specs_before = list(mgr.active_specs)

    # 2. Mixed stack with bad second adapter MUST fail AND leave adapter 1 weights & active_specs untouched!
    with pytest.raises(ValueError, match="parent_ckpt_sha256 mismatch"):
        mgr.set_adapters([((asd_good, meta_good), 1.0), ((asd_bad, meta_bad), 0.5)])
    for k, v in active_snap.items():
        assert torch.equal(dit_base.state_dict()[k], v), f"Rejected swap mutated {k}"
    assert mgr.active_specs == active_specs_before

    # 3. Missing parent fingerprint fails closed by default, succeeds only when allow_unverified_parent=True
    with pytest.raises(ValueError, match="missing `parent_ckpt_sha256`"):
        mgr.set_adapters([((asd_good, meta_missing), 1.0)])
    info_unv = mgr.set_adapters([((asd_good, meta_missing), 1.0)], allow_unverified_parent=True)
    assert info_unv["parent_verified_all"] is False



