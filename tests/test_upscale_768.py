"""CPU & 2-rank distributed parity unit tests for the 8-GPU 512/768 multi-aspect upscale pipeline."""

from __future__ import annotations

import os
import random
import socket
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

_EXP_ROOT = Path(__file__).resolve().parents[1]
_GF_SRC = _EXP_ROOT.parent / "geofractal" / "src"
for p in (str(_GF_SRC), str(_EXP_ROOT / "src"), str(_EXP_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from geofractal.model.unified_flow_dit import (  # noqa: E402
    CoreImprint3DConfig,
    PhaseKeyBank,
    SceneBlobBridgeConfig,
    UnifiedFlowDiT,
    UnifiedFlowDiTConfig,
    export_hf_automodel,
)
from lucia_flow_exp.imprint_3d.primitive_blob_fitter import rasterize_coco_segmentation_aspect  # noqa: E402
from lucia_flow_exp.upscale_768.corpus import (  # noqa: E402
    ALL_BUCKETS,
    MmapBucketStore,
    SOURCE_TO_INT,
    assign_bucket,
    match_natural_coco_spans,
)
import train_768_upscale_ddp8 as up768  # noqa: E402


def test_native_resolution_law_and_aspect_assignment():
    # Native 512x512 (FFHQ/DeepFashion in ft1) MUST be rejected from tier="768"!
    assert assign_bucket(512, 512, "768") is None
    assert assign_bucket(640, 480, "768") is None  # min_side < 640 AND area < 500k
    assert assign_bucket(640, 480, "512").name == "640x448"
    assert assign_bucket(480, 640, "512").name == "448x640"
    assert assign_bucket(512, 512, "512").name == "512x512"

    # Native high-res DOCCI / Mega-Liminal / AIC map cleanly to all 5 768px buckets
    assert assign_bucket(1024, 1024, "768").name == "768x768"
    assert assign_bucket(1500, 1000, "768").name == "896x640"
    assert assign_bucket(1000, 1500, "768").name == "640x896"
    assert assign_bucket(1920, 1080, "768").name == "960x576"
    assert assign_bucket(1080, 1920, "768").name == "576x960"
    assert assign_bucket(843, 1067, "768").name == "640x896"


def test_aspect_coco_polygon_rasterizer_alignment():
    # A 640x480 image center-cropped to 640x448 trims 16px from top and 16px from bottom.
    # A box spanning x=[160..480], y=[128..352] occupies exact middle [0.25..0.75] in both axes!
    poly = [[160.0, 128.0, 480.0, 128.0, 480.0, 352.0, 160.0, 352.0]]
    m = rasterize_coco_segmentation_aspect(poly, orig_h=480, orig_w=640, target_h=448, target_w=640, out_h=56, out_w=80)
    assert m is not None and m.shape == (56, 80)
    # Center must be 1.0, corners must be 0.0, area ~ 0.25
    assert m[28, 40] == 1.0
    assert m[2, 2] == 0.0 and m[53, 77] == 0.0
    assert 0.22 <= float(m.mean()) <= 0.28


def test_natural_coco_span_matcher():
    prompt = "wide interior photograph, yellow walls, orange upholstered chairs around a dining table, woman standing near a television and a pink flower vase"
    spans = match_natural_coco_spans(prompt, [(1, "person"), (2, "tv"), (3, "chair"), (4, "vase")])
    by_cid = {cid: prompt[c0:c1] for cid, c0, c1 in spans}
    assert 1 in by_cid and "woman" in by_cid[1].lower()
    assert 2 in by_cid and "television" in by_cid[2].lower()
    assert 3 in by_cid and "chair" in by_cid[3].lower()
    assert 4 in by_cid and "vase" in by_cid[4].lower()
    # Non-overlapping guarantee
    ranges = sorted((c0, c1) for _, c0, c1 in spans)
    for i in range(len(ranges) - 1):
        assert ranges[i][1] <= ranges[i + 1][0]


def _make_tiny_v2_bundle(bundle_dir: Path, *, cond_dim: int = 2048) -> None:
    cfg = UnifiedFlowDiTConfig(
        patch_dim=16, hidden_dim=32, cond_dim=cond_dim, num_layers=2, num_heads=4,
        mlp_ratio=2.0, layer_modes=("chordal", "softmax"), find_layers=(1,), phase_pairs=4,
        init_find_gain=4.0, fast_sdpa=True, flow_shift=2.5,
    )
    dit = UnifiedFlowDiT(cfg)
    dit.attach_cond_bridge(bridge_dim=32, num_layers=1, num_heads=4, mlp_ratio=2.0)
    dit.attach_imprint3d(CoreImprint3DConfig(in_channels=16, inner_dim=16, patch_size=2, encoder_layers=1, with_subpredictor=True))
    dit.attach_scene_blob_bridge(SceneBlobBridgeConfig(imprint3d_dim=16, scene_dim=cond_dim, attn_dim=16, num_heads=4, max_clusters=6))
    export_hf_automodel(
        dit, bundle_dir, grid_size=4, patch_side=2, latent_channels=4, latent_patch_size=2,
        latent_mean=[0.0] * 128, latent_std=[1.0] * 128,
    )


def _make_synthetic_mmap_shards(cache_root: Path) -> None:
    shards = cache_root / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    torch.save({
        "uncond_emb": torch.zeros((1, 32, 2048), dtype=torch.bfloat16),
        "uncond_mask": torch.tensor([[True] + [False] * 31], dtype=torch.bool),
    }, shards / "uncond.pt")

    # Create 2 tiny synthetic buckets (one 768-tier scaled down for CPU speed, one 512-tier)
    for bname, src, lat_h, lat_w, has_st in [
        ("896x640", "docci", 8, 12, False),
        ("640x448", "coco", 8, 10, True),
    ]:
        N = 4
        bdir = shards / bname
        bdir.mkdir(parents=True, exist_ok=True)
        gh, gw = lat_h // 2, lat_w // 2
        nat_c = torch.randn((N * 10, 2048), dtype=torch.bfloat16)
        nat_o = torch.zeros((N * 10,), dtype=torch.uint8)
        if has_st:
            nat_o[2:4] = 1
            nat_o[5:7] = 2
        nat_off = torch.arange(0, (N + 1) * 10, 10, dtype=torch.int64)
        cm = torch.zeros((N, gh, gw), dtype=torch.uint8)
        cm[:, : gh // 2, : gw // 2] = 1
        cm[:, gh // 2 :, gw // 2 :] = 2
        torch.save({
            "latents": torch.randn((N, 4, lat_h, lat_w), dtype=torch.float32),
            "u_l0": torch.randn((N, 16, lat_h, lat_w), dtype=torch.float16),
            "u_l2": torch.randn((N, 16, lat_h, lat_w), dtype=torch.float16),
            "cm_l2": cm,
            "nat_cond": nat_c,
            "nat_owner": nat_o,
            "nat_offsets": nat_off,
            "struct_cond": nat_c.clone() if has_st else torch.empty((0, 2048), dtype=torch.bfloat16),
            "struct_owner": nat_o.clone() if has_st else torch.empty((0,), dtype=torch.uint8),
            "struct_offsets": nat_off.clone() if has_st else torch.zeros((1,), dtype=torch.int64),
            "struct_row_map": torch.arange(N, dtype=torch.int64) if has_st else torch.full((N,), -1, dtype=torch.int64),
            "has_struct": torch.full((N,), 1 if has_st else 0, dtype=torch.uint8),
            "source_id": torch.full((N,), SOURCE_TO_INT[src], dtype=torch.int32),
        }, bdir / "part_r0.pt")


def test_mmap_store_and_end_to_end_cpu_train_smoke():
    torch.manual_seed(7)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _make_tiny_v2_bundle(root / "v2_bundle")
        _make_synthetic_mmap_shards(root / "cache")

        store = MmapBucketStore(root / "cache" / "shards")
        assert "896x640" in store.buckets and "640x448" in store.buckets
        mb = up768.prepare_training_microbatch(store, "coco", "640x448", 2, random.Random(1), torch.device("cpu"))
        assert mb["x0"].shape == (2, 4, 8, 10)
        assert mb["cond"].shape[0] == 2 and mb["cond"].shape[2] == 2048

        # Run 3 full steps of run_training() on CPU (including mixed 768/512 buckets + unused find_gain + pHEMA!)
        class _Args:
            cache_dir = str(root / "cache")
            out_dir = str(root / "out")
            base_repo = str(root / "v2_bundle")
            resume_ckpt = ""
            steps = 3
            micro_batch = 2
            trunk_lr = 4e-5
            imprint3d_lr = 1.5e-4
            coop_lr = 2e-4
            muon_lr_ratio = 3.0
            trunk_wd = 0.01
            grad_weight = 0.15
            warmup_steps = 1
            log_every = 1
            save_every = 0
            seed = 123
            grad_checkpointing = True
            no_phema = False
            upload_ckpts = False
            hf_upload_prefix = "test"
            hf_upload_repo = "test/test"

        dit, _, _, _, rec = up768.run_training(_Args(), rank=0, world=1, device=torch.device("cpu"))
        assert rec["steps"] == 3 and (root / "out" / "final_phema_g8.safetensors").is_file()
        assert torch.isfinite(dit.patch_out.weight).all()


def _gloo_parity_worker(rank: int, world: int, port: int, bundle_dir: str, out_path: str):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world)
    try:
        dit, _, _, _ = up768.load_v2_dit_fp32(bundle_dir, torch.device("cpu"))
        for p in dit.parameters():
            dist.broadcast(p.data, src=0)
        trainable = [p for p in dit.parameters() if p.requires_grad]
        syncer = up768.FlatFp32GradSync(trainable, torch.device("cpu"))

        # Rank 0 runs sample 0 (with find_enabled=False so find_gain has grad=None!), Rank 1 runs sample 1 (with find_enabled=True)!
        # Proves FlatFp32GradSync NEVER hangs when one rank leaves a param unused and averages exact fp32 grads!
        g = torch.Generator().manual_seed(500 + rank)
        x = torch.randn((1, 4, 8, 8), generator=g)
        c = torch.randn((1, 8, 2048), generator=g)
        cm = torch.ones((1, 8), dtype=torch.bool)
        u = torch.randn((1, 16, 8, 8), generator=g)
        clm = torch.ones((1, 4, 4), dtype=torch.long)
        x_tok, gh, gw = up768._patchify_4d(x, 2)
        bank = PhaseKeyBank(num_keys=8, pairs=4, mode="simplex")
        q_ph = bank.lookup(torch.zeros((1, 16), dtype=torch.long))
        k_ph = bank.lookup(torch.zeros((1, 8), dtype=torch.long))
        q_bm = torch.ones((1, 16), dtype=torch.bool)
        k_bm = torch.ones((1, 8), dtype=torch.bool)

        dit.zero_grad(set_to_none=True)
        v_pred, p3d, _ = dit.forward_with_imprint3d(
            x_tok, torch.tensor([0.5]), gh, gw, cond=c, cond_valid_mask=cm,
            query_phases=(q_ph if rank == 1 else None),
            key_phases=(k_ph if rank == 1 else None),
            query_bound_mask=(q_bm if rank == 1 else None),
            key_bound_mask=(k_bm if rank == 1 else None),
            find_enabled=(rank == 1),
            imprint3d_undertone=u, imprint3d_looseness=torch.tensor([0.5]),
            imprint3d_active_mask=torch.tensor([1.0]), imprint3d_token_cluster_map=clm,
            scene_blob_assign_mask=torch.ones((1, 7, 8), dtype=torch.bool),
            scene_blob_coop_scale=1.0, return_imprint3d_pred=True,
        )
        loss = v_pred.pow(2).mean() + 0.1 * p3d["depth_inv"].pow(2).mean()
        loss.backward()
        syncer.sync()
        if rank == 0:
            torch.save([p.grad.detach().clone() for p in trainable], out_path)
    finally:
        dist.destroy_process_group()


def test_2rank_gloo_fp32_grad_sync_exact_parity_with_unused_params():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _make_tiny_v2_bundle(root / "v2")
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()

        out_2r = str(root / "grads_2r.pt")
        mp.spawn(_gloo_parity_worker, args=(2, port, str(root / "v2"), out_2r), nprocs=2, join=True)
        grads_2r = torch.load(out_2r, map_location="cpu", weights_only=True)

        # Compare against 1-rank grad_accum=2 reference!
        dit, _, _, _ = up768.load_v2_dit_fp32(str(root / "v2"), torch.device("cpu"))
        trainable = [p for p in dit.parameters() if p.requires_grad]
        bank = PhaseKeyBank(num_keys=8, pairs=4, mode="simplex")
        dit.zero_grad(set_to_none=True)
        for r in (0, 1):
            g = torch.Generator().manual_seed(500 + r)
            x = torch.randn((1, 4, 8, 8), generator=g)
            c = torch.randn((1, 8, 2048), generator=g)
            cm = torch.ones((1, 8), dtype=torch.bool)
            u = torch.randn((1, 16, 8, 8), generator=g)
            clm = torch.ones((1, 4, 4), dtype=torch.long)
            x_tok, gh, gw = up768._patchify_4d(x, 2)
            q_ph = bank.lookup(torch.zeros((1, 16), dtype=torch.long))
            k_ph = bank.lookup(torch.zeros((1, 8), dtype=torch.long))
            q_bm = torch.ones((1, 16), dtype=torch.bool)
            k_bm = torch.ones((1, 8), dtype=torch.bool)
            v_pred, p3d, _ = dit.forward_with_imprint3d(
                x_tok, torch.tensor([0.5]), gh, gw, cond=c, cond_valid_mask=cm,
                query_phases=(q_ph if r == 1 else None),
                key_phases=(k_ph if r == 1 else None),
                query_bound_mask=(q_bm if r == 1 else None),
                key_bound_mask=(k_bm if r == 1 else None),
                find_enabled=(r == 1),
                imprint3d_undertone=u, imprint3d_looseness=torch.tensor([0.5]),
                imprint3d_active_mask=torch.tensor([1.0]), imprint3d_token_cluster_map=clm,
                scene_blob_assign_mask=torch.ones((1, 7, 8), dtype=torch.bool),
                scene_blob_coop_scale=1.0, return_imprint3d_pred=True,
            )
            ((v_pred.pow(2).mean() + 0.1 * p3d["depth_inv"].pow(2).mean()) * 0.5).backward()

        max_diff = max(
            float((g2 - (p.grad if p.grad is not None else torch.zeros_like(p))).abs().max().item())
            for g2, p in zip(grads_2r, trainable)
        )
        assert max_diff < 1e-5, f"2-rank FlatFp32GradSync mismatch vs 1-rank GA=2: {max_diff}"
