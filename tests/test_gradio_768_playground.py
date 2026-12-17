"""CPU-only, zero-network unit tests for `apps/gradio_768_playground.py`."""

from __future__ import annotations

import importlib
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import safetensors.torch as st
import torch
from PIL import Image

_EXP_ROOT = Path(__file__).resolve().parents[1]
_GF_SRC = _EXP_ROOT.parent / "geofractal" / "src"
for _p in (str(_GF_SRC), str(_EXP_ROOT / "src"), str(_EXP_ROOT / "apps")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from geofractal.model.unified_flow_dit import (  # noqa: E402
    CoreImprint3DConfig,
    PhaseKeyBank,
    SceneBlobBridgeConfig,
    UnifiedFlowDiT,
    UnifiedFlowDiTConfig,
    export_hf_automodel,
)
from lucia_flow_exp.imprint_3d.metrics_3d import coarsen_undertone_to_soft_blob  # noqa: E402
from lucia_flow_exp.upscale_768.corpus import ALL_BUCKETS  # noqa: E402

import gradio_768_playground as pg  # noqa: E402


# --------------------------------------------------------------------------- Helpers

def _make_tiny_v2_bundle(bundle_dir: Path, *, cond_dim: int = 64) -> UnifiedFlowDiT:
    """Build a tiny CPU-fast UnifiedFlowDiT bundle with CoreImprint3D + SceneBlobBridge + FIND."""
    torch.manual_seed(1234)
    cfg = UnifiedFlowDiTConfig(
        patch_dim=16,  # 4 latent channels * (2x2) patch
        hidden_dim=32,
        cond_dim=cond_dim,
        num_layers=2,
        num_heads=4,
        mlp_ratio=2.0,
        layer_modes=("chordal", "softmax"),
        find_layers=(1,),
        phase_pairs=4,
        init_find_gain=4.0,
        fast_sdpa=True,
        flow_shift=3.1,
    )
    dit = UnifiedFlowDiT(cfg)
    dit.attach_cond_bridge(bridge_dim=32, num_layers=1, num_heads=4, mlp_ratio=2.0)
    dit.attach_imprint3d(
        CoreImprint3DConfig(
            in_channels=16,
            inner_dim=16,
            patch_size=2,
            encoder_layers=1,
            with_subpredictor=True,
        ),
        dtype=torch.float32,
    )
    dit.attach_scene_blob_bridge(
        SceneBlobBridgeConfig(
            imprint3d_dim=16,
            scene_dim=cond_dim,
            attn_dim=16,
            num_heads=4,
            max_clusters=6,
        ),
        dtype=torch.float32,
    )
    # Give non-zero velocity weights so Euler vs Midpoint and CFG differences are measurable
    with torch.no_grad():
        dit.patch_out.weight.normal_(0.0, 0.05)
        dit.patch_out.bias.normal_(0.0, 0.01)
    export_hf_automodel(
        dit,
        bundle_dir,
        grid_size=4,
        patch_side=2,
        latent_channels=4,
        latent_patch_size=2,
        latent_mean=[0.0] * 128,
        latent_std=[1.0] * 128,
    )
    return dit


# --------------------------------------------------------------------------- 1. Checkpoint Spec Parsing & Local Loader

def test_parse_checkpoint_spec_all_formats():
    # HF repo::subpath (3k / 6k / 9k checkpoints in dedicated 768 model repo)
    sp_9k = pg.parse_checkpoint_spec(
        "AbstractPhil/unified-flow-dit-c007-768-scene-blob-v1::checkpoints/ckpt_step009000_phema_g8.safetensors"
    )
    assert sp_9k.kind == "hf_subpath"
    assert sp_9k.repo_id == "AbstractPhil/unified-flow-dit-c007-768-scene-blob-v1"
    assert sp_9k.filename == "checkpoints/ckpt_step009000_phema_g8.safetensors"
    assert sp_9k.config_source == pg.DEFAULT_OUT_MODEL_REPO

    # HF AutoModel repo ID
    sp_v1 = pg.parse_checkpoint_spec("AbstractPhil/unified-flow-dit-c007-768-scene-blob-v1")
    assert sp_v1.kind == "hf_repo"
    assert sp_v1.repo_id == "AbstractPhil/unified-flow-dit-c007-768-scene-blob-v1"
    assert sp_v1.config_source == "AbstractPhil/unified-flow-dit-c007-768-scene-blob-v1"
    assert sp_v1.filename == "model.safetensors"

    # Windows local path with drive letter (single colon MUST NOT trigger :: split)
    sp_win = pg.parse_checkpoint_spec(r"C:\models\ckpt_step003000_phema_g8.safetensors", base_repo="my/base")
    assert sp_win.kind == "local_safetensors"
    assert sp_win.config_source == "my/base"
    assert sp_win.filename == "ckpt_step003000_phema_g8.safetensors"

    # Local HF directory & local standalone vs sibling-config safetensors
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        bdir = root / "bundle"
        bdir.mkdir()
        (bdir / "config.json").write_text("{}", encoding="utf-8")
        (bdir / "model.safetensors").write_bytes(b"")

        sp_dir = pg.parse_checkpoint_spec(str(bdir))
        assert sp_dir.kind == "local_dir"
        assert sp_dir.config_source == str(bdir)

        sp_sib = pg.parse_checkpoint_spec(str(bdir / "model.safetensors"), base_repo="fallback/repo")
        assert sp_sib.kind == "local_safetensors"
        assert sp_sib.config_source == str(bdir)  # uses sibling config.json

        solo = root / "standalone.safetensors"
        solo.write_bytes(b"")
        sp_solo = pg.parse_checkpoint_spec(str(solo), base_repo="fallback/repo")
        assert sp_solo.kind == "local_safetensors"
        assert sp_solo.config_source == "fallback/repo"

    # Invalid repo::subpath must raise ValueError
    with pytest.raises(ValueError):
        pg.parse_checkpoint_spec("AbstractPhil/repo::")


def test_local_bundle_and_raw_safetensors_hot_swap_fp32():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        bundle_dir = root / "tiny_bundle"
        src_dit = _make_tiny_v2_bundle(bundle_dir, cond_dim=64)

        # Save a standalone raw checkpoint with `model.` prefix (exact training checkpoint format!)
        raw_ckpt = root / "ckpt_step003000_phema_g8.safetensors"
        st.save_file(
            {("model." + k): (v.detach().cpu().contiguous() * 0.5) for k, v in src_dit.state_dict().items()},
            str(raw_ckpt),
        )

        mgr = pg.ModelManager(device=torch.device("cpu"), low_vram=True, base_repo=str(bundle_dir))
        assert "Not loaded yet" in mgr.status_markdown()

        # Load local HF directory
        status1 = mgr.load_checkpoint(str(bundle_dir), base_repo=str(bundle_dir), label="Tiny Bundle")
        assert mgr.dit is not None
        assert "Tiny Bundle" in status1
        assert "CoreImprint3D" in status1
        assert "SceneBlobBridge" in status1
        assert mgr.dit.patch_out.weight.dtype == torch.float32
        w1_norm = float(mgr.dit.patch_out.weight.norm().item())

        # Hot-swap to raw standalone `.safetensors` using bundle_dir as base_repo config source
        status2 = mgr.load_checkpoint(str(raw_ckpt), base_repo=str(bundle_dir), label="Step 3k Raw")
        assert mgr.dit is not None
        assert "Step 3k Raw" in status2
        assert mgr.dit.patch_out.weight.dtype == torch.float32
        w2_norm = float(mgr.dit.patch_out.weight.norm().item())
        assert abs(w2_norm - 0.5 * w1_norm) < 1e-5


# --------------------------------------------------------------------------- 2. Resolution, Auto-Shift & ODE Sampler

def test_resolution_presets_and_auto_shift_rules():
    # Every trained bucket in ALL_BUCKETS must appear in RESOLUTION_PRESETS
    preset_wh = {wh for wh in pg.RESOLUTION_PRESETS.values() if wh is not None}
    for spec in ALL_BUCKETS.values():
        assert (spec.width, spec.height) in preset_wh
        expected_shift = 3.1 if (spec.width * spec.height >= 500_000) else 2.5
        assert pg.resolve_flow_shift(spec.width, spec.height, shift=1.7, auto_shift=True) == expected_shift
        assert pg.resolve_flow_shift(spec.width, spec.height, shift=1.7, auto_shift=False) == pytest.approx(1.7)
        assert expected_shift == pytest.approx(spec.flow_shift)

    # Custom snapping rounds to multiples of 16 and clamps to [256, 1024]
    assert pg.snap_resolution(775, 633) == (768, 640)
    assert pg.snap_resolution(100, 2000) == (256, 1024)
    assert pg.resolve_resolution_from_preset("896x640 (7:5)", 512, 512) == (896, 640)
    assert pg.resolve_resolution_from_preset("Custom", 700, 500) == (704, 496)


def test_euler_vs_midpoint_cfg_chunking_and_find_gain_restore():
    with tempfile.TemporaryDirectory() as td:
        bundle_dir = Path(td) / "tiny"
        _make_tiny_v2_bundle(bundle_dir, cond_dim=64)
        dit, _, _, meta = pg.load_dit_from_spec(str(bundle_dir), torch.device("cpu"))
        bank = PhaseKeyBank(num_keys=8, pairs=int(dit.config.phase_pairs), mode="simplex")

        B, L = 2, 12
        g = torch.Generator().manual_seed(99)
        cond = torch.randn((B, L, 64), generator=g)
        cmask = torch.ones((B, L), dtype=torch.bool)
        owner = torch.zeros((B, L), dtype=torch.long)
        owner[:, 2:5] = 1
        owner[:, 6:9] = 2
        uncond = torch.zeros((1, 8, 64))
        umask = torch.tensor([[True] + [False] * 7], dtype=torch.bool)

        # Rectangular latent grid (lat_h=8, lat_w=12 -> gh=4, gw=6)
        u_in = torch.randn((1, 16, 8, 12), generator=g)
        cm_in = torch.zeros((1, 4, 6), dtype=torch.long)
        cm_in[:, :2, :3] = 1
        cm_in[:, 2:, 3:] = 2

        orig_gains = [b.find_attn.find_gain.detach().clone() for b in dit.blocks if b.find_attn is not None]
        ticks = []

        z_mid = pg.sample_unified_flow_dit(
            dit, bank, cond, cmask, owner, uncond, umask,
            lat_h=8, lat_w=12, undertone=u_in, cluster_map=cm_in,
            looseness=0.72, imprint3d_scale=1.0, coop_scale=1.0,
            find_enabled=True, find_gain_override=6.5,
            steps=3, sampler="midpoint", enable_cfg=True, cfg_scale=5.0,
            shift=3.1, seeds=[42, 43], autocast_dtype="fp32",
            patch_size=meta["latent_patch_size"],
            progress_cb=lambda k, tot: ticks.append((k, tot)),
        )
        assert z_mid.shape == (2, 4, 8, 12)
        assert torch.isfinite(z_mid).all()
        assert ticks == [(1, 3), (2, 3), (3, 3)]

        # Native checkpoint find_gain MUST be restored bit-exact after temporary override!
        restored_gains = [b.find_attn.find_gain.detach().clone() for b in dit.blocks if b.find_attn is not None]
        for og, rg in zip(orig_gains, restored_gains):
            assert torch.equal(og, rg)

        # Chunked batch_size=1 MUST match unchunked batch_size=2 for identical seeds!
        z_mid_chunked = pg.sample_unified_flow_dit(
            dit, bank, cond, cmask, owner, uncond, umask,
            lat_h=8, lat_w=12, undertone=u_in, cluster_map=cm_in,
            looseness=0.72, imprint3d_scale=1.0, coop_scale=1.0,
            find_enabled=True, find_gain_override=6.5,
            steps=3, sampler="midpoint", enable_cfg=True, cfg_scale=5.0,
            shift=3.1, seeds=[42, 43], batch_size=1, autocast_dtype="fp32",
            patch_size=meta["latent_patch_size"],
        )
        assert float((z_mid - z_mid_chunked).abs().max().item()) < 1e-5

        # Euler sampler produces finite output distinct from 2nd-order Midpoint
        z_euler = pg.sample_unified_flow_dit(
            dit, bank, cond, cmask, owner, uncond, umask,
            lat_h=8, lat_w=12, undertone=u_in, cluster_map=cm_in,
            looseness=0.72, imprint3d_scale=1.0, coop_scale=1.0,
            find_enabled=True, find_gain_override=-1.0,
            steps=3, sampler="euler", enable_cfg=True, cfg_scale=5.0,
            shift=3.1, seeds=[42, 43], autocast_dtype="fp32",
            patch_size=meta["latent_patch_size"],
        )
        assert z_euler.shape == (2, 4, 8, 12) and torch.isfinite(z_euler).all()
        assert float((z_euler - z_mid).abs().max().item()) > 1e-5

        # CFG OFF skips uncond and differs from CFG=5.0
        z_nocfg = pg.sample_unified_flow_dit(
            dit, bank, cond, cmask, owner, uncond, umask,
            lat_h=8, lat_w=12, undertone=u_in, cluster_map=cm_in,
            looseness=0.72, imprint3d_scale=1.0, coop_scale=1.0,
            find_enabled=True, find_gain_override=-1.0,
            steps=3, sampler="euler", enable_cfg=False, cfg_scale=5.0,
            shift=3.1, seeds=[42, 43], autocast_dtype="fp32",
            patch_size=meta["latent_patch_size"],
        )
        assert torch.isfinite(z_nocfg).all()
        assert float((z_nocfg - z_euler).abs().max().item()) > 1e-5


# --------------------------------------------------------------------------- 3. 3D Blob Clay Preview & Causal Swap

def test_3d_blob_clay_preview_depth_alignment_and_causal_swap():
    # Deliberately make Blob 2 CLOSER (depth=0.82) than Blob 1 (depth=0.52) to verify depth-rank alignment!
    blobs = [
        pg.BlobSpec(True, "glossy red apple", "ellipsoid", -0.44, 0.08, 0.28, 0.30, 0.52, 0.14, 0.0),
        pg.BlobSpec(True, "ornate vintage brass teapot", "box", 0.44, 0.08, 0.28, 0.30, 0.82, 0.14, 0.0),
        pg.BlobSpec(False, "unused mug", "capsule", 0.0, -0.2, 0.2, 0.2, 0.55, 0.12, 0.0),
    ]
    bundle, prompt, spans, blob_labels = pg.build_blob_scene_bundle(
        blobs, width=896, height=640, optics_text=pg.DEFAULT_OPTICS_TEXT
    )
    assert bundle.undertone.shape == (16, 80, 112)
    assert bundle.token_cluster_map.shape == (40, 56)
    assert len(blob_labels) == 2
    # Cluster #1 MUST be the nearer brass teapot, cluster #2 MUST be the farther apple!
    assert blob_labels[0] == (1, "ornate vintage brass teapot")
    assert blob_labels[1] == (2, "glossy red apple")
    assert "left" not in prompt.lower() and "right" not in prompt.lower()

    # Span character ranges match exact object phrases
    by_cid = {cid: prompt[c0:c1] for cid, c0, c1 in spans}
    assert "brass teapot" in by_cid[1]
    assert "red apple" in by_cid[2]

    # Live 3D clay + cluster preview renders cleanly with preserved landscape aspect ratio
    clay_im = pg.clay_and_clusters_to_pil(bundle, blob_labels=blob_labels, max_side=448)
    assert isinstance(clay_im, Image.Image) and clay_im.mode == "RGB"
    assert clay_im.width == 448 and clay_im.height < clay_im.width

    # Level-1 blurred undertone (channel 15 zeroed) also renders cleanly via fallback shading
    u_soft = coarsen_undertone_to_soft_blob(bundle.undertone, sigma=2.5)
    soft_bundle = pg.BlobUndertoneBundle(
        undertone=u_soft,
        cluster_map=bundle.cluster_map,
        token_cluster_map=bundle.token_cluster_map,
        surviving_clusters=bundle.surviving_clusters,
        pruned_object_ids=bundle.pruned_object_ids,
    )
    soft_im = pg.clay_and_clusters_to_pil(soft_bundle, max_side=256)
    assert isinstance(soft_im, Image.Image) and np.asarray(soft_im).std() > 1.0

    # Synthetic whitespace tokenizer offsets -> verify BIT-IDENTICAL A|B vs B|A swapper & FIND phases
    offsets = []
    pos = 0
    for word in prompt.split(" "):
        offsets.append((pos, pos + len(word)))
        pos += len(word) + 1
    valid_mask = [True] * len(offsets)
    own_ab = pg.align_spans_to_offsets(offsets, valid_mask, spans).unsqueeze(0)
    own_ba = pg.swap_token_owners(own_ab, 1, 2)

    assert int((own_ab == 1).sum()) > 0 and int((own_ab == 2).sum()) > 0
    assert torch.equal(own_ab == 1, own_ba == 2)
    assert torch.equal(own_ab == 2, own_ba == 1)
    assert torch.equal(own_ab == 0, own_ba == 0)

    # Check causal bridge assign mask isolation & simplex FIND phases
    bank = PhaseKeyBank(num_keys=8, pairs=4, mode="simplex")
    cm_b = bundle.token_cluster_map.unsqueeze(0)
    cmask_b = torch.ones_like(own_ab, dtype=torch.bool)
    assign_ab, q_ph, k_ph_ab, q_bm, k_bm_ab = pg.build_assign_and_find_phases(cm_b, own_ab, cmask_b, bank)
    assign_ba, _, k_ph_ba, _, k_bm_ba = pg.build_assign_and_find_phases(cm_b, own_ba, cmask_b, bank)

    assert assign_ab.shape == (1, pg.MAX_CLUSTERS + 1, own_ab.shape[1])
    # Slot 1 in A|B strictly masks OFF slot 2's tokens, keeps slot 1 + global tokens, and swaps cleanly in B|A!
    assert not bool((assign_ab[0, 1] & (own_ab[0] == 2)).any())
    assert bool(assign_ab[0, 1][own_ab[0] == 1].all())
    assert bool(assign_ab[0, 1][own_ab[0] == 0].all())
    assert bool(assign_ab[0, 0][own_ab[0] == 0].all())
    assert not bool(assign_ab[0, 0][own_ab[0] > 0].any())
    assert torch.equal(assign_ab[:, 1], assign_ba[:, 2])
    assert torch.equal(assign_ab[:, 2], assign_ba[:, 1])
    assert torch.equal(k_bm_ab, k_bm_ba)
    assert not torch.equal(k_ph_ab, k_ph_ba)


# --------------------------------------------------------------------------- 4. Blind RGB 3D Spine & Visualizations

def test_blind_3d_spine_and_visualization_helpers():
    with tempfile.TemporaryDirectory() as td:
        bundle_dir = Path(td) / "tiny"
        _make_tiny_v2_bundle(bundle_dir, cond_dim=64)
        dit, _, _, meta = pg.load_dit_from_spec(str(bundle_dir), torch.device("cpu"))

        z_norm = torch.randn((1, 4, 8, 10), dtype=torch.float32)
        uncond = torch.zeros((1, 6, 64), dtype=torch.float32)
        umask = torch.tensor([[True, False, False, False, False, False]], dtype=torch.bool)

        pred = pg.predict_blind_3d_spine(
            dit, z_norm, uncond, umask, t_probe=0.10, autocast_dtype="fp32", patch_size=meta["latent_patch_size"]
        )
        assert pred["depth_inv"].shape == (1, 1, 8, 10)
        assert pred["normals_cam"].shape == (1, 3, 8, 10)
        assert pred["fg_mask_prob"].shape == (1, 1, 8, 10)
        assert float(pred["depth_inv"].min()) >= 0.0 and float(pred["depth_inv"].max()) <= 1.0
        assert float(pred["fg_mask_prob"].min()) >= 0.0 and float(pred["fg_mask_prob"].max()) <= 1.0

        # Check PIL conversion helpers & target resize
        d_im = pg.depth_to_pil(pred["depth_inv"][0, 0], target_size=(160, 128))
        n_im = pg.normals_to_pil(pred["normals_cam"][0], target_size=(160, 128))
        m_im = pg.mask_to_pil(pred["fg_mask_prob"][0, 0], target_size=(160, 128))
        for im in (d_im, n_im, m_im):
            assert isinstance(im, Image.Image) and im.mode == "RGB" and im.size == (160, 128)

        # Verify exact normal mapping `0.5 * (n + 1)` on canonical normal (0, 0, +1) -> ~(128, 128, 255)
        n_const = torch.zeros((3, 4, 4), dtype=torch.float32)
        n_const[2] = 1.0
        arr_n = np.asarray(pg.normals_to_pil(n_const))
        assert abs(int(arr_n[0, 0, 0]) - 128) <= 1
        assert abs(int(arr_n[0, 0, 1]) - 128) <= 1
        assert int(arr_n[0, 0, 2]) == 255


# --------------------------------------------------------------------------- 5. CLI & Gradio Build Verification

def test_cli_args_and_compat_helpers():
    ns_def = pg.parse_args([])
    assert ns_def.host == "127.0.0.1"
    assert ns_def.port == 7860
    assert ns_def.share is False
    assert ns_def.no_low_vram is False
    assert ns_def.preload is False
    assert ns_def.base_repo == pg.DEFAULT_OUT_MODEL_REPO

    ns_custom = pg.parse_args([
        "--ckpt", "local.safetensors",
        "--base-repo", "my/base",
        "--host", "0.0.0.0",
        "--port", "8899",
        "--share",
        "--no-low-vram",
        "--preload",
    ])
    assert ns_custom.ckpt == "local.safetensors"
    assert ns_custom.base_repo == "my/base"
    assert ns_custom.host == "0.0.0.0"
    assert ns_custom.port == 8899
    assert ns_custom.share is True
    assert ns_custom.no_low_vram is True
    assert ns_custom.preload is True

    # Verify `_safe_kwargs` filters unknown kwargs cleanly
    def _dummy_fn(a: int, b: str = "x"):
        return a, b

    filtered = pg._safe_kwargs(_dummy_fn, {"a": 1, "b": "y", "removed_kwarg": True})
    assert filtered == {"a": 1, "b": "y"}

    # Verify helpful ImportError when gradio is absent
    if pg.gr is None:
        with pytest.raises(ImportError, match="gradio"):
            pg.build_app()


def test_build_app_full_wiring_with_gradio_5_and_6_stubs(monkeypatch):
    """Execute 100% of `build_app()` and verify all 4 tabs, event arities, and Gradio 5.x vs 6.x Blocks/launch kwargs."""
    import inspect
    import types

    for version_str in ("5.20.0", "6.0.0"):
        events = []
        tabs = []
        blocks_init_kwargs = {}
        launch_call_kwargs = {}

        class _StubWidget:
            def __init__(self, kind, *args, **kwargs):
                self.kind = kind
                self.args = args
                self.kwargs = kwargs

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def _bind(self, ev_type, fn, inputs=None, outputs=None):
                in_list = list(inputs or [])
                out_list = list(outputs or [])
                sig = inspect.signature(fn)
                params = list(sig.parameters.values())
                has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
                pos_params = [
                    p for p in params
                    if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                    and p.name != "progress"
                ]
                if not has_varargs:
                    assert len(in_list) == len(pos_params), (
                        f"Arity mismatch on {ev_type} -> {fn.__name__}: passed {len(in_list)} inputs, expected {len(pos_params)}"
                    )
                events.append((ev_type, fn, in_list, out_list))

            def click(self, fn, inputs=None, outputs=None):
                self._bind("click", fn, inputs, outputs)

            def change(self, fn, inputs=None, outputs=None):
                self._bind("change", fn, inputs, outputs)

        if version_str.startswith("6."):
            class _StubBlocks(_StubWidget):
                def __init__(self, title=None):
                    super().__init__("Blocks", title=title)
                    blocks_init_kwargs["title"] = title

                def launch(self, server_name=None, server_port=None, share=False, theme=None, css=None):
                    launch_call_kwargs.update(
                        server_name=server_name, server_port=server_port, share=share, theme=theme, css=css
                    )
        else:
            class _StubBlocks(_StubWidget):
                def __init__(self, title=None, theme=None, css=None):
                    super().__init__("Blocks", title=title, theme=theme, css=css)
                    blocks_init_kwargs.update(title=title, theme=theme, css=css)

                def launch(self, server_name=None, server_port=None, share=False):
                    launch_call_kwargs.update(server_name=server_name, server_port=server_port, share=share)

        class _StubThemes:
            @staticmethod
            def Soft(**kw):
                return ("SoftTheme", kw)

        stub_gr = types.SimpleNamespace(
            __version__=version_str,
            Blocks=_StubBlocks,
            themes=_StubThemes,
            Error=RuntimeError,
            Progress=lambda **kw: None,
            Markdown=lambda *a, **kw: _StubWidget("Markdown", *a, **kw),
            Group=lambda *a, **kw: _StubWidget("Group", *a, **kw),
            Row=lambda *a, **kw: _StubWidget("Row", *a, **kw),
            Column=lambda *a, **kw: _StubWidget("Column", *a, **kw),
            Tabs=lambda *a, **kw: _StubWidget("Tabs", *a, **kw),
            Tab=lambda label, *a, **kw: (tabs.append(label) or _StubWidget("Tab", label, *a, **kw)),
            Accordion=lambda *a, **kw: _StubWidget("Accordion", *a, **kw),
            Dropdown=lambda *a, **kw: _StubWidget("Dropdown", *a, **kw),
            Textbox=lambda *a, **kw: _StubWidget("Textbox", *a, **kw),
            Button=lambda *a, **kw: _StubWidget("Button", *a, **kw),
            Checkbox=lambda *a, **kw: _StubWidget("Checkbox", *a, **kw),
            Slider=lambda *a, **kw: _StubWidget("Slider", *a, **kw),
            Radio=lambda *a, **kw: _StubWidget("Radio", *a, **kw),
            Number=lambda *a, **kw: _StubWidget("Number", *a, **kw),
            Gallery=lambda *a, **kw: _StubWidget("Gallery", *a, **kw),
            Image=lambda *a, **kw: _StubWidget("Image", *a, **kw),
            State=lambda *a, **kw: _StubWidget("State", *a, **kw),
        )
        monkeypatch.setattr(pg, "gr", stub_gr)

        mgr = pg.ModelManager(device=torch.device("cpu"), low_vram=True)
        app = pg.build_app(mgr)
        assert isinstance(app, _StubBlocks)
        assert len(tabs) == 4
        assert len(events) >= 35

        pg._launch_blocks(app, host="127.0.0.1", port=7860, share=False)
        if version_str.startswith("6."):
            assert "theme" not in blocks_init_kwargs and "css" not in blocks_init_kwargs
            assert launch_call_kwargs["theme"] is not None and launch_call_kwargs["css"] is not None
        else:
            assert blocks_init_kwargs["theme"] is not None and blocks_init_kwargs["css"] is not None
            assert "theme" not in launch_call_kwargs

        # Execute Tab 2 live preview callback directly through the bound event handler!
        prev_ev = next(e for e in events if e[0] == "click" and e[1].__name__ == "preview_3d_blobs")
        prev_fn, prev_in = prev_ev[1], prev_ev[2]
        prev_vals = [w.kwargs.get("value") for w in prev_in]
        prev_im, prev_meta = prev_fn(*prev_vals)
        assert isinstance(prev_im, Image.Image) and "Prompt:" in prev_meta


def test_layered_3d_composer_blind_spine_and_state_roundtrip():
    import json

    d_map = torch.linspace(0.2, 0.9, 32 * 32).reshape(32, 32)
    n_map = torch.randn(3, 32, 32)
    n_map = n_map / n_map.norm(dim=0, keepdim=True).clamp_min(1e-6)
    fg_map = (d_map > 0.5).float()

    bundle = pg.undertone_from_blind_3d_spine(d_map, n_map, fg_map, out_h=32, out_w=32, patch_size=2)
    assert bundle.undertone.shape == (16, 32, 32)
    assert len(bundle.surviving_clusters) >= 1

    # Ignoring all 6 layers yields exact zeros
    u_zero = pg.compose_layered_undertone(
        bundle.undertone,
        pg.Layer3DConfig(use_depth=False, use_normals=False, use_masks=False, use_edges=False, use_clusters=False, use_clay=False),
        seed=42,
    )
    assert float(u_zero.abs().max().item()) == 0.0

    # Clay OFF zeroes ONLY channel 15 cleanly
    u_noclay = pg.compose_layered_undertone(bundle.undertone, pg.Layer3DConfig(use_clay=False), seed=42)
    assert float(u_noclay[15].abs().max().item()) == 0.0
    assert float((u_noclay[:15] - bundle.undertone[:15]).abs().max().item()) == 0.0

    # Seeded noise capacity preserves unit normals and determinism
    cfg_n = pg.Layer3DConfig(noise_depth=0.25, noise_normals=0.35, noise_masks=0.2, noise_edges=0.2, noise_clusters=0.2, use_clay=True, noise_clay=0.3)
    u1 = pg.compose_layered_undertone(bundle.undertone, cfg_n, seed=101)
    u2 = pg.compose_layered_undertone(bundle.undertone, cfg_n, seed=101)
    u3 = pg.compose_layered_undertone(bundle.undertone, cfg_n, seed=202)
    assert float((u1 - u2).abs().max().item()) == 0.0
    assert float((u1 - u3).abs().max().item()) > 0.05
    assert float((u1[1:4].norm(dim=0) - 1.0).abs().max().item()) < 1e-5

    # Compact JSON-safe spine state roundtrip
    st_obj = pg.pack_spine_state(d_map, n_map, fg_map, width=256, height=256, t_probe=0.10, img_digest="deadbeef", ckpt_spec="step6k")
    d2, n2, fg2 = pg.unpack_spine_state(json.loads(json.dumps(st_obj)))
    assert float((d2 - d_map).abs().max().item()) < 2e-3
    assert float((n2 - n_map).abs().max().item()) < 2e-3
    assert float((fg2 - fg_map).abs().max().item()) < 2e-3


def test_toggleable_lora_hooks_bit_exact_and_scenedoc_imprint3d_guard():
    import torch.nn as nn
    from geofractal.model.unified_flow_dit.lucia_scene import LuciaSceneDocumentEncoderConfig

    class _Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(16, 24, bias=False)

        def forward(self, x):
            return self.proj(x)

    net = _Tiny().eval()
    x = torch.randn(2, 5, 16)
    y_base = net(x).detach().clone()
    A, B = torch.randn(4, 16) * 0.1, torch.randn(24, 4) * 0.1
    flag = {"enabled": True}
    att, exp = pg.attach_toggleable_lora_hooks(
        net,
        {"base_model.model.proj.lora_A.weight": A, "base_model.model.proj.lora_B.weight": B},
        scale=2.0,
        state_dict_flag=flag,
    )
    assert (att, exp) == (1, 1)
    y_lora = net(x)
    assert float((y_lora - (y_base + torch.nn.functional.linear(x, 2.0 * (B @ A)))).abs().max().item()) < 1e-5
    flag["enabled"] = False
    assert float((net(x) - y_base).abs().max().item()) == 0.0
    flag["enabled"] = True
    assert float((net(x) - y_lora).abs().max().item()) == 0.0

    # Simultaneous SceneDoc (32d) + CoreImprint3D + CondBridge.scene_fusers + SceneBlobBridge (64d cond_dim)
    cfg = UnifiedFlowDiTConfig(patch_dim=16, hidden_dim=32, cond_dim=64, num_layers=4, num_heads=4, find_layers=(1, 3), phase_pairs=4)
    dit = UnifiedFlowDiT(cfg)
    dit.attach_scene_encoder(LuciaSceneDocumentEncoderConfig(input_dim=64, scene_dim=32, num_layers=1, num_heads=4), layer_indices=[1, 3])
    dit.attach_cond_bridge(bridge_dim=32, num_layers=1, num_heads=4, scene_fusion_dim=32)
    dit.attach_imprint3d(CoreImprint3DConfig(in_channels=16, inner_dim=16, patch_size=2, encoder_layers=1), dtype=torch.float32)
    dit.attach_scene_blob_bridge(SceneBlobBridgeConfig(imprint3d_dim=16, scene_dim=64, num_heads=4, max_clusters=6, attn_dim=16), dtype=torch.float32)
    dit.eval()
    pb = PhaseKeyBank(num_keys=8, pairs=4, mode="simplex")

    cond = torch.randn(1, 10, 64)
    cmask = torch.ones(1, 10, dtype=torch.bool)
    uncond = torch.randn(1, 10, 64)
    umask = torch.ones(1, 10, dtype=torch.bool)
    sc_b = {
        "section_embs": torch.randn(1, 4, 64),
        "role_ids": torch.tensor([[0, 1, 2, 5]]),
        "facet_ids": torch.tensor([[0, 0, 1, 1]]),
        "prov_ids": torch.tensor([[0, 0, 0, 0]]),
        "valid_mask": torch.ones(1, 4, dtype=torch.bool),
    }
    z = pg.sample_unified_flow_dit(
        dit, pb, cond, cmask, None, uncond, umask,
        lat_h=8, lat_w=8, undertone=torch.randn(1, 16, 8, 8), cluster_map=torch.ones(1, 4, 4, dtype=torch.long),
        imprint3d_scale=1.0, coop_scale=1.0, scene_bundle=sc_b, scene_scale=1.0, cond_bridge_scale=1.0,
        steps=2, sampler="euler", enable_cfg=True, cfg_scale=3.0, seed=7,
    )
    assert z.shape == (1, 4, 8, 8) and torch.isfinite(z).all()


def test_booru_hygiene_fused_context_and_step9k_v3_defaults():
    assert pg.DEFAULT_PRESET_NAME == "768px Upscale — Step 9,000 (pHEMA g=8)"
    assert pg.DEFAULT_OUT_MODEL_REPO in pg.DEFAULT_CHECKPOINT_SPEC
    assert "lucia-diffusion-flow-loras" not in pg.DEFAULT_CHECKPOINT_SPEC
    assert pg.DEFAULT_RESOLUTION_PRESET == "896x640 (7:5)"
    assert pg.Layer3DConfig().use_clay is True
    assert pg.snap_resolution(None, "") == (896, 640)
    assert pg.snap_resolution(7, 7688) == (256, 1024)
    assert pg.booru_keep("red_dress", 0.15, floor=0.4, keep_clothes=True) is True
    assert pg.booru_keep("blurry_noise", 0.15, floor=0.4, keep_clothes=True) is False
    assert pg.merge_helper_tags("", ["1girl", "solo", "red_apple", "oak_table", "^_^"]) == ["red apple", "oak table", "^_^"]
    fused = pg.format_fused_context("A red apple on wood.", "red apple, oak table")
    assert pg.parse_fused_context(fused) == ("A red apple on wood.", "red apple, oak table")
    doc = pg.parse_lucia_document("see: glossy red apple\ncaption: A red apple on oak.\nprompt: photograph, red apple, oak")
    assert "A red apple on oak." in pg.extract_diffusion_prompt_from_doc(doc)


def test_gradio_build_app_instantiation():
    gr_mod = pytest.importorskip("gradio", reason="gradio is not installed in this VM; live gr.Blocks check skipped cleanly")
    mgr = pg.ModelManager(device=torch.device("cpu"), low_vram=True)
    app = pg.build_app(mgr)
    assert isinstance(app, gr_mod.Blocks)
