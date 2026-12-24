"""Unit tests for `triple_depth_rebalance_v2.py` (CPU-only)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

_SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts" / "core_v2_factory"
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import triple_depth_rebalance_v2 as r2


def test_sanitize_training_prompt_strips_trigger_cleanly():
    raw = "saturd4ym0rning, classic saturday morning cartoon of a cheerful dog driving a bus, , bold ink lines."
    out = r2.sanitize_training_prompt(raw)
    assert "saturd4ym0rning" not in out.lower()
    assert not out.startswith(",")
    assert ",," not in out
    assert "classic saturday morning cartoon" in out


def test_exact_cluster_nn1_and_v2_weights_damp_duplicates_and_lift_9_16():
    rng = np.random.default_rng(42)
    # Cluster 0: 10 near-identical duplicate vectors + Cluster 1: 10 diverse orthogonal-ish vectors
    base_vec = rng.standard_normal(32).astype(np.float32)
    dup_vecs = base_vec[None, :] + 0.01 * rng.standard_normal((10, 32)).astype(np.float32)
    div_vecs = rng.standard_normal((10, 32)).astype(np.float32)
    embs = np.vstack([dup_vecs, div_vecs])
    cids = np.array([0] * 10 + [1] * 10, dtype=np.int32)

    nn1 = r2.compute_exact_cluster_nn1(embs, cids)
    assert float(nn1[:10].mean()) > 0.99
    assert float(nn1[10:].mean()) < 0.70

    # Aspect skew: 18 rows of 4:3, 2 rows of 9:16
    aspects = ["4:3"] * 18 + ["9:16"] * 2
    base_w = np.ones(20, dtype=np.float32)
    is_real = np.array([False] * 10 + [True] * 10, dtype=bool)
    w2, diag = r2.compute_sample_weights_v2(
        base_weights=base_w,
        cluster_ids=cids,
        nn1_cos=nn1,
        aspect_buckets=aspects,
        is_real_photo=is_real,
        target_real_photo_share=0.56,
    )
    # Duplicates in cluster 0 get damped strictly below diverse rows in cluster 1
    assert float(w2[:10].mean()) < float(w2[10:].mean())
    # 9:16 gets lifted above its raw 10% share
    assert diag["aspect_balance"]["9:16"]["balanced_v2_pct"] > diag["aspect_balance"]["9:16"]["raw_pct"]
    # Real photo share locked to 56%
    assert abs(diag["real_photo_share_pct"]["balanced_v2"] - 56.0) < 0.5


def test_run_rebalance_v2_end_to_end_provenance(tmp_path: Path):
    b_dir = tmp_path / "bal_v1"
    b_dir.mkdir()
    td_pq = tmp_path / "all_417k_triple_depth.parquet"
    out_dir = tmp_path / "bal_v2"

    n = 12
    sids = [f"s_{i:02d}" for i in range(n)]
    splits = ["wave_c_z_cartoon_saturday"] * 6 + ["megalith_cc0_v3"] * 6
    prompts = ["saturd4ym0rning, classic cartoon cat"] * 6 + ["sunlit mountain landscape photo"] * 6
    aspects = ["4:3"] * 10 + ["9:16"] * 2

    pq.write_table(
        pa.table({"sample_id": sids, "split_name": splits, "prompt": prompts, "aspect_bucket": aspects}),
        b_dir / "corpus_text_columns.parquet",
    )
    pq.write_table(
        pa.table({
            "sample_id": sids,
            "cluster_id": pa.array([0] * 6 + [1] * 6, type=pa.int32()),
            "sample_weight": pa.array([1.0] * n, type=pa.float32()),
            "is_real_photo": pa.array([False] * 6 + [True] * 6, type=pa.bool_()),
        }),
        b_dir / "sample_weights.parquet",
    )
    rng = np.random.default_rng(7)
    embs = rng.standard_normal((n, 16)).astype(np.float16)
    np.save(b_dir / "minilm_l6_embeddings_fp16.npy", embs)

    # Permute triple-depth order intentionally to prove sample_id join handles reordering!
    rev = list(reversed(range(n)))
    pq.write_table(
        pa.table({
            "sample_id": [sids[i] for i in rev],
            "shard_path": ["data/x/shard_0000.parquet"] * n,
            "wf_quick": [True] * n,
            "wf_medium": [True] * n,
            "wf_deep": [True] * n,
            "has_optics_quick": [False] * n,
            "has_optics_medium": [False] * n,
            "has_optics_deep": [True] * n,
            "thoughts_quick": pa.array([2] * n, type=pa.int16()),
            "thoughts_medium": pa.array([4] * n, type=pa.int16()),
            "thoughts_deep": pa.array([9] * n, type=pa.int16()),
            "tokens_quick": pa.array([105] * n, type=pa.int16()),
            "tokens_medium": pa.array([195] * n, type=pa.int16()),
            "tokens_deep": pa.array([430] * n, type=pa.int16()),
        }),
        td_pq,
    )

    rep = r2.run_rebalance_v2(balancer_dir=b_dir, triple_depth_parquet=td_pq, out_dir=out_dir)
    assert rep["sanitizer_audit"]["rows_with_trigger_before"] == 6
    assert rep["sanitizer_audit"]["rows_with_trigger_after"] == 0
    assert rep["triple_depth_symmetry"]["optics_deep_pct"] == 100.0
    assert (out_dir / "sample_weights_v2.parquet").is_file()
    assert (out_dir / "sample_weights_v2_manifest.json").is_file()
    assert len(rep["provenance_manifest"]["ordered_sample_ids_sha256"]) == 64
