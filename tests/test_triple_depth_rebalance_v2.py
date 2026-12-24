"""Unit tests for `triple_depth_rebalance_v2.py` (CPU-only, including all bmo preflight gates)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

_SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts" / "core_v2_factory"
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import triple_depth_rebalance_v2 as r2


def _make_synthetic_bundle(
    tmp_path: Path,
    *,
    embs: np.ndarray,
    sids: list[str],
    splits: list[str],
    prompts: list[str],
    aspects: list[str],
    cids: np.ndarray,
    v1_weights: np.ndarray,
    v1_order: list[int] | None = None,
    td_order: list[int] | None = None,
    extra_td_rows: int = 0,
    dup_td_row: bool = False,
    dup_corp_row: bool = False,
    write_prov: bool = True,
    include_cos_to_centroid: bool = True,
) -> tuple[Path, Path, Path]:
    b_dir = tmp_path / "bal_v1"
    b_dir.mkdir(parents=True, exist_ok=True)
    td_pq = tmp_path / "all_417k_triple_depth.parquet"
    out_dir = tmp_path / "bal_v2"

    n = len(sids)
    c_sids = list(sids)
    c_splits = list(splits)
    c_prompts = list(prompts)
    c_aspects = list(aspects)
    if dup_corp_row:
        c_sids[-1] = c_sids[0]

    pq.write_table(
        pa.table({
            "sample_id": c_sids,
            "split_name": c_splits,
            "prompt": c_prompts,
            "aspect_bucket": c_aspects,
        }),
        b_dir / "corpus_text_columns.parquet",
    )

    # Compute exact cos_to_centroid matching columnar_prompt_load_balancer.py
    x = embs.astype(np.float32)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
    k = int(cids.max()) + 1
    cents = np.zeros((k, x.shape[1]), dtype=np.float32)
    for c in np.unique(cids):
        m = cids == c
        mu = x[m].sum(axis=0)
        cents[c] = mu / max(float(np.linalg.norm(mu)), 1e-6)
    cos_cent = np.sum(x * cents[cids], axis=1).astype(np.float32)

    ord_v1 = list(range(n)) if v1_order is None else list(v1_order)
    sw1_cols = {
        "sample_id": [sids[i] for i in ord_v1],
        "split_name": [splits[i] for i in ord_v1],
        "cluster_id": pa.array([int(cids[i]) for i in ord_v1], type=pa.int32()),
        "weight_balanced": pa.array([float(v1_weights[i]) for i in ord_v1], type=pa.float32()),
        "weight_sys": pa.array([1.0] * n, type=pa.float32()),
    }
    if include_cos_to_centroid:
        sw1_cols["cos_to_centroid"] = pa.array([float(cos_cent[i]) for i in ord_v1], type=pa.float32())
    pq.write_table(pa.table(sw1_cols), b_dir / "sample_weights.parquet")

    emb_path = b_dir / "minilm_l6_embeddings_fp16.npy"
    np.save(emb_path, embs.astype(np.float16))
    if write_prov:
        r2.write_embedding_provenance(
            emb_path,
            sids,
            prompts,
            shape=embs.shape,
            dtype="float16",
        )

    ord_td = list(range(n)) if td_order is None else list(td_order)
    td_sids = [sids[i] for i in ord_td]
    td_splits = [splits[i] for i in ord_td]
    if dup_td_row:
        td_sids.append(sids[0])
        td_splits.append(splits[0])
    for ex in range(extra_td_rows):
        td_sids.append(f"extra_unmatched_{ex}")
        td_splits.append("megalith_cc0_v3")
    m_td = len(td_sids)
    pq.write_table(
        pa.table({
            "sample_id": td_sids,
            "split_name": td_splits,
            "shard_path": ["data/x/shard_0000.parquet"] * m_td,
            "wf_quick": [True] * m_td,
            "wf_medium": [True] * m_td,
            "wf_deep": [True] * m_td,
            "has_optics_quick": [False] * m_td,
            "has_optics_medium": [False] * m_td,
            "has_optics_deep": [True] * m_td,
            "thoughts_quick": pa.array([2] * m_td, type=pa.int16()),
            "thoughts_medium": pa.array([4] * m_td, type=pa.int16()),
            "thoughts_deep": pa.array([9] * m_td, type=pa.int16()),
            "tokens_quick": pa.array([105] * m_td, type=pa.int16()),
            "tokens_medium": pa.array([195] * m_td, type=pa.int16()),
            "tokens_deep": pa.array([430] * m_td, type=pa.int16()),
        }),
        td_pq,
    )
    return b_dir, td_pq, out_dir


def test_sanitize_training_prompt_strips_trigger_cleanly():
    raw = "saturd4ym0rning, classic saturday morning cartoon of a cheerful dog driving a bus, , bold ink lines."
    out = r2.sanitize_training_prompt(raw)
    assert "saturd4ym0rning" not in out.lower()
    assert not out.startswith(",")
    assert ",," not in out
    assert "classic saturday morning cartoon" in out


def test_exact_cluster_nn1_and_v2_weights_damp_duplicates_and_lift_9_16():
    rng = np.random.default_rng(42)
    base_vec = rng.standard_normal(32).astype(np.float32)
    dup_vecs = base_vec[None, :] + 0.01 * rng.standard_normal((10, 32)).astype(np.float32)
    div_vecs = rng.standard_normal((10, 32)).astype(np.float32)
    embs = np.vstack([dup_vecs, div_vecs])
    cids = np.array([0] * 10 + [1] * 10, dtype=np.int32)

    nn1 = r2.compute_exact_cluster_nn1(embs, cids)
    assert float(nn1[:10].mean()) > 0.99
    assert float(nn1[10:].mean()) < 0.70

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
    assert float(w2[:10].mean()) < float(w2[10:].mean())
    assert diag["aspect_balance"]["9:16"]["balanced_v2_pct"] > diag["aspect_balance"]["9:16"]["raw_train_pct"]
    assert abs(diag["real_photo_share_pct"]["balanced_v2_train"] - 56.0) < 0.5


def test_reversed_v1_table_with_unequal_weights_joins_identically_by_id(tmp_path: Path):
    """bmo gate: reversing v1 IDs with unequal weights must yield bit-exact same weights per sample_id."""
    rng = np.random.default_rng(11)
    n = 12
    sids = [f"s_{i:02d}" for i in range(n)]
    splits = ["wave_c_z_cartoon_saturday"] * 6 + ["megalith_cc0_v3"] * 6
    prompts = [f"saturd4ym0rning, classic cartoon scene number {i}" for i in range(6)] + [
        f"sunlit alpine mountain photograph number {i}" for i in range(6)
    ]
    aspects = ["4:3"] * 10 + ["9:16"] * 2
    cids = np.array([0] * 6 + [1] * 6, dtype=np.int32)
    embs = rng.standard_normal((n, 16)).astype(np.float32)
    v1_w = np.linspace(0.5, 2.5, n, dtype=np.float32)

    b1, td1, o1 = _make_synthetic_bundle(
        tmp_path / "fwd",
        embs=embs, sids=sids, splits=splits, prompts=prompts, aspects=aspects,
        cids=cids, v1_weights=v1_w,
    )
    rep1 = r2.run_rebalance_v2(balancer_dir=b1, triple_depth_parquet=td1, out_dir=o1)

    b2, td2, o2 = _make_synthetic_bundle(
        tmp_path / "rev",
        embs=embs, sids=sids, splits=splits, prompts=prompts, aspects=aspects,
        cids=cids, v1_weights=v1_w,
        v1_order=list(reversed(range(n))),
        td_order=list(reversed(range(n))),
    )
    rep2 = r2.run_rebalance_v2(balancer_dir=b2, triple_depth_parquet=td2, out_dir=o2)

    t1 = pq.read_table(o1 / "sample_weights_v2.parquet")
    t2 = pq.read_table(o2 / "sample_weights_v2.parquet")
    assert np.allclose(t1["sample_weight_v2"].to_numpy(), t2["sample_weight_v2"].to_numpy(), atol=1e-6)
    assert rep1["provenance_manifest"]["join_verification"]["sw1_was_in_exact_corpus_order"] is True
    assert rep2["provenance_manifest"]["join_verification"]["sw1_was_in_exact_corpus_order"] is False
    assert len(rep2["provenance_manifest"]["inputs"]["minilm_l6_embeddings_fp16_npy_sha256"]) == 64
    assert rep2["full_corpus_descriptive_audit"]["prompt_sanitizer_dry_run_audit"]["rows_with_trigger_before"] == 6
    assert rep2["full_corpus_descriptive_audit"]["prompt_sanitizer_dry_run_audit"]["rows_with_trigger_after_dry_run"] == 0


def test_fail_closed_on_extra_duplicate_and_stale_swapped_embeddings(tmp_path: Path):
    """bmo gate: reject extra depth row, duplicate depth row, duplicate corpus row, and swapped NPY rows."""
    rng = np.random.default_rng(19)
    n = 10
    sids = [f"s_{i:02d}" for i in range(n)]
    splits = ["wave_c_z_cartoon_saturday"] * 5 + ["megalith_cc0_v3"] * 5
    prompts = [f"detailed scene description number {i} with extra words" for i in range(n)]
    aspects = ["4:3"] * n
    cids = np.array([0] * 5 + [1] * 5, dtype=np.int32)
    embs = np.vstack([
        np.ones((5, 16), dtype=np.float32) + 0.05 * rng.standard_normal((5, 16)).astype(np.float32),
        -np.ones((5, 16), dtype=np.float32) + 0.05 * rng.standard_normal((5, 16)).astype(np.float32),
    ])
    v1_w = np.ones(n, dtype=np.float32)

    # 1. Extra row in triple_depth fails closed
    b_ex, td_ex, o_ex = _make_synthetic_bundle(
        tmp_path / "extra", embs=embs, sids=sids, splits=splits, prompts=prompts,
        aspects=aspects, cids=cids, v1_weights=v1_w, extra_td_rows=1,
    )
    with pytest.raises(ValueError, match="extra sample_ids"):
        r2.run_rebalance_v2(balancer_dir=b_ex, triple_depth_parquet=td_ex, out_dir=o_ex)

    # 2. Duplicate row in triple_depth fails closed
    b_dp, td_dp, o_dp = _make_synthetic_bundle(
        tmp_path / "dup_td", embs=embs, sids=sids, splits=splits, prompts=prompts,
        aspects=aspects, cids=cids, v1_weights=v1_w, dup_td_row=True,
    )
    with pytest.raises(ValueError, match="duplicate sample_id"):
        r2.run_rebalance_v2(balancer_dir=b_dp, triple_depth_parquet=td_dp, out_dir=o_dp)

    # 3. Duplicate row in corpus fails closed
    b_dc, td_dc, o_dc = _make_synthetic_bundle(
        tmp_path / "dup_corp", embs=embs, sids=sids, splits=splits, prompts=prompts,
        aspects=aspects, cids=cids, v1_weights=v1_w, dup_corp_row=True,
    )
    with pytest.raises(ValueError, match="duplicate sample_id"):
        r2.run_rebalance_v2(balancer_dir=b_dc, triple_depth_parquet=td_dc, out_dir=o_dc)

    # 4. Swap two embedding rows while keeping stale provenance manifest -> fails closed!
    b_sw, td_sw, o_sw = _make_synthetic_bundle(
        tmp_path / "swapped_emb", embs=embs, sids=sids, splits=splits, prompts=prompts,
        aspects=aspects, cids=cids, v1_weights=v1_w, write_prov=True, include_cos_to_centroid=False,
    )
    swapped = embs.copy()
    swapped[0], swapped[9] = swapped[9].copy(), swapped[0].copy()
    np.save(b_sw / "minilm_l6_embeddings_fp16.npy", swapped.astype(np.float16))
    with pytest.raises(ValueError, match="Embedding NPY SHA-256 mismatch"):
        r2.run_rebalance_v2(balancer_dir=b_sw, triple_depth_parquet=td_sw, out_dir=o_sw)

    # 5. Swap two embedding rows across clusters -> cos_to_centroid check ALSO catches it even without manifest!
    b_cc, td_cc, o_cc = _make_synthetic_bundle(
        tmp_path / "swapped_cos", embs=embs, sids=sids, splits=splits, prompts=prompts,
        aspects=aspects, cids=cids, v1_weights=v1_w, write_prov=False, include_cos_to_centroid=True,
    )
    np.save(b_cc / "minilm_l6_embeddings_fp16.npy", swapped.astype(np.float16))
    with pytest.raises(ValueError, match="Embedding-to-centroid geometric alignment check FAILED"):
        r2.run_rebalance_v2(
            balancer_dir=b_cc, triple_depth_parquet=td_cc, out_dir=o_cc, require_embedding_provenance=False
        )


def test_holdout_safe_fitting_zero_leakage_control_and_fail_closed_file(tmp_path: Path):
    """bmo gate: mutating a held-out near-duplicate must produce BIT-EXACT 0.0 change to train weights."""
    # Missing or empty holdout file MUST fail closed
    with pytest.raises(FileNotFoundError):
        r2.load_holdout_ids_strict(tmp_path / "nonexistent_holdout.txt", {"a", "b"})
    empty_f = tmp_path / "empty.txt"
    empty_f.write_text("\n   \n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        r2.load_holdout_ids_strict(empty_f, {"a", "b"})

    # Synthetic leakage control:
    # row 0 = train_a (vector v_a)
    # row 1 = heldout_dup (EXACT duplicate of v_a!)
    # rows 2..9 = dissimilar orthogonal-ish train rows
    v_a = np.zeros(16, dtype=np.float32)
    v_a[0] = 1.0
    rng = np.random.default_rng(77)
    others = rng.standard_normal((8, 16)).astype(np.float32)
    others[:, 0] = 0.0  # orthogonal to v_a!
    embs_1 = np.vstack([v_a[None, :], v_a[None, :], others])

    sids = ["train_a", "heldout_dup"] + [f"train_other_{i}" for i in range(8)]
    splits = ["megalith_cc0_v3", "megalith_cc0_v3"] + ["megalith_cc0_v3"] * 4 + ["wave_c_z_anime_clear"] * 4
    prompts_1 = [
        "sunlit coastal lighthouse over crashing ocean waves at dawn",
        "sunlit coastal lighthouse over crashing ocean waves at dawn",
    ] + [f"distinct visual scene number {i} with unique noun_{i} and tone_{i}" for i in range(8)]
    aspects_1 = ["4:3", "9:16"] + ["4:3"] * 6 + ["9:16"] * 2
    cids = np.zeros(10, dtype=np.int32)
    v1_w = np.ones(10, dtype=np.float32)

    b1, td1, o1 = _make_synthetic_bundle(
        tmp_path / "leak1", embs=embs_1, sids=sids, splits=splits, prompts=prompts_1,
        aspects=aspects_1, cids=cids, v1_weights=v1_w, include_cos_to_centroid=False,
    )
    r2.run_rebalance_v2(
        balancer_dir=b1, triple_depth_parquet=td1, out_dir=o1,
        holdout_ids=["heldout_dup"], refit_upstream_on_holdout=True, n_clusters_refit=2,
    )
    t1 = pq.read_table(o1 / "sample_weights_v2.parquet")
    w1 = t1["sample_weight_v2"].to_numpy()
    nn1_tr_1 = t1["nn1_train_cluster_cos"].to_numpy()
    nn1_full_1 = t1["nn1_full_descriptive_cos"].to_numpy()

    # Held-out row MUST have weight 0.0; train_a's train-only NN1 MUST NOT see heldout_dup (cos=1.0)!
    assert float(w1[1]) == 0.0
    assert float(nn1_tr_1[0]) < 0.25, f"Holdout duplicate leaked into train_a NN1: {nn1_tr_1[0]}"
    assert float(nn1_full_1[0]) > 0.99, "Descriptive full-corpus NN1 should independently see the duplicate"

    # Now drastically mutate the held-out row's embedding, prompt, and aspect!
    embs_2 = embs_1.copy()
    embs_2[1] = -others[0]  # totally different direction
    prompts_2 = list(prompts_1)
    prompts_2[1] = "completely mutated heldout zebra volcanic spacecraft submarine"
    aspects_2 = list(aspects_1)
    aspects_2[1] = "1:1"

    b2, td2, o2 = _make_synthetic_bundle(
        tmp_path / "leak2", embs=embs_2, sids=sids, splits=splits, prompts=prompts_2,
        aspects=aspects_2, cids=cids, v1_weights=v1_w, include_cos_to_centroid=False,
    )
    r2.run_rebalance_v2(
        balancer_dir=b2, triple_depth_parquet=td2, out_dir=o2,
        holdout_ids=["heldout_dup"], refit_upstream_on_holdout=True, n_clusters_refit=2,
    )
    t2 = pq.read_table(o2 / "sample_weights_v2.parquet")
    w2 = t2["sample_weight_v2"].to_numpy()
    nn1_tr_2 = t2["nn1_train_cluster_cos"].to_numpy()

    train_mask = np.array([sid != "heldout_dup" for sid in sids], dtype=bool)
    assert np.array_equal(w1[train_mask], w2[train_mask]), "Mutating held-out row changed admitted train weights!"
    assert np.array_equal(nn1_tr_1[train_mask], nn1_tr_2[train_mask]), "Mutating held-out row changed train NN1!"
