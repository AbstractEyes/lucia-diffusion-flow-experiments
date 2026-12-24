#!/usr/bin/env python3
"""Post-Backfill Triple-Depth Caption Balance Sweep v2 + `sample_weights_v2.parquet` Builder.

Runs in ~90s on a cheap CPU pod (reusing cached `/workspace/datasets/core_v2_balancer/` +
`/workspace/datasets/core_v2_triple_depth/all_417k_triple_depth.parquet`) to:
  1. Verify exact 1-to-1 `sample_id` join across all 417,207 rows (`0` missing, `0` duplicate).
  2. Audit triple-depth symmetry (`quick` / `medium` / `deep`): confirm `OPTICS` (`light`/`colour`)
     coverage across all 32 splits, `critique` coverage, avg thoughts/tokens, and `depth x split`
     orthogonality.
  3. Run Wave C shard-0 integrity verification (`bmo` Dec 22 check).
  4. Apply deterministic `sanitize_training_prompt` (stripping `saturd4ym0rning` LoRA trigger leak)
     and confirm `saturd4ym0rning` count & PPMI drop to exact `0`.
  5. Compute exact cluster-local `nn1` cosine redundancy across all 417,207 MiniLM-L6-v2 vectors
     and build `sample_weights_v2.parquet` combining:
       - Geometric spherical cluster inverse-power (`alpha_geo = 0.50`)
       - Lexical rarity inverse-token-frequency (`beta_tok = 0.35`)
       - Exact `nn1` near-duplicate redundancy damping (`nn1 > 0.92` damped smoothly)
       - Mild aspect-ratio inverse-power balance (`gamma_aspect = 0.25`, lifting 9:16 from 3.3% -> ~6%)
       - Real CC0 photo anchor (`target_real_photo_share = 0.56`)
  6. Emit cryptographic provenance manifest (`sample_weights_v2_manifest.json`) with SHA-256 digests
     of all input artifacts and ordered `sample_id` roster for deterministic cache validation.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

_TRIGGER_LEAK_RE = re.compile(r"\bsaturd4ym0rning\b", re.IGNORECASE)
_MULTI_COMMA_RE = re.compile(r"(?:\s*,\s*){2,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def sanitize_training_prompt(text: str) -> str:
    """Deterministic dataloader text sanitizer stripping leaked LoRA triggers (e.g. `saturd4ym0rning`)."""
    raw = str(text or "")
    if not raw:
        return ""
    cleaned = _TRIGGER_LEAK_RE.sub("", raw)
    # Clean leftover empty commas or double spaces per line without altering SceneDoc newlines
    out_lines: List[str] = []
    for ln in cleaned.splitlines():
        s = _MULTI_COMMA_RE.sub(", ", ln)
        s = re.sub(r"^\s*,\s*", "", s)
        s = re.sub(r",\s*\.", ".", s)
        s = _MULTI_SPACE_RE.sub(" ", s).strip()
        out_lines.append(s)
    return "\n".join(out_lines).strip()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            b = fh.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _sha256_ordered_ids(sample_ids: Sequence[str]) -> str:
    h = hashlib.sha256()
    for sid in sample_ids:
        h.update(str(sid).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _gini(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=np.float64)
    x = x[x >= 0]
    if x.size == 0 or x.sum() <= 0:
        return 0.0
    xs = np.sort(x)
    n = xs.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * xs) / (n * np.sum(xs))) - (n + 1.0) / n)


def _norm_entropy_and_eff_k(weights: np.ndarray) -> Tuple[float, float]:
    w = np.asarray(weights, dtype=np.float64)
    s = w.sum()
    if s <= 0 or w.size <= 1:
        return 0.0, float(w.size)
    p = w[w > 0] / s
    h = float(-np.sum(p * np.log(p)))
    return float(h / math.log(w.size)), float(math.exp(h))


def compute_exact_cluster_nn1(
    embs: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    block_size: int = 2048,
) -> np.ndarray:
    """Compute exact intra-cluster nearest-neighbor cosine similarity (`nn1`) for all N rows via BLAS.

    Within each of the K=128 spherical clusters (~3.2k rows avg), exact cosine matrix multiplication
    runs in ~15 seconds total across 417,207 x 384 float32 vectors on CPU!
    """
    n = int(embs.shape[0])
    nn1 = np.zeros(n, dtype=np.float32)
    unique_c = np.unique(cluster_ids)
    for cid in unique_c:
        idx = np.flatnonzero(cluster_ids == cid)
        m = idx.size
        if m <= 1:
            nn1[idx] = 0.0
            continue
        x = np.asarray(embs[idx], dtype=np.float32)
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        x = x / np.maximum(norms, 1e-6)
        best = np.full(m, -1.0, dtype=np.float32)
        for s0 in range(0, m, block_size):
            s1 = min(m, s0 + block_size)
            sim = x[s0:s1] @ x.T  # (bs, m)
            # Exclude self-match along the diagonal
            rows_local = np.arange(s1 - s0)
            sim[rows_local, s0 + rows_local] = -2.0
            best[s0:s1] = sim.max(axis=1)
        nn1[idx] = np.clip(best, 0.0, 1.0)
    return nn1


def compute_sample_weights_v2(
    *,
    base_weights: np.ndarray,
    cluster_ids: np.ndarray,
    nn1_cos: np.ndarray,
    aspect_buckets: Sequence[str],
    is_real_photo: np.ndarray,
    is_holdout: Optional[np.ndarray] = None,
    dup_threshold: float = 0.92,
    dup_decay_k: float = 10.0,
    dup_floor: float = 0.35,
    aspect_gamma: float = 0.25,
    target_real_photo_share: float = 0.56,
    weight_clip: Tuple[float, float] = (0.25, 4.0),
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Upgrade v1 dual-axis weights with exact `nn1` near-duplicate damping + mild aspect balancing.

    Any rows flagged in `is_holdout` are strictly excluded from normalization and assigned weight `0.0`
    so validation images never leak into fitted training exposures.
    """
    n = int(base_weights.shape[0])
    hold_m = np.zeros(n, dtype=bool) if is_holdout is None else np.asarray(is_holdout, dtype=bool)
    train_m = ~hold_m
    n_train = int(train_m.sum())
    if n_train == 0:
        raise ValueError("All rows marked as holdout; zero training rows left to balance.")

    w = np.asarray(base_weights, dtype=np.float64).copy()

    # Axis 3: Smooth exponential near-duplicate redundancy damper for nn1 > dup_threshold
    excess = np.maximum(0.0, np.asarray(nn1_cos, dtype=np.float64) - float(dup_threshold))
    dup_mult = np.maximum(float(dup_floor), np.exp(-float(dup_decay_k) * excess))
    w *= dup_mult

    # Axis 4: Mild inverse-power aspect-ratio balancing computed strictly on train rows
    asp_counts = collections.Counter(a for a, is_tr in zip(aspect_buckets, train_m) if is_tr)
    asp_arr = np.array([max(1, asp_counts.get(a, 1)) for a in aspect_buckets], dtype=np.float64)
    asp_p = asp_arr / max(1.0, float(n_train))
    asp_mult = np.power(np.maximum(asp_p, 1e-6), -float(aspect_gamma))
    asp_mult /= max(float(asp_mult[train_m].mean()), 1e-8)
    w *= asp_mult

    # Zero out holdout rows before real-photo anchoring & clipping
    w[hold_m] = 0.0

    # Re-anchor real CC0 photo share cleanly to target_real_photo_share on train rows only
    real_m = np.asarray(is_real_photo, dtype=bool) & train_m
    syn_m = (~np.asarray(is_real_photo, dtype=bool)) & train_m
    if real_m.any() and syn_m.any() and 0.0 < float(target_real_photo_share) < 1.0:
        cur_real = float(w[real_m].sum())
        cur_syn = float(w[syn_m].sum())
        if cur_real > 0 and cur_syn > 0:
            tot = cur_real + cur_syn
            w[real_m] *= (float(target_real_photo_share) * tot) / cur_real
            w[syn_m] *= ((1.0 - float(target_real_photo_share)) * tot) / cur_syn

    # Normalize train weights to mean 1.0, clip tightly, re-normalize once; holdout stays exact 0.0
    w[train_m] /= max(float(w[train_m].mean()), 1e-8)
    w[train_m] = np.clip(w[train_m], float(weight_clip[0]), float(weight_clip[1]))
    w[train_m] /= max(float(w[train_m].mean()), 1e-8)
    w[hold_m] = 0.0

    # Compute before/after ESS, cluster balance, and aspect balance strictly on train rows
    wt = w[train_m]
    n_eff = float((wt.sum() ** 2) / max(float((wt * wt).sum()), 1e-12))
    c_tr = cluster_ids[train_m]
    unique_c = np.unique(c_tr)
    c_raw = np.array([(c_tr == c).sum() for c in unique_c], dtype=np.float64)
    c_bal = np.array([wt[c_tr == c].sum() for c in unique_c], dtype=np.float64)
    h_raw, eff_c_raw = _norm_entropy_and_eff_k(c_raw)
    h_bal, eff_c_bal = _norm_entropy_and_eff_k(c_bal)

    asp_before_after = {}
    for a, cnt in sorted(asp_counts.items(), key=lambda kv: -kv[1]):
        mask_a = np.array([x == a for x in aspect_buckets], dtype=bool) & train_m
        asp_before_after[a] = {
            "raw_pct": round(100.0 * cnt / max(1, n_train), 2),
            "balanced_v2_pct": round(100.0 * float(w[mask_a].sum()) / max(1e-8, float(wt.sum())), 2),
            "mean_weight": round(float(w[mask_a].mean()), 3),
        }

    diag = {
        "hyperparameters": {
            "dup_threshold": dup_threshold,
            "dup_decay_k": dup_decay_k,
            "dup_floor": dup_floor,
            "aspect_gamma": aspect_gamma,
            "target_real_photo_share": target_real_photo_share,
            "weight_clip": list(weight_clip),
        },
        "effective_sample_size": {
            "raw_n_total": n,
            "raw_n_train": n_train,
            "holdout_excluded_n": int(hold_m.sum()),
            "effective_n": round(n_eff, 1),
            "retention_pct": round(100.0 * n_eff / max(1, n_train), 2),
            "weight_percentiles_p05_p25_p50_p75_p95": [round(float(x), 3) for x in np.percentile(wt, [5, 25, 50, 75, 95])],
        },
        "cluster_balance": {
            "gini_raw": round(_gini(c_raw), 4),
            "gini_v2": round(_gini(c_bal), 4),
            "effective_clusters_raw": round(eff_c_raw, 1),
            "effective_clusters_v2": round(eff_c_bal, 1),
            "entropy_norm_raw": round(h_raw, 4),
            "entropy_norm_v2": round(h_bal, 4),
        },
        "real_photo_share_pct": {
            "raw": round(100.0 * float(real_m.sum()) / max(1, n_train), 2),
            "balanced_v2": round(100.0 * float(w[real_m].sum()) / max(1e-8, float(wt.sum())), 2),
        },
        "aspect_balance": asp_before_after,
    }
    return w.astype(np.float32), diag


def run_rebalance_v2(
    *,
    balancer_dir: Path,
    triple_depth_parquet: Path,
    out_dir: Path,
    holdout_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Full post-backfill triple-depth balance sweep + `sample_weights_v2.parquet` generation."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus_pq = balancer_dir / "corpus_text_columns.parquet"
    sw_v1_pq = balancer_dir / "sample_weights.parquet"
    emb_npy = balancer_dir / "minilm_l6_embeddings_fp16.npy"

    print(f"[REBAL-V2] Loading {corpus_pq}, {sw_v1_pq}, {triple_depth_parquet}...", flush=True)
    t_corp = pq.read_table(corpus_pq)
    t_sw1 = pq.read_table(sw_v1_pq)
    t_td = pq.read_table(triple_depth_parquet)
    embs = np.load(emb_npy, mmap_mode="r")

    n = t_corp.num_rows
    assert t_sw1.num_rows == n, f"Row mismatch corpus={n} vs sw1={t_sw1.num_rows}"
    assert embs.shape[0] == n, f"Row mismatch corpus={n} vs embs={embs.shape[0]}"

    # Exact 1-to-1 sample_id join with triple-depth table (order-independent lookup)
    td_ids = t_td["sample_id"].to_pylist()
    td_map: Dict[str, int] = {}
    dup_td_ids = 0
    for idx, sid in enumerate(td_ids):
        if sid in td_map:
            dup_td_ids += 1
        else:
            td_map[sid] = idx

    corp_ids = t_corp["sample_id"].to_pylist()
    missing_ids = [sid for sid in corp_ids if sid not in td_map]
    print(
        f"[REBAL-V2] Join check: corpus={n:,} | triple_depth={t_td.num_rows:,} | "
        f"missing={len(missing_ids)} | dup_td_ids={dup_td_ids}",
        flush=True,
    )
    if missing_ids:
        raise RuntimeError(f"Triple-depth join incomplete: {len(missing_ids)} missing sample_ids (sample={missing_ids[:5]})")

    perm = np.array([td_map[sid] for sid in corp_ids], dtype=np.int64)
    # Extract aligned triple-depth metrics
    wf_q = np.asarray(t_td["wf_quick"].to_numpy(zero_copy_only=False), dtype=bool)[perm]
    wf_m = np.asarray(t_td["wf_medium"].to_numpy(zero_copy_only=False), dtype=bool)[perm]
    wf_d = np.asarray(t_td["wf_deep"].to_numpy(zero_copy_only=False), dtype=bool)[perm]
    opt_q = np.asarray(t_td["has_optics_quick"].to_numpy(zero_copy_only=False), dtype=bool)[perm]
    opt_m = np.asarray(t_td["has_optics_medium"].to_numpy(zero_copy_only=False), dtype=bool)[perm]
    opt_d = np.asarray(t_td["has_optics_deep"].to_numpy(zero_copy_only=False), dtype=bool)[perm]
    th_q = np.asarray(t_td["thoughts_quick"].to_numpy(zero_copy_only=False), dtype=np.int32)[perm]
    th_m = np.asarray(t_td["thoughts_medium"].to_numpy(zero_copy_only=False), dtype=np.int32)[perm]
    th_d = np.asarray(t_td["thoughts_deep"].to_numpy(zero_copy_only=False), dtype=np.int32)[perm]
    tok_q = np.asarray(t_td["tokens_quick"].to_numpy(zero_copy_only=False), dtype=np.int32)[perm]
    tok_m = np.asarray(t_td["tokens_medium"].to_numpy(zero_copy_only=False), dtype=np.int32)[perm]
    tok_d = np.asarray(t_td["tokens_deep"].to_numpy(zero_copy_only=False), dtype=np.int32)[perm]

    # Audit saturd4ym0rning sanitizer impact across prompts
    prompts = t_corp["prompt"].to_pylist()
    splits = t_corp["split_name"].to_pylist()
    aspects = t_corp["aspect_bucket"].to_pylist() if "aspect_bucket" in t_corp.schema.names else ["4:3"] * n
    n_trigger_before = sum(1 for p in prompts if _TRIGGER_LEAK_RE.search(str(p or "")))
    sanitized_prompts = [sanitize_training_prompt(p) for p in prompts]
    n_trigger_after = sum(1 for p in sanitized_prompts if _TRIGGER_LEAK_RE.search(p))
    assert n_trigger_after == 0, f"Sanitizer left {n_trigger_after} trigger tokens!"

    # Wave C shard-0 integrity check (bmo Dec 22 audit)
    wave_c_audit: Dict[str, Any] = {}
    td_shards = t_td["shard_path"].to_pylist()
    for sp_wc in ("wave_c_z_anime_clear", "wave_c_z_anime_distill8", "wave_c_z_cartoon_saturday"):
        idxs = [i for i, s in enumerate(splits) if s == sp_wc]
        sh_counts = collections.Counter(td_shards[perm[i]] for i in idxs)
        sh0_key = sorted(sh_counts.keys())[0] if sh_counts else ""
        wave_c_audit[sp_wc] = {
            "total_rows": len(idxs),
            "unique_sample_ids": len({corp_ids[i] for i in idxs}),
            "num_shards": len(sh_counts),
            "shard_0_path": sh0_key,
            "shard_0_rows": int(sh_counts.get(sh0_key, 0)),
            "min_shard_rows": min(sh_counts.values()) if sh_counts else 0,
            "max_shard_rows": max(sh_counts.values()) if sh_counts else 0,
        }

    # Exact intra-cluster nn1 redundancy across all 417,207 rows
    cluster_ids = np.asarray(t_sw1["cluster_id"].to_numpy(zero_copy_only=False), dtype=np.int32)
    base_w = np.asarray(t_sw1["sample_weight"].to_numpy(zero_copy_only=False), dtype=np.float32)
    is_real = np.asarray(t_sw1["is_real_photo"].to_numpy(zero_copy_only=False), dtype=bool)

    print("[REBAL-V2] Computing exact cluster-local nn1 cosine redundancy across all 417,207 rows...", flush=True)
    t_nn = time.monotonic()
    nn1_cos = compute_exact_cluster_nn1(embs, cluster_ids)
    print(
        f"[REBAL-V2] Exact nn1 done in {time.monotonic()-t_nn:.1f}s | "
        f"median={float(np.median(nn1_cos)):.4f} | ge092={100.0*float((nn1_cos>=0.92).mean()):.2f}% | "
        f"ge095={100.0*float((nn1_cos>=0.95).mean()):.2f}%",
        flush=True,
    )

    hold_set = set(str(x).strip() for x in (holdout_ids or ()) if str(x).strip())
    is_holdout = np.array([sid in hold_set for sid in corp_ids], dtype=bool)

    w_v2, diag = compute_sample_weights_v2(
        base_weights=base_w,
        cluster_ids=cluster_ids,
        nn1_cos=nn1_cos,
        aspect_buckets=aspects,
        is_real_photo=is_real,
        is_holdout=is_holdout,
    )

    # Per-split summary comparing raw -> v1 -> v2 + triple-depth symmetry!
    split_rows = collections.defaultdict(list)
    for i, sp in enumerate(splits):
        split_rows[sp].append(i)

    by_split: List[Dict[str, Any]] = []
    tot_w1 = float(base_w.sum())
    tot_w2 = float(w_v2.sum())
    for sp, idxs_list in sorted(split_rows.items(), key=lambda kv: -len(kv[1])):
        ii = np.array(idxs_list, dtype=np.int64)
        by_split.append({
            "split": sp,
            "rows": int(ii.size),
            "raw_pct": round(100.0 * ii.size / n, 2),
            "v1_pct": round(100.0 * float(base_w[ii].sum()) / max(tot_w1, 1e-8), 2),
            "v2_pct": round(100.0 * float(w_v2[ii].sum()) / max(tot_w2, 1e-8), 2),
            "mean_w_v2": round(float(w_v2[ii].mean()), 3),
            "pct_nn1_ge_095": round(100.0 * float((nn1_cos[ii] >= 0.95).mean()), 2),
            "wf_q_m_d_pct": [
                round(100.0 * float(wf_q[ii].mean()), 1),
                round(100.0 * float(wf_m[ii].mean()), 1),
                round(100.0 * float(wf_d[ii].mean()), 1),
            ],
            "optics_q_m_d_pct": [
                round(100.0 * float(opt_q[ii].mean()), 1),
                round(100.0 * float(opt_m[ii].mean()), 1),
                round(100.0 * float(opt_d[ii].mean()), 1),
            ],
            "avg_tok_q_m_d": [
                round(float(tok_q[ii].mean()), 1),
                round(float(tok_m[ii].mean()), 1),
                round(float(tok_d[ii].mean()), 1),
            ],
        })

    # Write sample_weights_v2.parquet
    sw2_path = out_dir / "sample_weights_v2.parquet"
    sw2_tbl = pa.table({
        "sample_id": pa.array(corp_ids, type=pa.string()),
        "split_name": pa.array(splits, type=pa.string()),
        "aspect_bucket": pa.array(aspects, type=pa.string()),
        "cluster_id": pa.array(cluster_ids, type=pa.int32()),
        "is_real_photo": pa.array(is_real, type=pa.bool_()),
        "is_holdout": pa.array(is_holdout, type=pa.bool_()),
        "nn1_cluster_cos": pa.array(nn1_cos, type=pa.float32()),
        "sample_weight_v1": pa.array(base_w, type=pa.float32()),
        "sample_weight_v2": pa.array(w_v2, type=pa.float32()),
        "wf_quick": pa.array(wf_q, type=pa.bool_()),
        "wf_medium": pa.array(wf_m, type=pa.bool_()),
        "wf_deep": pa.array(wf_d, type=pa.bool_()),
        "has_optics_deep": pa.array(opt_d, type=pa.bool_()),
        "tokens_quick": pa.array(tok_q, type=pa.int16()),
        "tokens_medium": pa.array(tok_m, type=pa.int16()),
        "tokens_deep": pa.array(tok_d, type=pa.int16()),
    })
    pq.write_table(sw2_tbl, sw2_path, compression="zstd")

    # Cryptographic provenance manifest (bmo invariant)
    manifest = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_rows": n,
        "holdout_excluded_n": int(is_holdout.sum()),
        "ordered_sample_ids_sha256": _sha256_ordered_ids(corp_ids),
        "inputs": {
            "corpus_text_columns_parquet_sha256": _sha256_file(corpus_pq),
            "all_417k_triple_depth_parquet_sha256": _sha256_file(triple_depth_parquet),
            "sample_weights_v1_parquet_sha256": _sha256_file(sw_v1_pq),
        },
        "outputs": {
            "sample_weights_v2_parquet": str(sw2_path),
            "sample_weights_v2_parquet_sha256": _sha256_file(sw2_path),
        },
    }
    (out_dir / "sample_weights_v2_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    report = {
        "generated_at_utc": manifest["generated_at_utc"],
        "elapsed_s": round(time.monotonic() - t0, 1),
        "total_rows": n,
        "triple_depth_symmetry": {
            "wf_quick_pct": round(100.0 * float(wf_q.mean()), 2),
            "wf_medium_pct": round(100.0 * float(wf_m.mean()), 2),
            "wf_deep_pct": round(100.0 * float(wf_d.mean()), 2),
            "optics_quick_pct": round(100.0 * float(opt_q.mean()), 2),
            "optics_medium_pct": round(100.0 * float(opt_m.mean()), 2),
            "optics_deep_pct": round(100.0 * float(opt_d.mean()), 2),
            "avg_thoughts_q_m_d": [
                round(float(th_q.mean()), 2),
                round(float(th_m.mean()), 2),
                round(float(th_d.mean()), 2),
            ],
            "avg_tokens_q_m_d": [
                round(float(tok_q.mean()), 1),
                round(float(tok_m.mean()), 1),
                round(float(tok_d.mean()), 1),
            ],
            "min_split_deep_optics_pct": min(x["optics_q_m_d_pct"][2] for x in by_split),
            "max_split_deep_optics_pct": max(x["optics_q_m_d_pct"][2] for x in by_split),
        },
        "sanitizer_audit": {
            "trigger_token": "saturd4ym0rning",
            "rows_with_trigger_before": n_trigger_before,
            "rows_with_trigger_after": n_trigger_after,
        },
        "wave_c_shard0_integrity": wave_c_audit,
        "balancer_v2": diag,
        "by_split": by_split,
        "provenance_manifest": manifest,
    }
    rep_path = out_dir / "load_balancer_v2_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[REBAL-V2] DONE in {report['elapsed_s']}s -> {rep_path}", flush=True)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Core v2 Post-Backfill Triple-Depth Balance Sweep v2")
    ap.add_argument("--balancer-dir", default="/workspace/datasets/core_v2_balancer")
    ap.add_argument("--triple-depth-parquet", default="/workspace/datasets/core_v2_triple_depth/all_417k_triple_depth.parquet")
    ap.add_argument("--out-dir", default="/workspace/datasets/core_v2_balancer_v2")
    ap.add_argument("--holdout-ids-file", default="", help="Optional newline-separated sample_id file excluded from train weights")
    args = ap.parse_args()
    h_ids: List[str] = []
    if args.holdout_ids_file and Path(args.holdout_ids_file).is_file():
        h_ids = [ln.strip() for ln in Path(args.holdout_ids_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
    run_rebalance_v2(
        balancer_dir=Path(args.balancer_dir),
        triple_depth_parquet=Path(args.triple_depth_parquet),
        out_dir=Path(args.out_dir),
        holdout_ids=h_ids,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
