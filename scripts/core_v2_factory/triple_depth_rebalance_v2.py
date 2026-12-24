#!/usr/bin/env python3
"""Post-Backfill Triple-Depth Caption Balance Sweep v2 + `sample_weights_v2.parquet` Builder.

Runs in ~90s on a cheap CPU pod (reusing cached `/workspace/datasets/core_v2_balancer/` +
`/workspace/datasets/core_v2_triple_depth/all_417k_triple_depth.parquet`) to:
  1. Fail-closed 1-to-1 unique, non-empty, exact-roster `sample_id` join across
     `corpus_text_columns.parquet`, `sample_weights.parquet`, and `all_417k_triple_depth.parquet`
     (zero missing, zero extras, zero duplicates, split alignment verified).
  2. Fail-closed embedding NPY provenance & geometric alignment verification binding
     `minilm_l6_embeddings_fp16.npy` SHA-256 to ordered `sample_id` + `embed_text` digests
     (plus `cos_to_centroid` consistency and optional live MiniLM ONNX spot-check migration).
  3. Holdout-safe fitting: when `--holdout-ids-file` is provided (fails closed if missing/empty/unknown),
     partitions `train_m = ~is_holdout` BEFORE spherical clustering, token-DF rarity, cluster-local
     `nn1` near-duplicate damping, aspect-ratio balancing, real-photo anchoring, and normalization so
     held-out rows have bit-exact ZERO effect on admitted training weights.
  4. Audit triple-depth symmetry (`quick` / `medium` / `deep`), Wave C shard-0 integrity, and
     dry-run prompt sanitizer impact (`saturd4ym0rning` trigger strip — explicitly labeled as a
     dry-run audit over raw corpus prompts; trainer/cache boundary enforces sanitization).
  5. Emit cryptographic provenance manifest (`sample_weights_v2_manifest.json`) hashing ALL four
     input artifacts (including `minilm_l6_embeddings_fp16.npy`) and ordered `sample_id` / `embed_text`
     digests, with `train_fit_diagnostics` strictly separated from `full_corpus_descriptive_audit`.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

_TRIGGER_LEAK_RE = re.compile(r"\bsaturd4ym0rning\b", re.IGNORECASE)
_MULTI_COMMA_RE = re.compile(r"(?:\s*,\s*){2,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_WORD_RE = re.compile(r"[a-zA-Z]{3,}")

# Canonical real-photography split roster matching `columnar_prompt_load_balancer.py`
REAL_SPLIT_HINT = frozenset({
    "megalith_cc0_v3",
    "pd12m_wikimedia_modern_cc0",
    "pd12m_inaturalist_cc0",
    "pxhere_cc0_v3",
    "pxhere_cc0_v2",
    "pd12m_modern_w2",
    "pd12m_highres",
})


def sanitize_training_prompt(text: str) -> str:
    """Deterministic dataloader text sanitizer stripping leaked LoRA triggers (e.g. `saturd4ym0rning`)."""
    raw = str(text or "")
    if not raw:
        return ""
    cleaned = _TRIGGER_LEAK_RE.sub("", raw)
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


def _sha256_ordered_strings(values: Sequence[str]) -> str:
    h = hashlib.sha256()
    for val in values:
        b = str(val).encode("utf-8")
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    return h.hexdigest()


def _sha256_ordered_ids(sample_ids: Sequence[str]) -> str:
    h = hashlib.sha256()
    for sid in sample_ids:
        h.update(str(sid).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _build_embed_texts_from_corpus(t_corp: pa.Table) -> List[str]:
    """Exact text-selection rule used by `columnar_prompt_load_balancer.py` for MiniLM embeddings."""
    names = set(t_corp.schema.names)
    prompts = [str(x or "") for x in t_corp["prompt"].to_pylist()]
    captions = [str(x or "") for x in t_corp["caption"].to_pylist()] if "caption" in names else [""] * len(prompts)
    scenedocs = [str(x or "") for x in t_corp["scenedoc"].to_pylist()] if "scenedoc" in names else [""] * len(prompts)
    return [
        (p if len(p) >= 25 else (c or s[:280] or p))
        for p, c, s in zip(prompts, captions, scenedocs)
    ]


def _validate_unique_nonempty_ids(raw_ids: Sequence[Any], label: str) -> List[str]:
    """Fail closed if any ID is None/empty/whitespace or duplicated."""
    out: List[str] = []
    seen: Set[str] = set()
    dups: List[str] = []
    empties = 0
    for raw in raw_ids:
        if raw is None:
            empties += 1
            continue
        sid = str(raw).strip()
        if not sid:
            empties += 1
            continue
        if sid in seen:
            if len(dups) < 5:
                dups.append(sid)
        else:
            seen.add(sid)
        out.append(sid)
    if empties > 0:
        raise ValueError(f"[{label}] Found {empties} empty/null sample_id values; cannot perform 1:1 join.")
    if dups:
        dup_count = len(out) - len(seen)
        raise ValueError(
            f"[{label}] Found {dup_count} duplicate sample_id values (examples={dups}); fail-closed."
        )
    if not out:
        raise ValueError(f"[{label}] Empty table (0 rows); fail-closed.")
    return out


def _align_table_by_exact_id(
    target_ids: Sequence[str],
    table_ids_raw: Sequence[Any],
    label: str,
    *,
    target_splits: Optional[Sequence[str]] = None,
    table_splits_raw: Optional[Sequence[Any]] = None,
) -> Tuple[np.ndarray, bool]:
    """Return exact index permutation aligning `table` onto `target_ids`, failing closed on any discrepancy.

    Rejects:
      - empty/null IDs
      - duplicate IDs in `table`
      - any ID present in `target_ids` but missing from `table`
      - any EXTRA ID present in `table` but absent from `target_ids`
      - any `split_name` mismatch after alignment (when both split arrays are provided)
    """
    table_ids = _validate_unique_nonempty_ids(table_ids_raw, label)
    t_map: Dict[str, int] = {sid: idx for idx, sid in enumerate(table_ids)}
    target_set = set(target_ids)
    table_set = set(table_ids)

    missing = [sid for sid in target_ids if sid not in t_map]
    if missing:
        raise ValueError(
            f"[{label}] Missing {len(missing)} sample_ids required by corpus (examples={missing[:5]})."
        )
    extra = sorted(table_set - target_set)
    if extra:
        raise ValueError(
            f"[{label}] Found {len(extra)} extra sample_ids absent from corpus (examples={extra[:5]})."
        )

    perm = np.array([t_map[sid] for sid in target_ids], dtype=np.int64)
    exact_order_match = bool(np.array_equal(perm, np.arange(len(target_ids), dtype=np.int64)))

    if target_splits is not None and table_splits_raw is not None:
        table_splits = [str(x or "") for x in table_splits_raw]
        mismatches = [
            (target_ids[i], target_splits[i], table_splits[int(perm[i])])
            for i in range(len(target_ids))
            if table_splits[int(perm[i])] != str(target_splits[i])
        ]
        if mismatches:
            raise ValueError(
                f"[{label}] Split mismatch on {len(mismatches)} aligned sample_ids (examples={mismatches[:5]})."
            )
    return perm, exact_order_match


def load_holdout_ids_strict(holdout_file: Path, valid_corpus_ids: Set[str]) -> List[str]:
    """Load holdout sample_ids fail-closed: rejects missing file, empty file, duplicates, or unknown IDs."""
    if not holdout_file.is_file():
        raise FileNotFoundError(f"Specified --holdout-ids-file does not exist: {holdout_file}")
    raw_lines = [ln.strip() for ln in holdout_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not raw_lines:
        raise ValueError(f"Specified --holdout-ids-file is empty (0 IDs): {holdout_file}")
    ids = _validate_unique_nonempty_ids(raw_lines, f"holdout:{holdout_file.name}")
    unknown = [sid for sid in ids if sid not in valid_corpus_ids]
    if unknown:
        raise ValueError(
            f"Specified --holdout-ids-file contains {len(unknown)} IDs absent from corpus (examples={unknown[:5]})."
        )
    return ids


def write_embedding_provenance(
    emb_npy: Path,
    ordered_sample_ids: Sequence[str],
    ordered_embed_texts: Sequence[str],
    *,
    shape: Sequence[int],
    dtype: str,
    out_path: Optional[Path] = None,
    producer: str = "triple_depth_rebalance_v2",
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write a cryptographic provenance sidecar binding an embedding NPY to exact ordered IDs & texts."""
    dest = out_path or emb_npy.with_suffix(".provenance.json")
    payload: Dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "producer": str(producer),
        "embedding_npy_name": emb_npy.name,
        "embedding_npy_sha256": _sha256_file(emb_npy),
        "shape": [int(x) for x in shape],
        "dtype": str(dtype),
        "n_rows": len(ordered_sample_ids),
        "ordered_sample_ids_sha256": _sha256_ordered_ids(ordered_sample_ids),
        "ordered_embed_texts_sha256": _sha256_ordered_strings(ordered_embed_texts),
    }
    if extra:
        payload["verification"] = extra
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return dest


def verify_cos_to_centroid_alignment(
    embs: np.ndarray,
    cluster_ids: np.ndarray,
    expected_cos_to_centroid: np.ndarray,
    *,
    max_p99_abs_err: float = 0.015,
    max_single_abs_err: float = 0.06,
) -> Dict[str, Any]:
    """Verify row-wise geometric consistency between `embs` and v1 `(cluster_id, cos_to_centroid)`.

    If any rows in `embs` were swapped or reordered relative to `corpus_text_columns`/`sample_weights`,
    the recomputed dot-product against L2-normalized cluster centroids diverges immediately.
    """
    n = int(embs.shape[0])
    k = int(cluster_ids.max()) + 1 if n else 1
    d = int(embs.shape[1])
    x = np.asarray(embs, dtype=np.float32)
    if not np.all(np.isfinite(x)):
        raise ValueError("Embedding array contains NaN or Inf values.")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.maximum(norms, 1e-6)

    centroids = np.zeros((k, d), dtype=np.float64)
    for c in np.unique(cluster_ids):
        m = cluster_ids == c
        if m.any():
            mu = x[m].sum(axis=0, dtype=np.float64)
            nrm = float(np.linalg.norm(mu))
            if nrm > 1e-8:
                centroids[int(c)] = mu / nrm
    c32 = centroids.astype(np.float32)
    recomputed = np.sum(x * c32[cluster_ids], axis=1)
    err = np.abs(recomputed - np.asarray(expected_cos_to_centroid, dtype=np.float32))
    p99 = float(np.percentile(err, 99))
    mx = float(err.max()) if err.size else 0.0
    mean_e = float(err.mean()) if err.size else 0.0
    if p99 > max_p99_abs_err or mx > max_single_abs_err:
        raise ValueError(
            f"Embedding-to-centroid geometric alignment check FAILED: "
            f"mean_abs_err={mean_e:.5f}, p99_abs_err={p99:.5f} (limit {max_p99_abs_err}), "
            f"max_abs_err={mx:.5f} (limit {max_single_abs_err}). "
            "Embeddings may be stale or row-reordered relative to sample_weights!"
        )
    return {
        "checked_rows": n,
        "mean_abs_err": round(mean_e, 6),
        "p99_abs_err": round(p99, 6),
        "max_abs_err": round(mx, 6),
        "passed": True,
    }


def _spotcheck_minilm_onnx_alignment(
    embs: np.ndarray,
    embed_texts: Sequence[str],
    *,
    k_samples: int = 64,
    min_cos_threshold: float = 0.950,
    median_cos_threshold: float = 0.990,
) -> Dict[str, Any]:
    """Re-encode K boundary + stratified rows via `all-MiniLM-L6-v2` ONNX to cryptographically certify alignment."""
    import onnxruntime as ort
    import tokenizers as _tok_mod
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    n = len(embed_texts)
    k = max(2, min(int(k_samples), n))
    idxs = sorted({0, n - 1} | {int(round(i * (n - 1) / max(1, k - 1))) for i in range(k)})

    repo = "sentence-transformers/all-MiniLM-L6-v2"
    tok_path = hf_hub_download(repo, "tokenizer.json")
    try:
        flags = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").lower()
    except Exception:
        flags = ""
    pref = "onnx/model_O3.onnx"
    if "avx512_vnni" in flags:
        pref = "onnx/model_qint8_avx512_vnni.onnx"
    elif "avx512f" in flags:
        pref = "onnx/model_qint8_avx512.onnx"
    elif "avx2" in flags:
        pref = "onnx/model_quint8_avx2.onnx"

    chosen_onnx = pref
    try:
        model_path = hf_hub_download(repo, chosen_onnx)
    except Exception:
        chosen_onnx = "onnx/model_O3.onnx"
        try:
            model_path = hf_hub_download(repo, chosen_onnx)
        except Exception:
            chosen_onnx = "onnx/model.onnx"
            model_path = hf_hub_download(repo, chosen_onnx)

    tk = Tokenizer.from_file(tok_path)
    if hasattr(tk, "enable_truncation"):
        tk.enable_truncation(max_length=96)
        tk.enable_padding(pad_id=0, pad_token="[PAD]")
        compiled_tk = tk
    else:
        # tokenizers >= 1.0.0 API
        tk.truncation = _tok_mod.Truncation(max_length=96)
        tk.padding = _tok_mod.Padding(pad_id=0, pad_token="[PAD]", length=None)
        compiled_tk = tk.compile()
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    sub_texts = [embed_texts[i] or "empty" for i in idxs]
    encs = compiled_tk.encode_batch(sub_texts)
    ids_arr = np.array([e.ids for e in encs], dtype=np.int64)
    mask_arr = np.array([e.attention_mask for e in encs], dtype=np.int64)
    feed = {"input_ids": ids_arr, "attention_mask": mask_arr}
    if any(inp.name == "token_type_ids" for inp in sess.get_inputs()):
        feed["token_type_ids"] = np.zeros_like(ids_arr)
    out = sess.run(None, feed)[0]  # (K, L, 384)
    m3 = mask_arr[:, :, None].astype(np.float32)
    pooled = (out * m3).sum(axis=1) / np.maximum(m3.sum(axis=1), 1e-6)
    pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-6)

    cached = np.asarray(embs[idxs], dtype=np.float32)
    cached /= np.maximum(np.linalg.norm(cached, axis=1, keepdims=True), 1e-6)
    cos = np.sum(pooled * cached, axis=1)
    min_c = float(cos.min())
    med_c = float(np.median(cos))
    if min_c < float(min_cos_threshold) or med_c < float(median_cos_threshold):
        worst = int(np.argmin(cos))
        raise ValueError(
            f"Live MiniLM ONNX spot-check FAILED on row {idxs[worst]} ({chosen_onnx}): "
            f"min_cos={min_c:.5f} (thr={min_cos_threshold:.3f}), median_cos={med_c:.5f} (thr={median_cos_threshold:.3f}). "
            "Cached minilm_l6_embeddings_fp16.npy is misaligned or stale!"
        )
    return {
        "spotcheck_k": len(idxs),
        "onnx_file": chosen_onnx,
        "min_cos": round(min_c, 6),
        "median_cos": round(med_c, 6),
        "min_threshold": float(min_cos_threshold),
        "median_threshold": float(median_cos_threshold),
        "passed": True,
    }


def verify_embedding_provenance(
    *,
    emb_npy: Path,
    embs: np.ndarray,
    corp_ids: Sequence[str],
    embed_texts: Sequence[str],
    provenance_path: Optional[Path] = None,
    require_provenance: bool = True,
    mint_via_spotcheck_k: int = 0,
    cluster_ids: Optional[np.ndarray] = None,
    expected_cos_to_centroid: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Fail-closed binding between `minilm_l6_embeddings_fp16.npy` and exact ordered `(sample_id, embed_text)`."""
    n = len(corp_ids)
    if embs.ndim != 2 or int(embs.shape[0]) != n:
        raise ValueError(f"Embedding shape mismatch: expected ({n}, D), got {tuple(embs.shape)}")

    emb_sha256 = _sha256_file(emb_npy)
    ids_sha256 = _sha256_ordered_ids(corp_ids)
    texts_sha256 = _sha256_ordered_strings(embed_texts)
    prov_p = provenance_path if provenance_path is not None else emb_npy.with_suffix(".provenance.json")

    cos_check: Optional[Dict[str, Any]] = None
    if cluster_ids is not None and expected_cos_to_centroid is not None:
        cos_check = verify_cos_to_centroid_alignment(embs, cluster_ids, expected_cos_to_centroid)

    if prov_p.is_file():
        prov = json.loads(prov_p.read_text(encoding="utf-8"))
        if str(prov.get("embedding_npy_sha256") or "") != emb_sha256:
            raise ValueError(
                f"Embedding NPY SHA-256 mismatch vs provenance manifest {prov_p}: "
                f"actual={emb_sha256[:16]} expected={str(prov.get('embedding_npy_sha256'))[:16]} "
                "(stale or mutated embedding cache rejected fail-closed)."
            )
        if str(prov.get("ordered_sample_ids_sha256") or "") != ids_sha256:
            raise ValueError(
                f"Ordered sample_ids SHA-256 mismatch vs embedding provenance {prov_p}: "
                "corpus row order does not match embedding producer!"
            )
        rec_txt = prov.get("ordered_embed_texts_sha256")
        if rec_txt and str(rec_txt) != texts_sha256:
            raise ValueError(
                f"Ordered embed_texts SHA-256 mismatch vs embedding provenance {prov_p}: "
                "corpus text content changed since embeddings were computed!"
            )
        if prov.get("shape") and list(prov["shape"]) != [int(embs.shape[0]), int(embs.shape[1])]:
            raise ValueError(
                f"Embedding shape mismatch vs provenance {prov_p}: actual={list(embs.shape)} expected={prov['shape']}"
            )
        return {
            "status": "verified_against_provenance_manifest",
            "provenance_json_path": str(prov_p),
            "provenance_json_sha256": _sha256_file(prov_p),
            "embedding_npy_sha256": emb_sha256,
            "ordered_sample_ids_sha256": ids_sha256,
            "ordered_embed_texts_sha256": texts_sha256,
            "cos_to_centroid_check": cos_check,
        }

    if mint_via_spotcheck_k > 0:
        spot = _spotcheck_minilm_onnx_alignment(embs, embed_texts, k_samples=mint_via_spotcheck_k)
        minted = write_embedding_provenance(
            emb_npy,
            corp_ids,
            embed_texts,
            shape=embs.shape,
            dtype=str(embs.dtype),
            out_path=prov_p,
            producer="triple_depth_rebalance_v2_spotcheck_migration",
            extra={"minilm_onnx_spotcheck": spot, "cos_to_centroid_check": cos_check},
        )
        return {
            "status": "minted_and_verified_via_live_minilm_spotcheck",
            "provenance_json_path": str(minted),
            "provenance_json_sha256": _sha256_file(minted),
            "embedding_npy_sha256": emb_sha256,
            "ordered_sample_ids_sha256": ids_sha256,
            "ordered_embed_texts_sha256": texts_sha256,
            "minilm_onnx_spotcheck": spot,
            "cos_to_centroid_check": cos_check,
        }

    if require_provenance:
        raise FileNotFoundError(
            f"Missing embedding provenance manifest {prov_p}. "
            "Pass --mint-embedding-provenance-spotcheck 64 once to certify legacy cache via live MiniLM ONNX "
            "spot-check, or regenerate via producer."
        )

    return {
        "status": "unverified_provenance_bypassed",
        "provenance_json_path": None,
        "provenance_json_sha256": None,
        "embedding_npy_sha256": emb_sha256,
        "ordered_sample_ids_sha256": ids_sha256,
        "ordered_embed_texts_sha256": texts_sha256,
        "cos_to_centroid_check": cos_check,
    }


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


def _fit_spherical_kmeans_train_only(
    embs_train: np.ndarray,
    n_clusters: int = 128,
    *,
    n_iter: int = 25,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic spherical k-means fit STRICTLY on admitted training embeddings."""
    x = np.asarray(embs_train, dtype=np.float32)
    n, d = x.shape
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.maximum(norms, 1e-6)
    k = max(1, min(int(n_clusters), n))
    rng = np.random.default_rng(seed)
    init_idx = rng.choice(n, size=k, replace=False)
    centroids = x[init_idx].copy()
    labels = np.zeros(n, dtype=np.int32)
    block = 16384
    for _ in range(n_iter):
        changed = False
        for s0 in range(0, n, block):
            s1 = min(n, s0 + block)
            new_l = np.argmax(x[s0:s1] @ centroids.T, axis=1).astype(np.int32)
            if not np.array_equal(new_l, labels[s0:s1]):
                changed = True
                labels[s0:s1] = new_l
        for c in range(k):
            m = labels == c
            if m.any():
                mu = x[m].sum(axis=0, dtype=np.float64)
                nrm = float(np.linalg.norm(mu))
                if nrm > 1e-8:
                    centroids[c] = (mu / nrm).astype(np.float32)
        if not changed:
            break
    return labels, centroids


def _refit_upstream_train_only(
    embs: np.ndarray,
    prompts: Sequence[str],
    row_local_w_sys: np.ndarray,
    train_m: np.ndarray,
    *,
    n_clusters: int = 128,
    alpha_geo: float = 0.50,
    beta_tok: float = 0.35,
    weight_clip: Tuple[float, float] = (0.25, 4.0),
) -> Tuple[np.ndarray, np.ndarray]:
    """Refit spherical clusters, local density (`w_geo`), and token DF (`w_tok`) STRICTLY on `train_m`.

    Held-out rows NEVER enter centroids, cluster sizes, DF counts, or normalization.
    Returns `(cluster_ids_all, base_weights_train_only)` where held-out entries in `base_weights` are 0.0.
    """
    n = int(embs.shape[0])
    train_idx = np.flatnonzero(train_m)
    n_train = int(train_idx.size)
    k_eff = min(int(n_clusters), max(1, n_train // 4 if n_train >= 8 else 1))

    x_tr = np.asarray(embs[train_idx], dtype=np.float32)
    x_tr = x_tr / np.maximum(np.linalg.norm(x_tr, axis=1, keepdims=True), 1e-6)
    tr_labels, centroids = _fit_spherical_kmeans_train_only(x_tr, n_clusters=k_eff, n_iter=25, seed=42)

    # Assign all rows to frozen train centroids (held-out labels used only for descriptive audits)
    cids_all = np.zeros(n, dtype=np.int32)
    cids_all[train_idx] = tr_labels
    hold_idx = np.flatnonzero(~train_m)
    if hold_idx.size > 0:
        x_ho = np.asarray(embs[hold_idx], dtype=np.float32)
        x_ho = x_ho / np.maximum(np.linalg.norm(x_ho, axis=1, keepdims=True), 1e-6)
        cids_all[hold_idx] = np.argmax(x_ho @ centroids.T, axis=1).astype(np.int32)

    # Geometric density strictly on train rows
    c_sizes = np.bincount(tr_labels, minlength=k_eff).astype(np.float64)
    mean_sz = max(1.0, float(n_train) / max(1, k_eff))
    cos_tr = np.sum(x_tr * centroids[tr_labels], axis=1).astype(np.float64)
    local_density = np.maximum(0.05, (c_sizes[tr_labels] / mean_sz) * np.maximum(0.25, cos_tr))
    w_geo_tr = np.power(local_density, -float(alpha_geo))
    w_geo_tr /= max(1e-9, float(w_geo_tr.mean()))

    # Token DF rarity strictly on train rows (never reads held-out prompts!)
    w_df: collections.Counter[str] = collections.Counter()
    tr_words: List[List[str]] = []
    for i in train_idx:
        toks = list(dict.fromkeys(w.lower() for w in _WORD_RE.findall(str(prompts[int(i)] or ""))))
        tr_words.append(toks)
        for w in toks:
            w_df[w] += 1
    med_df = max(1.0, float(np.median(list(w_df.values()))) if w_df else 1.0)
    df_floor = min(25, max(1, n_train // 20))
    ref_idf = math.log((n_train + 10.0) / (max(float(df_floor), med_df) + 10.0))
    w_tok_tr = np.ones(n_train, dtype=np.float64)
    for j, toks in enumerate(tr_words):
        if not toks:
            w_tok_tr[j] = 0.85
            continue
        idfs = [math.log((n_train + 10.0) / (max(df_floor, w_df[w]) + 10.0)) for w in toks[:16]]
        mean_idf = sum(idfs) / len(idfs)
        w_tok_tr[j] = math.pow(max(0.25, mean_idf / max(0.5, ref_idf)), float(beta_tok))
    w_tok_tr /= max(1e-9, float(w_tok_tr.mean()))

    # Combine with purely row-local scarce-system multiplier (zero cross-row state)
    w_sys_tr = np.asarray(row_local_w_sys[train_idx], dtype=np.float64)
    raw_tr = np.clip(w_geo_tr * w_tok_tr * w_sys_tr, float(weight_clip[0]), float(weight_clip[1]))
    raw_tr /= max(1e-9, float(raw_tr.mean()))

    base_w_all = np.zeros(n, dtype=np.float32)
    base_w_all[train_idx] = raw_tr.astype(np.float32)
    return cids_all, base_w_all


def compute_exact_cluster_nn1(
    embs: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    active_mask: Optional[np.ndarray] = None,
    block_size: int = 2048,
) -> np.ndarray:
    """Compute exact intra-cluster nearest-neighbor cosine similarity (`nn1`) via BLAS.

    NOTE: Cluster-local NN1 is a bounded estimator (~15s for 417k x 384 on CPU); it does not rule
    out cross-cluster duplicates.
    When `active_mask` is provided (e.g. `train_m = ~is_holdout`), ONLY active rows participate
    as targets and candidate neighbors — inactive (held-out) rows are completely excluded from every
    similarity matrix and receive `0.0`.
    """
    n = int(embs.shape[0])
    nn1 = np.zeros(n, dtype=np.float32)
    act = np.ones(n, dtype=bool) if active_mask is None else np.asarray(active_mask, dtype=bool)
    if act.shape != (n,):
        raise ValueError(f"active_mask shape {act.shape} != ({n},)")

    unique_c = np.unique(cluster_ids[act]) if act.any() else np.array([], dtype=cluster_ids.dtype)
    for cid in unique_c:
        idx = np.flatnonzero(act & (cluster_ids == cid))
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
            sim = x[s0:s1] @ x.T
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
    """Upgrade weights with exact train-only `nn1` near-duplicate damping + mild aspect balancing.

    Every fitted statistic (aspect frequencies, real-photo re-anchoring, clipping, normalization)
    operates STRICTLY on `train_m = ~is_holdout`; held-out rows receive exact weight `0.0`.
    """
    n = int(base_weights.shape[0])
    hold_m = np.zeros(n, dtype=bool) if is_holdout is None else np.asarray(is_holdout, dtype=bool)
    train_m = ~hold_m
    n_train = int(train_m.sum())
    if n_train == 0:
        raise ValueError("All rows marked as holdout; zero training rows left to balance.")

    w = np.zeros(n, dtype=np.float64)
    w_tr = np.asarray(base_weights[train_m], dtype=np.float64).copy()

    # Axis 3: Smooth exponential near-duplicate redundancy damper strictly on train rows
    excess_tr = np.maximum(0.0, np.asarray(nn1_cos[train_m], dtype=np.float64) - float(dup_threshold))
    dup_mult_tr = np.maximum(float(dup_floor), np.exp(-float(dup_decay_k) * excess_tr))
    w_tr *= dup_mult_tr

    # Axis 4: Mild inverse-power aspect-ratio balancing computed strictly on train rows
    asp_train = [str(aspect_buckets[i]) for i in np.flatnonzero(train_m)]
    asp_counts = collections.Counter(asp_train)
    asp_arr_tr = np.array([max(1, asp_counts[a]) for a in asp_train], dtype=np.float64)
    asp_p_tr = asp_arr_tr / float(n_train)
    asp_mult_tr = np.power(np.maximum(asp_p_tr, 1e-6), -float(aspect_gamma))
    asp_mult_tr /= max(float(asp_mult_tr.mean()), 1e-8)
    w_tr *= asp_mult_tr

    # Re-anchor real CC0 photo share cleanly to target_real_photo_share strictly on train rows
    real_tr = np.asarray(is_real_photo[train_m], dtype=bool)
    syn_tr = ~real_tr
    if real_tr.any() and syn_tr.any() and 0.0 < float(target_real_photo_share) < 1.0:
        cur_real = float(w_tr[real_tr].sum())
        cur_syn = float(w_tr[syn_tr].sum())
        if cur_real > 0 and cur_syn > 0:
            tot = cur_real + cur_syn
            w_tr[real_tr] *= (float(target_real_photo_share) * tot) / cur_real
            w_tr[syn_tr] *= ((1.0 - float(target_real_photo_share)) * tot) / cur_syn

    # Normalize train weights to mean 1.0, clip tightly, re-normalize once; holdout stays exact 0.0
    w_tr /= max(float(w_tr.mean()), 1e-8)
    w_tr = np.clip(w_tr, float(weight_clip[0]), float(weight_clip[1]))
    w_tr /= max(float(w_tr.mean()), 1e-8)
    w[train_m] = w_tr
    w[hold_m] = 0.0

    # Train-only fit diagnostics
    n_eff = float((w_tr.sum() ** 2) / max(float((w_tr * w_tr).sum()), 1e-12))
    c_tr = cluster_ids[train_m]
    unique_c = np.unique(c_tr)
    c_raw = np.array([(c_tr == c).sum() for c in unique_c], dtype=np.float64)
    c_bal = np.array([w_tr[c_tr == c].sum() for c in unique_c], dtype=np.float64)
    h_raw, eff_c_raw = _norm_entropy_and_eff_k(c_raw)
    h_bal, eff_c_bal = _norm_entropy_and_eff_k(c_bal)

    asp_before_after = {}
    for a, cnt in sorted(asp_counts.items(), key=lambda kv: -kv[1]):
        mask_a = np.array([x == a for x in asp_train], dtype=bool)
        asp_before_after[a] = {
            "raw_train_pct": round(100.0 * cnt / max(1, n_train), 2),
            "balanced_v2_pct": round(100.0 * float(w_tr[mask_a].sum()) / max(1e-8, float(w_tr.sum())), 2),
            "mean_weight": round(float(w_tr[mask_a].mean()), 3),
        }

    diag = {
        "fit_scope": "admitted_train_rows_only",
        "nn1_estimator_note": "cluster_local_nn1_bounded_estimator; cross_cluster_duplicates_not_ruled_out",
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
            "weight_percentiles_p05_p25_p50_p75_p95": [
                round(float(x), 3) for x in np.percentile(w_tr, [5, 25, 50, 75, 95])
            ],
        },
        "cluster_balance": {
            "gini_raw_train": round(_gini(c_raw), 4),
            "gini_v2_train": round(_gini(c_bal), 4),
            "effective_clusters_raw_train": round(eff_c_raw, 1),
            "effective_clusters_v2_train": round(eff_c_bal, 1),
            "entropy_norm_raw_train": round(h_raw, 4),
            "entropy_norm_v2_train": round(h_bal, 4),
        },
        "real_photo_share_pct": {
            "raw_train": round(100.0 * float(real_tr.sum()) / max(1, n_train), 2),
            "balanced_v2_train": round(100.0 * float(w_tr[real_tr].sum()) / max(1e-8, float(w_tr.sum())), 2),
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
    embedding_provenance_json: Optional[Path] = None,
    require_embedding_provenance: bool = True,
    mint_embedding_provenance_spotcheck: int = 0,
    refit_upstream_on_holdout: bool = True,
    n_clusters_refit: int = 128,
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

    # 1. Fail-closed exact unique non-empty 1:1 ID join across ALL THREE Parquets
    corp_ids = _validate_unique_nonempty_ids(t_corp["sample_id"].to_pylist(), "corpus_text_columns")
    n = len(corp_ids)
    corp_splits = [str(x or "") for x in t_corp["split_name"].to_pylist()]

    sw1_names = set(t_sw1.schema.names)
    sw1_perm, sw1_exact_order = _align_table_by_exact_id(
        corp_ids,
        t_sw1["sample_id"].to_pylist(),
        "sample_weights_v1",
        target_splits=corp_splits,
        table_splits_raw=(t_sw1["split_name"].to_pylist() if "split_name" in sw1_names else None),
    )
    td_names = set(t_td.schema.names)
    td_perm, td_exact_order = _align_table_by_exact_id(
        corp_ids,
        t_td["sample_id"].to_pylist(),
        "triple_depth",
        target_splits=corp_splits,
        table_splits_raw=(t_td["split_name"].to_pylist() if "split_name" in td_names else None),
    )
    print(
        f"[REBAL-V2] Fail-closed 1:1 join VERIFIED: n={n:,} | sw1_exact_order={sw1_exact_order} | "
        f"td_exact_order={td_exact_order}",
        flush=True,
    )

    # Extract v1 columns STRICTLY via sw1_perm (never positional!)
    v1_cluster_ids = np.asarray(t_sw1["cluster_id"].to_numpy(zero_copy_only=False), dtype=np.int32)[sw1_perm]
    if "weight_balanced" in sw1_names:
        v1_weight_col = "weight_balanced"
    elif "sample_weight" in sw1_names:
        v1_weight_col = "sample_weight"
    else:
        raise KeyError("sample_weights.parquet missing both 'weight_balanced' and 'sample_weight'")
    v1_base_w = np.asarray(t_sw1[v1_weight_col].to_numpy(zero_copy_only=False), dtype=np.float32)[sw1_perm]
    v1_w_sys = (
        np.asarray(t_sw1["weight_sys"].to_numpy(zero_copy_only=False), dtype=np.float32)[sw1_perm]
        if "weight_sys" in sw1_names
        else np.ones(n, dtype=np.float32)
    )
    if "is_real_photo" in sw1_names:
        is_real = np.asarray(t_sw1["is_real_photo"].to_numpy(zero_copy_only=False), dtype=bool)[sw1_perm]
    else:
        is_real = np.array([sp in REAL_SPLIT_HINT for sp in corp_splits], dtype=bool)
    v1_cos_to_centroid = (
        np.asarray(t_sw1["cos_to_centroid"].to_numpy(zero_copy_only=False), dtype=np.float32)[sw1_perm]
        if "cos_to_centroid" in sw1_names
        else None
    )

    # 2. Fail-closed embedding NPY provenance & alignment check
    embed_texts = _build_embed_texts_from_corpus(t_corp)
    emb_prov_info = verify_embedding_provenance(
        emb_npy=emb_npy,
        embs=embs,
        corp_ids=corp_ids,
        embed_texts=embed_texts,
        provenance_path=embedding_provenance_json,
        require_provenance=require_embedding_provenance,
        mint_via_spotcheck_k=mint_embedding_provenance_spotcheck,
        cluster_ids=v1_cluster_ids,
        expected_cos_to_centroid=v1_cos_to_centroid,
    )

    # 3. Extract ID-aligned triple-depth metrics
    wf_q = np.asarray(t_td["wf_quick"].to_numpy(zero_copy_only=False), dtype=bool)[td_perm]
    wf_m = np.asarray(t_td["wf_medium"].to_numpy(zero_copy_only=False), dtype=bool)[td_perm]
    wf_d = np.asarray(t_td["wf_deep"].to_numpy(zero_copy_only=False), dtype=bool)[td_perm]
    opt_q = np.asarray(t_td["has_optics_quick"].to_numpy(zero_copy_only=False), dtype=bool)[td_perm]
    opt_m = np.asarray(t_td["has_optics_medium"].to_numpy(zero_copy_only=False), dtype=bool)[td_perm]
    opt_d = np.asarray(t_td["has_optics_deep"].to_numpy(zero_copy_only=False), dtype=bool)[td_perm]
    th_q = np.asarray(t_td["thoughts_quick"].to_numpy(zero_copy_only=False), dtype=np.int32)[td_perm]
    th_m = np.asarray(t_td["thoughts_medium"].to_numpy(zero_copy_only=False), dtype=np.int32)[td_perm]
    th_d = np.asarray(t_td["thoughts_deep"].to_numpy(zero_copy_only=False), dtype=np.int32)[td_perm]
    tok_q = np.asarray(t_td["tokens_quick"].to_numpy(zero_copy_only=False), dtype=np.int32)[td_perm]
    tok_m = np.asarray(t_td["tokens_medium"].to_numpy(zero_copy_only=False), dtype=np.int32)[td_perm]
    tok_d = np.asarray(t_td["tokens_deep"].to_numpy(zero_copy_only=False), dtype=np.int32)[td_perm]

    # 4. Dry-run audit of saturd4ym0rning sanitizer over raw corpus prompts
    prompts = [str(p or "") for p in t_corp["prompt"].to_pylist()]
    aspects = (
        [str(a or "4:3") for a in t_corp["aspect_bucket"].to_pylist()]
        if "aspect_bucket" in t_corp.schema.names
        else ["4:3"] * n
    )
    n_trigger_before = sum(1 for p in prompts if _TRIGGER_LEAK_RE.search(p))
    sanitized_prompts = [sanitize_training_prompt(p) for p in prompts]
    n_trigger_after = sum(1 for p in sanitized_prompts if _TRIGGER_LEAK_RE.search(p))
    if n_trigger_after != 0:
        raise RuntimeError(f"Sanitizer dry-run left {n_trigger_after} trigger tokens!")

    # 5. Wave C shard-0 integrity check (bmo Dec 22 check)
    wave_c_audit: Dict[str, Any] = {}
    td_shards = t_td["shard_path"].to_pylist()
    for sp_wc in ("wave_c_z_anime_clear", "wave_c_z_anime_distill8", "wave_c_z_cartoon_saturday"):
        idxs = [i for i, s in enumerate(corp_splits) if s == sp_wc]
        sh_counts = collections.Counter(td_shards[int(td_perm[i])] for i in idxs)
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

    # 6. Form holdout mask BEFORE ANY FITTING (clusters, token DF, NN1, aspect balance, anchoring)
    corp_id_set = set(corp_ids)
    hold_list: List[str] = []
    if holdout_ids is not None:
        raw_h = [str(x).strip() for x in holdout_ids if str(x).strip()]
        if raw_h:
            hold_list = _validate_unique_nonempty_ids(raw_h, "holdout_ids")
            unknown_h = [sid for sid in hold_list if sid not in corp_id_set]
            if unknown_h:
                raise ValueError(
                    f"holdout_ids contains {len(unknown_h)} IDs absent from corpus (examples={unknown_h[:5]})."
                )
    hold_set = set(hold_list)
    is_holdout = np.array([sid in hold_set for sid in corp_ids], dtype=bool)
    train_m = ~is_holdout

    if is_holdout.any() and refit_upstream_on_holdout:
        print(
            f"[REBAL-V2] Holdout active ({int(is_holdout.sum()):,} excluded) -> "
            "refitting clusters, w_geo, w_tok, and NN1 STRICTLY on admitted train rows...",
            flush=True,
        )
        fit_cluster_ids, fit_base_w = _refit_upstream_train_only(
            embs,
            prompts,
            v1_w_sys,
            train_m,
            n_clusters=n_clusters_refit,
        )
        upstream_fit_mode = "refit_strictly_on_train_rows"
    else:
        fit_cluster_ids = v1_cluster_ids
        fit_base_w = v1_base_w
        upstream_fit_mode = (
            "full_corpus_v1_no_holdout"
            if not is_holdout.any()
            else "v1_upstream_reused_nn1_and_axis4_train_only"
        )

    # Exact train-only cluster-local NN1 (held-out rows NEVER enter any similarity matrix!)
    print(
        f"[REBAL-V2] Computing exact train-only cluster-local nn1 on {int(train_m.sum()):,} admitted rows...",
        flush=True,
    )
    t_nn = time.monotonic()
    nn1_train = compute_exact_cluster_nn1(embs, fit_cluster_ids, active_mask=train_m)
    print(
        f"[REBAL-V2] Train-only nn1 done in {time.monotonic()-t_nn:.1f}s | "
        f"median={float(np.median(nn1_train[train_m])):.4f} | "
        f"ge092={100.0*float((nn1_train[train_m]>=0.92).mean()):.2f}% | "
        f"ge095={100.0*float((nn1_train[train_m]>=0.95).mean()):.2f}%",
        flush=True,
    )

    w_v2, fit_diag = compute_sample_weights_v2(
        base_weights=fit_base_w,
        cluster_ids=fit_cluster_ids,
        nn1_cos=nn1_train,
        aspect_buckets=aspects,
        is_real_photo=is_real,
        is_holdout=is_holdout,
    )
    fit_diag["upstream_fit_mode"] = upstream_fit_mode

    # Separate descriptive full-corpus NN1 audit (never feeds weights!)
    if is_holdout.any():
        nn1_full_desc = compute_exact_cluster_nn1(embs, v1_cluster_ids, active_mask=None)
    else:
        nn1_full_desc = nn1_train

    # Per-split descriptive summary comparing raw -> v1 -> v2 + triple-depth symmetry
    split_rows = collections.defaultdict(list)
    for i, sp in enumerate(corp_splits):
        split_rows[sp].append(i)

    by_split: List[Dict[str, Any]] = []
    tot_w1 = float(v1_base_w.sum())
    tot_w2 = float(w_v2[train_m].sum())
    for sp, idxs_list in sorted(split_rows.items(), key=lambda kv: -len(kv[1])):
        ii = np.array(idxs_list, dtype=np.int64)
        ii_tr = ii[train_m[ii]]
        by_split.append({
            "split": sp,
            "rows_total": int(ii.size),
            "rows_train": int(ii_tr.size),
            "raw_pct": round(100.0 * ii.size / n, 2),
            "v1_pct": round(100.0 * float(v1_base_w[ii].sum()) / max(tot_w1, 1e-8), 2),
            "v2_train_pct": round(100.0 * float(w_v2[ii_tr].sum()) / max(tot_w2, 1e-8), 2) if ii_tr.size else 0.0,
            "mean_w_v2_train": round(float(w_v2[ii_tr].mean()), 3) if ii_tr.size else 0.0,
            "pct_nn1_train_ge_095": round(100.0 * float((nn1_train[ii_tr] >= 0.95).mean()), 2) if ii_tr.size else 0.0,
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
        "split_name": pa.array(corp_splits, type=pa.string()),
        "aspect_bucket": pa.array(aspects, type=pa.string()),
        "cluster_id": pa.array(fit_cluster_ids, type=pa.int32()),
        "is_real_photo": pa.array(is_real, type=pa.bool_()),
        "is_holdout": pa.array(is_holdout, type=pa.bool_()),
        "nn1_train_cluster_cos": pa.array(nn1_train, type=pa.float32()),
        "nn1_full_descriptive_cos": pa.array(nn1_full_desc, type=pa.float32()),
        "sample_weight_v1": pa.array(v1_base_w, type=pa.float32()),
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

    # Cryptographic provenance manifest hashing ALL 4 input artifacts + ordered IDs & embed_texts
    manifest = {
        "schema_version": 2,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_rows": n,
        "train_rows": int(train_m.sum()),
        "holdout_excluded_n": int(is_holdout.sum()),
        "join_verification": {
            "exact_1to1_unique_nonempty_roster": True,
            "sw1_weight_column": v1_weight_col,
            "sw1_was_in_exact_corpus_order": sw1_exact_order,
            "triple_depth_was_in_exact_corpus_order": td_exact_order,
        },
        "ordered_sample_ids_sha256": emb_prov_info["ordered_sample_ids_sha256"],
        "ordered_embed_texts_sha256": emb_prov_info["ordered_embed_texts_sha256"],
        "embedding_provenance": emb_prov_info,
        "inputs": {
            "corpus_text_columns_parquet_sha256": _sha256_file(corpus_pq),
            "all_417k_triple_depth_parquet_sha256": _sha256_file(triple_depth_parquet),
            "sample_weights_v1_parquet_sha256": _sha256_file(sw_v1_pq),
            "minilm_l6_embeddings_fp16_npy_sha256": emb_prov_info["embedding_npy_sha256"],
            "embedding_provenance_json_sha256": emb_prov_info["provenance_json_sha256"],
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
        "train_fit_diagnostics": fit_diag,
        "full_corpus_descriptive_audit": {
            "scope": "descriptive_all_rows_including_holdout_not_used_for_weight_fitting",
            "nn1_full_median": round(float(np.median(nn1_full_desc)), 4),
            "nn1_full_ge_092_pct": round(100.0 * float((nn1_full_desc >= 0.92).mean()), 2),
            "nn1_full_ge_095_pct": round(100.0 * float((nn1_full_desc >= 0.95).mean()), 2),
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
            "prompt_sanitizer_dry_run_audit": {
                "scope": (
                    "dry_run_over_raw_corpus_prompt_column_only; "
                    "does_not_prove_downstream_trainer_consumption_or_sanitized_minilm_embeddings; "
                    "enforce_sanitize_prompt_text_at_cache_and_dataloader_input_boundary"
                ),
                "trigger_token": "saturd4ym0rning",
                "rows_with_trigger_before": n_trigger_before,
                "rows_with_trigger_after_dry_run": n_trigger_after,
            },
            "wave_c_shard0_integrity": wave_c_audit,
            "by_split": by_split,
        },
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
    ap.add_argument(
        "--holdout-ids-file",
        default="",
        help="Optional newline-separated sample_id file excluded BEFORE fitting (fails closed if missing/empty/unknown)",
    )
    ap.add_argument(
        "--embedding-provenance-json",
        default="",
        help="Optional explicit path to embedding provenance JSON (default: <emb>.provenance.json)",
    )
    ap.add_argument(
        "--mint-embedding-provenance-spotcheck",
        type=int,
        default=0,
        help="If >0 and provenance JSON is absent, certify legacy cache via live MiniLM ONNX spot-check on K rows and write provenance JSON",
    )
    args = ap.parse_args()

    h_ids: Optional[List[str]] = None
    if args.holdout_ids_file:
        corpus_pq = Path(args.balancer_dir) / "corpus_text_columns.parquet"
        corp_id_set = set(_validate_unique_nonempty_ids(pq.read_table(corpus_pq, columns=["sample_id"])["sample_id"].to_pylist(), "corpus_text_columns"))
        h_ids = load_holdout_ids_strict(Path(args.holdout_ids_file), corp_id_set)

    run_rebalance_v2(
        balancer_dir=Path(args.balancer_dir),
        triple_depth_parquet=Path(args.triple_depth_parquet),
        out_dir=Path(args.out_dir),
        holdout_ids=h_ids,
        embedding_provenance_json=(Path(args.embedding_provenance_json) if args.embedding_provenance_json else None),
        require_embedding_provenance=True,
        mint_embedding_provenance_spotcheck=int(args.mint_embedding_provenance_spotcheck),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
