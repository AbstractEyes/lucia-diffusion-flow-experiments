#!/usr/bin/env python3
"""Phase 1A Real CC0-1.0 & Owned Apache-2.0 Targeted Trait Miner (Runs on Host CPUs!).

Streams strictly verified `CC0-1.0` real photographs (ZERO extra limbs, ZERO two-headed hikers,
ZERO dog-headed humans!) + already-owned `Apache-2.0` Wave 9 / SynthEdit high-res hands & portraits
into `/workspace/datasets/core_v2_1_traits/` with full dedup against existing Core v2 shards:

  1. `v21_megalith_cc0_traits`       (target 45,000 | Spawning/megalith-cc0, strict CC0-1.0)
  2. `v21_pd12m_cc0_traits`          (target 25,000 | Spawning/PD12M/metadata/*.parquet, strict CC0-1.0)
  3. `v21_pxhere_cc0_traits`         (target 10,000 | nyuuzyou/pxhere, uploaded<=2018 + EXIF anti-AI)
  4. `v21_owned_apache_wave9_synth`  (target  8,000 | AbstractPhil/qwen-image-edit-extractions-prep Wave 9 + SynthEdit dst)

Explicitly stratifies real CC0 caption mining toward our Phase 0 + 2x Zoom weaknesses:
  - `hands_crafts`     (35%): hands, fingers, holding, guitar/piano/violin, pottery, writing, cooking, crafts
  - `fullbody_poses`   (30%): full body, crouching, kneeling, jumping, running, dancing, sitting, yoga, sports
  - `multi_person`     (20%): two people, friends, couple, coworkers, family, group, person with dog/cat
  - `diverse_portraits`(15%): diverse ages/ethnicities/skin tones, freckles, glasses, wheelchair, tattoo, signs

Writes appendable zstd WebP Parquets (`shard_XXXXX.parquet`, 1,000 rows/shard) with SHA-256 readback,
automatic 24-tile visual audit sheets (`_audit_sheet_24.png`), and `_DONE.json` markers.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gc
import io
import json
import os
import re
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
_CORE_V2_DIR = _SCRIPTS_DIR / "core_v2_factory"
for _p in (str(_SCRIPTS_DIR.parent / "src"), str(_SCRIPTS_DIR), str(_CORE_V2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pack_real_rebalance import (  # noqa: E402
    _AppendableShardWriter,
    _fetch_and_prepare_s3_photo,
    _load_existing_megalith_v2_crop_ids,
    _load_existing_pd12m_ids_and_dhashes,
    caption_passes_modern_photo_text_gate,
    is_strict_cc0_license_url,
    passes_real_photo_visual_gate,
    pxhere_passes_anti_ai_meta,
)
from pack_wave_b import (  # noqa: E402
    _dl_ephemeral,
    _encode_webp,
    _hf_token,
    _release_mem,
    _safe_rm,
)
from wave_b_specs import compute_dhash64  # noqa: E402

# --------------------------------------------------------------------------- Targeted Phase 0 Trait Regexes

HUMAN_ANCHOR_RE = re.compile(
    r"\b(person|people|man|woman|men|women|adult|player|musician|dancer|runner|athlete|chef|artist|worker|"
    r"carpenter|painter|student|teacher|farmer|gardener|cyclist|hiker|climber|singer|pianist|guitarist|"
    r"portrait|face|hand|hands|finger|fingers|couple|friends|family|team|crowd|smiling|standing|sitting|"
    r"walking|running|jumping|crouching|kneeling|holding|wearing|wheelchair)\b",
    re.IGNORECASE,
)

# Reject non-adult/child keywords up front to respect strict Age-23+ Adult Floor on portrait/human mining
MINOR_REJECT_RE = re.compile(
    r"\b(baby|toddler|infant|newborn|child|children|kid|kids|boy|boys|girl|girls|teen|teenager|"
    r"schoolboy|schoolgirl|preschool|kindergarten|adolescent|youth|minor|elementary\s+school)\b",
    re.IGNORECASE,
)

HANDS_CRAFTS_RE = re.compile(
    r"\b(hands?\b|fingers?\b|holding\s+a|gripping|grasping|pointing|waving|clapping|pouring|chopping|"
    r"writing|drawing|painting|sculpting|typing|keyboard|guitar|violin|cello|piano|flute|trumpet|drum|"
    r"pottery|ceramics|carpentry|woodworking|sewing|knitting|crochet|cooking|baking|kneading|coffee\s+cup|"
    r"teacup|mug|paintbrush|hammer|wrench|scissors|camera\s+in\s+hand|bouquet|book\s+in\s+hand|crafting)\b",
    re.IGNORECASE,
)

FULLBODY_POSE_RE = re.compile(
    r"\b(full[\s-]body|standing|walking|running|sprinting|jogging|jumping|leaping|mid[\s-]air|dancing|"
    r"ballet|crouching|kneeling|squatting|sitting|seated|cross[\s-]legged|reclining|lying\s+on|lounging|"
    r"climbing|hiking|yoga|stretching|acrobatics|martial\s+arts|tennis|basketball|soccer|skateboard|"
    r"surfing|rowing|cycling|reaching\s+up|arms\s+crossed|looking\s+over\s+shoulder|back\s+view|profile)\b",
    re.IGNORECASE,
)

MULTI_PERSON_RE = re.compile(
    r"\b(two\s+(people|men|women|friends|adults|musicians|dancers|workers|athletes)|three\s+(people|men|women|friends)|"
    r"couple|friends|coworkers|colleagues|group\s+of\s+(people|friends|adults)|talking\s+together|"
    r"working\s+together|walking\s+together|side\s+by\s+side|shaking\s+hands|hugging|conversing|"
    r"man\s+and\s+(a\s+)?woman|woman\s+and\s+(a\s+)?man|with\s+(a|her|his)\s+(dog|cat|puppy|kitten))\b",
    re.IGNORECASE,
)

DIVERSE_PORTRAIT_NICHE_RE = re.compile(
    r"\b(portrait|headshot|close[\s-]up|freckles|glasses|eyeglasses|sunglasses|beard|elderly|senior|"
    r"wrinkles|silver\s+hair|tattoo|scar|wheelchair|prosthetic|afro|braids|dreadlocks|locs|turban|sari|"
    r"hijab|kimono|african|black\s+(man|woman)|indian|south\s+asian|asian|hispanic|latino|latina|"
    r"middle\s+eastern|caucasian|european|indigenous|neon\s+sign|storefront\s+sign|chalkboard\s+sign)\b",
    re.IGNORECASE,
)

V21_REAL_BUCKET_SHARES: Dict[str, float] = {
    "hands_crafts": 0.35,
    "fullbody_poses": 0.30,
    "multi_person": 0.20,
    "diverse_portraits": 0.15,
}


def classify_v21_real_trait_bucket(caption: str) -> Optional[str]:
    """Return targeted v2.1 trait bucket if caption passes human/adult/modern filter, else None."""
    txt = str(caption or "").strip()
    if not txt or len(txt) < 12:
        return None
    if MINOR_REJECT_RE.search(txt):
        return None
    if not caption_passes_modern_photo_text_gate(txt, reject_bw=True):
        return None
    if not HUMAN_ANCHOR_RE.search(txt):
        # Also allow crisp storefront/neon sign shots into diverse_portraits bucket
        if re.search(r"\b(neon\s+sign|storefront\s+sign|bakery\s+sign|chalkboard\s+menu)\b", txt, re.IGNORECASE):
            return "diverse_portraits"
        return None
    if HANDS_CRAFTS_RE.search(txt):
        return "hands_crafts"
    if MULTI_PERSON_RE.search(txt):
        return "multi_person"
    if FULLBODY_POSE_RE.search(txt):
        return "fullbody_poses"
    if DIVERSE_PORTRAIT_NICHE_RE.search(txt):
        return "diverse_portraits"
    return None


def _load_existing_source_ids(dirs: Sequence[Path]) -> Tuple[Set[str], Set[int]]:
    sids: Set[str] = set()
    dhs: Set[int] = set()
    for d in dirs:
        if not d.is_dir():
            continue
        for pq_p in sorted(d.glob("*.parquet")):
            try:
                pf = pq.ParquetFile(pq_p)
                cols = [c for c in ("source_id", "sample_id", "dhash64") if c in pf.schema.names]
                if not cols:
                    continue
                t = pf.read(columns=cols)
                for c in ("source_id", "sample_id"):
                    if c in cols:
                        for v in t[c].to_pylist():
                            if v:
                                sids.add(str(v))
                if "dhash64" in cols:
                    for v in t["dhash64"].to_pylist():
                        if v:
                            try:
                                dhs.add(int(str(v), 16))
                            except ValueError:
                                pass
            except Exception:
                pass
    return sids, dhs


def _should_stop(stop_file: Optional[Path]) -> bool:
    return bool(stop_file is not None and stop_file.is_file())


# --------------------------------------------------------------------------- 1. Megalith-CC0 Targeted Trait Miner

def mine_megalith_v21_traits(
    dst_root: Path,
    core_v2_dir: Path,
    tmp_root: Path,
    *,
    quota: int = 45000,
    workers: int = 24,
    stop_file: Optional[Path] = None,
) -> Dict[str, Any]:
    ds = "v21_megalith_cc0_traits"
    done_p = dst_root / ds / "_DONE.json"
    if done_p.is_file():
        rec = json.loads(done_p.read_text(encoding="utf-8"))
        if int(rec.get("total_rows", 0)) >= int(quota * 0.95):
            print(f"[SKIP] {ds} already complete ({rec.get('total_rows'):,} rows).", flush=True)
            return rec

    wr = _AppendableShardWriter(ds, dst_root / ds, tmp_root / "out_mega", rows_per_shard=1000)
    excl_ids, excl_dhs = _load_existing_source_ids([core_v2_dir / "megalith_cc0_v2", core_v2_dir / "megalith_cc0_v3"])
    wr.dhashes.update(excl_dhs)
    print(f"[{ds}] Dedup loaded: {len(excl_ids):,} existing IDs, {len(excl_dhs):,} dhashes | resume={wr.total_rows:,}", flush=True)

    rem_quota = max(0, int(quota) - wr.total_rows)
    if rem_quota == 0:
        return wr.finalize("v21", {"resumed_complete": True})

    bucket_caps = {k: int(round(rem_quota * frac)) for k, frac in V21_REAL_BUCKET_SHARES.items()}
    bucket_caps["hands_crafts"] += max(0, rem_quota - sum(bucket_caps.values()))
    bucket_counts = collections.Counter()
    rejected = collections.Counter()
    seen_hashes: Set[str] = set()

    parts = [f"megalith-cc0.part{i:02d}.parquet" for i in range(0, 9)]
    want_cols = ["id", "url", "caption", "width", "height", "hash", "license", "aesthetic_score", "aesthetic_crop_id"]
    chunk_sz = max(24, min(48, int(workers) * 2))

    with concurrent.futures.ThreadPoolExecutor(max_workers=int(workers)) as ex:
        for p_name in parts:
            if wr.new_rows >= rem_quota or _should_stop(stop_file):
                break
            lp = _dl_ephemeral("Spawning/megalith-cc0", p_name, tmp_root / "dl_mega")
            pf = pq.ParquetFile(lp)
            print(f"[{ds}] Scanning {p_name} ({pf.metadata.num_rows:,} rows) | target_rem={rem_quota:,} | caps={bucket_caps}", flush=True)
            for rb in pf.iter_batches(batch_size=4096, columns=want_cols):
                if wr.new_rows >= rem_quota or _should_stop(stop_file):
                    break
                cands: List[Tuple[Dict[str, Any], str]] = []
                for r in rb.to_pylist():
                    if not is_strict_cc0_license_url(r.get("license")):
                        rejected["license"] += 1
                        continue
                    cid = str(r.get("aesthetic_crop_id") or "")
                    rid = str(r.get("id") or r.get("hash") or "")
                    sid_pre = cid or rid
                    if (cid and cid in excl_ids) or (sid_pre and (sid_pre in excl_ids or sid_pre in wr.seen_source_ids)):
                        rejected["dedup"] += 1
                        continue
                    h_val = str(r.get("hash") or "")
                    if h_val and h_val in seen_hashes:
                        continue
                    w0, h0 = int(r.get("width") or 0), int(r.get("height") or 0)
                    short_s, long_s = min(w0, h0), max(w0, h0)
                    if short_s < 896 or (float(long_s) / max(1.0, float(short_s))) > 2.0:
                        rejected["res_ar"] += 1
                        continue
                    if float(r.get("aesthetic_score") or 0.0) < 6.5:
                        rejected["aesthetic"] += 1
                        continue
                    cap_s = str(r.get("caption") or "").strip()
                    bkt = classify_v21_real_trait_bucket(cap_s)
                    if bkt is None:
                        rejected["non_trait"] += 1
                        continue
                    if bucket_counts[bkt] >= bucket_caps[bkt]:
                        continue
                    url = str(r.get("url") or "").strip()
                    if not url.startswith("http"):
                        continue
                    if h_val:
                        seen_hashes.add(h_val)
                    cands.append((r, bkt))

                for ci in range(0, len(cands), chunk_sz):
                    if wr.new_rows >= rem_quota or _should_stop(stop_file):
                        break
                    chunk = cands[ci : ci + chunk_sz]
                    need_thumb = len(wr.audit_tiles) < 24 and not (wr.dst_dir / "_audit_sheet_24.png").is_file()
                    futs = [
                        ex.submit(
                            _fetch_and_prepare_s3_photo,
                            r["url"],
                            min_short_side=896,
                            max_aspect=2.0,
                            reject_white_document=True,
                            min_sharpness=4.5,
                            max_side=wr.max_side,
                            webp_q=wr.webp_q,
                            make_thumb=need_thumb,
                        )
                        for r, _ in chunk
                    ]
                    for (r, bkt), fut in zip(chunk, futs):
                        ok, why, webp_b, w, h, dh, thumb = fut.result()
                        if wr.new_rows >= rem_quota or bucket_counts[bkt] >= bucket_caps[bkt]:
                            if thumb is not None:
                                thumb.close()
                            continue
                        if not ok or webp_b is None:
                            rejected[why] += 1
                            if thumb is not None:
                                thumb.close()
                            continue
                        rid = str(r.get("id") or r.get("hash") or "")
                        if wr.add_encoded(
                            sample_id=f"v21_mega_{rid[:20]}",
                            source="megalith_cc0_whole",
                            source_id=str(r.get("aesthetic_crop_id") or rid),
                            source_url=str(r.get("url") or ""),
                            license_tier="cc0_cdla",
                            license_str="CC0-1.0",
                            webp_b=webp_b,
                            w=w,
                            h=h,
                            dh=dh,
                            thumb=thumb,
                            val_fraction=0.01,
                            helper_caption=str(r.get("caption") or ""),
                            gap_bucket=bkt,
                        ):
                            bucket_counts[bkt] += 1
                        else:
                            rejected["dhash_dup"] += 1
            del pf
            _safe_rm(lp)
            _release_mem()
            print(f"[{ds}] Done {p_name} | new={wr.new_rows:,}/{rem_quota:,} | buckets={dict(bucket_counts)}", flush=True)

    if _should_stop(stop_file) and wr.total_rows < int(quota * 0.95):
        wr.flush()
        wr._write_audit_sheet_if_ready()
        print(f"[{ds}] Graceful early stop flushed total={wr.total_rows:,}/{quota:,} (resumable).", flush=True)
        return {"dataset": ds, "total_rows": wr.total_rows, "new_rows": wr.new_rows, "stopped_early": True, "buckets": dict(bucket_counts)}
    return wr.finalize("v21", {"buckets": dict(bucket_counts), "rejected": dict(rejected)})


# --------------------------------------------------------------------------- 2. PD12M Pure CC0-1.0 Targeted Trait Miner

def mine_pd12m_v21_traits(
    dst_root: Path,
    core_v2_dir: Path,
    tmp_root: Path,
    *,
    quota: int = 25000,
    workers: int = 24,
    stop_file: Optional[Path] = None,
) -> Dict[str, Any]:
    ds = "v21_pd12m_cc0_traits"
    done_p = dst_root / ds / "_DONE.json"
    if done_p.is_file():
        rec = json.loads(done_p.read_text(encoding="utf-8"))
        if int(rec.get("total_rows", 0)) >= int(quota * 0.95):
            print(f"[SKIP] {ds} already complete ({rec.get('total_rows'):,} rows).", flush=True)
            return rec

    wr = _AppendableShardWriter(ds, dst_root / ds, tmp_root / "out_pd12m", rows_per_shard=1000)
    excl_sids, excl_dhs = _load_existing_pd12m_ids_and_dhashes(core_v2_dir)
    wr.dhashes.update(excl_dhs)
    rem_quota = max(0, int(quota) - wr.total_rows)
    if rem_quota == 0:
        return wr.finalize("v21", {"resumed_complete": True})

    bucket_caps = {k: int(round(rem_quota * frac)) for k, frac in V21_REAL_BUCKET_SHARES.items()}
    bucket_caps["fullbody_poses"] += max(0, rem_quota - sum(bucket_caps.values()))
    bucket_counts = collections.Counter()
    rejected = collections.Counter()
    seen_hashes: Set[str] = set()
    want_cols = ["id", "url", "caption", "width", "height", "hash", "license", "source"]
    chunk_sz = max(24, min(48, int(workers) * 2))

    # Allowed photographic PD12M sources (strictly skip iNaturalist bugs/plants & museum scans)
    bad_sources = {"inaturalist", "smithsonian", "metropolitan museum of art", "national gallery of art", "europeana"}

    with concurrent.futures.ThreadPoolExecutor(max_workers=int(workers)) as ex:
        for si in range(0, 125):
            if wr.new_rows >= rem_quota or _should_stop(stop_file):
                break
            rpath = f"metadata/pd12m.{si:03d}.parquet"
            try:
                lp = _dl_ephemeral("Spawning/PD12M", rpath, tmp_root / "dl_pd12m")
                pf = pq.ParquetFile(lp)
            except Exception:
                rejected["dl_err"] += 1
                continue

            for rb in pf.iter_batches(batch_size=4096, columns=want_cols):
                if wr.new_rows >= rem_quota or _should_stop(stop_file):
                    break
                cands: List[Tuple[Dict[str, Any], str]] = []
                for r in rb.to_pylist():
                    src_l = str(r.get("source") or "").strip().lower()
                    if src_l in bad_sources:
                        continue
                    if not is_strict_cc0_license_url(r.get("license")):
                        rejected["license_non_cc0"] += 1
                        continue
                    rid = str(r.get("id") or "")
                    h_val = str(r.get("hash") or "")
                    if (rid and (rid in excl_sids or rid in wr.seen_source_ids)) or (h_val and (h_val in excl_sids or h_val in seen_hashes)):
                        rejected["dedup"] += 1
                        continue
                    try:
                        w0, h0 = int(str(r.get("width") or "0")), int(str(r.get("height") or "0"))
                    except ValueError:
                        continue
                    short_s, long_s = min(w0, h0), max(w0, h0)
                    if short_s < 896 or (float(long_s) / max(1.0, float(short_s))) > 2.0:
                        continue
                    cap_s = str(r.get("caption") or "").strip()
                    bkt = classify_v21_real_trait_bucket(cap_s)
                    if bkt is None or bucket_counts[bkt] >= bucket_caps[bkt]:
                        continue
                    url = str(r.get("url") or "").strip()
                    if not url.startswith("http"):
                        continue
                    if h_val:
                        seen_hashes.add(h_val)
                    cands.append((r, bkt))

                for ci in range(0, len(cands), chunk_sz):
                    if wr.new_rows >= rem_quota or _should_stop(stop_file):
                        break
                    chunk = cands[ci : ci + chunk_sz]
                    need_thumb = len(wr.audit_tiles) < 24 and not (wr.dst_dir / "_audit_sheet_24.png").is_file()
                    futs = [
                        ex.submit(
                            _fetch_and_prepare_s3_photo,
                            r["url"],
                            min_short_side=896,
                            max_aspect=2.0,
                            reject_white_document=True,
                            min_sharpness=4.5,
                            max_side=wr.max_side,
                            webp_q=wr.webp_q,
                            make_thumb=need_thumb,
                        )
                        for r, _ in chunk
                    ]
                    for (r, bkt), fut in zip(chunk, futs):
                        ok, why, webp_b, w, h, dh, thumb = fut.result()
                        if wr.new_rows >= rem_quota or bucket_counts[bkt] >= bucket_caps[bkt]:
                            if thumb is not None:
                                thumb.close()
                            continue
                        if not ok or webp_b is None:
                            rejected[why] += 1
                            if thumb is not None:
                                thumb.close()
                            continue
                        rid = str(r.get("id") or r.get("hash") or "")
                        if wr.add_encoded(
                            sample_id=f"v21_pd12m_{rid[:20]}",
                            source=f"pd12m_cc0_{str(r.get('source') or 'web').lower().replace(' ', '_')[:16]}",
                            source_id=rid,
                            source_url=str(r.get("url") or ""),
                            license_tier="cc0_cdla",
                            license_str="CC0-1.0",
                            webp_b=webp_b,
                            w=w,
                            h=h,
                            dh=dh,
                            thumb=thumb,
                            val_fraction=0.01,
                            helper_caption=str(r.get("caption") or ""),
                            gap_bucket=bkt,
                        ):
                            bucket_counts[bkt] += 1
                        else:
                            rejected["dhash_dup"] += 1
            del pf
            _safe_rm(lp)
            _release_mem()
            if (si + 1) % 10 == 0 or wr.new_rows >= rem_quota:
                print(f"[{ds}] Scanned {si+1}/125 | new={wr.new_rows:,}/{rem_quota:,} | buckets={dict(bucket_counts)}", flush=True)

    if _should_stop(stop_file) and wr.total_rows < int(quota * 0.95):
        wr.flush()
        wr._write_audit_sheet_if_ready()
        print(f"[{ds}] Graceful early stop flushed total={wr.total_rows:,}/{quota:,} (resumable).", flush=True)
        return {"dataset": ds, "total_rows": wr.total_rows, "new_rows": wr.new_rows, "stopped_early": True, "buckets": dict(bucket_counts)}
    return wr.finalize("v21", {"buckets": dict(bucket_counts), "rejected": dict(rejected)})


# --------------------------------------------------------------------------- 3. PxHere Pure CC0 Anti-AI Miner

def mine_pxhere_v21_traits(
    dst_root: Path,
    core_v2_dir: Path,
    tmp_root: Path,
    *,
    quota: int = 10000,
    stop_file: Optional[Path] = None,
) -> Dict[str, Any]:
    """Mine untouched `nyuuzyou/pxhere` tar archives strictly passing uploaded<=2018 + EXIF anti-AI + trait filter."""
    from huggingface_hub import HfApi

    ds = "v21_pxhere_cc0_traits"
    done_p = dst_root / ds / "_DONE.json"
    if done_p.is_file():
        rec = json.loads(done_p.read_text(encoding="utf-8"))
        if int(rec.get("total_rows", 0)) >= int(quota * 0.90):
            print(f"[SKIP] {ds} already complete ({rec.get('total_rows'):,} rows).", flush=True)
            return rec

    wr = _AppendableShardWriter(ds, dst_root / ds, tmp_root / "out_pxh", rows_per_shard=1000)
    excl_sids, excl_dhs = _load_existing_source_ids([core_v2_dir / "pxhere_cc0_v2", core_v2_dir / "pxhere_cc0_v3"])
    wr.dhashes.update(excl_dhs)
    rem_quota = max(0, int(quota) - wr.total_rows)
    if rem_quota == 0:
        return wr.finalize("v21", {"resumed_complete": True})

    api = HfApi(token=_hf_token() or None)
    all_tars = sorted(f for f in api.list_repo_files("nyuuzyou/pxhere", repo_type="dataset") if f.endswith(".tar"))
    # Stride across higher-index untouched tars (offset 8..end first, then fill)
    ordered_tars = [t for i, t in enumerate(all_tars) if (i % 10) in (4, 8, 9)] + [t for i, t in enumerate(all_tars) if (i % 10) not in (4, 8, 9)]
    bucket_counts = collections.Counter()
    rejected = collections.Counter()

    for tar_rel in ordered_tars:
        if wr.new_rows >= rem_quota or _should_stop(stop_file):
            break
        try:
            lp = _dl_ephemeral("nyuuzyou/pxhere", tar_rel, tmp_root / "dl_pxh")
        except Exception:
            rejected["dl_err"] += 1
            continue
        try:
            with tarfile.open(lp, "r") as tf:
                members = tf.getmembers()
                metas: Dict[str, Dict[str, Any]] = {}
                img_members: Dict[str, tarfile.TarInfo] = {}
                for m in members:
                    if not m.isfile():
                        continue
                    stem = Path(m.name).stem
                    if m.name.endswith(".json"):
                        try:
                            metas[stem] = json.loads(tf.extractfile(m).read().decode("utf-8", errors="ignore"))
                        except Exception:
                            pass
                    elif m.name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                        img_members[stem] = m

                for stem, m_img in img_members.items():
                    if wr.new_rows >= rem_quota or _should_stop(stop_file):
                        break
                    meta = metas.get(stem, {})
                    if not pxhere_passes_anti_ai_meta(meta, max_upload_year=2018):
                        rejected["anti_ai_meta"] += 1
                        continue
                    sid = str(meta.get("id") or stem)
                    if sid in excl_sids or sid in wr.seen_source_ids:
                        rejected["dedup"] += 1
                        continue
                    tags_s = " ".join(meta.get("tags") or []) if isinstance(meta.get("tags"), list) else str(meta.get("tags") or "")
                    cap_s = f"{meta.get('title') or ''} {tags_s}".strip()
                    bkt = classify_v21_real_trait_bucket(cap_s)
                    if bkt is None:
                        rejected["non_trait"] += 1
                        continue
                    try:
                        raw = tf.extractfile(m_img).read()
                        with Image.open(io.BytesIO(raw)) as im0:
                            im0.load()
                            im = im0.convert("RGB")
                        ok, why = passes_real_photo_visual_gate(im, min_short_side=896, max_aspect=2.0, min_sharpness=4.5)
                        if not ok:
                            rejected[f"vis_{why}"] += 1
                            continue
                        dh = compute_dhash64(im)
                        webp_b, w, h = _encode_webp(im, max_side=wr.max_side, quality=wr.webp_q)
                        need_thumb = len(wr.audit_tiles) < 24 and not (wr.dst_dir / "_audit_sheet_24.png").is_file()
                        thumb = None
                        if need_thumb:
                            thumb = im.copy()
                            thumb.thumbnail((320, 320), Image.LANCZOS)
                        if wr.add_encoded(
                            sample_id=f"v21_pxh_{sid[:20]}",
                            source="pxhere_cc0_real",
                            source_id=sid,
                            source_url=str(meta.get("url") or ""),
                            license_tier="cc0_cdla",
                            license_str="CC0-1.0",
                            webp_b=webp_b,
                            w=w,
                            h=h,
                            dh=dh,
                            thumb=thumb,
                            val_fraction=0.01,
                            helper_caption=cap_s,
                            gap_bucket=bkt,
                        ):
                            bucket_counts[bkt] += 1
                        else:
                            rejected["dhash_dup"] += 1
                    except Exception:
                        rejected["decode_err"] += 1
        finally:
            _safe_rm(lp)
            _release_mem()
        if wr.new_rows % 500 < 50:
            print(f"[{ds}] Processed {tar_rel} | new={wr.new_rows:,}/{rem_quota:,} | buckets={dict(bucket_counts)}", flush=True)

    if _should_stop(stop_file) and wr.total_rows < int(quota * 0.90):
        wr.flush()
        wr._write_audit_sheet_if_ready()
        print(f"[{ds}] Graceful early stop flushed total={wr.total_rows:,}/{quota:,} (resumable).", flush=True)
        return {"dataset": ds, "total_rows": wr.total_rows, "new_rows": wr.new_rows, "stopped_early": True, "buckets": dict(bucket_counts)}
    return wr.finalize("v21", {"buckets": dict(bucket_counts), "rejected": dict(rejected)})


# --------------------------------------------------------------------------- 4. Owned Apache-2.0 Wave 9 & SynthEdit Ingest

def mine_owned_apache_wave9_synthedit(
    dst_root: Path,
    tmp_root: Path,
    *,
    quota: int = 8000,
    stop_file: Optional[Path] = None,
) -> Dict[str, Any]:
    """Ingest clean high-res Apache-2.0 images from our own `RE_wave9_*` and `AbstractPhil/synth-edit` splits."""
    from huggingface_hub import HfApi

    ds = "v21_owned_apache_wave9_synth"
    done_p = dst_root / ds / "_DONE.json"
    if done_p.is_file():
        rec = json.loads(done_p.read_text(encoding="utf-8"))
        if int(rec.get("total_rows", 0)) >= int(quota * 0.80):
            print(f"[SKIP] {ds} already complete ({rec.get('total_rows'):,} rows).", flush=True)
            return rec

    wr = _AppendableShardWriter(ds, dst_root / ds, tmp_root / "out_owned", rows_per_shard=1000)
    rem_quota = max(0, int(quota) - wr.total_rows)
    if rem_quota == 0:
        return wr.finalize("v21", {"resumed_complete": True})

    api = HfApi(token=_hf_token() or None)
    counts = collections.Counter()

    # Source A: Completed Wave 9 high-res Apache-2.0 hands/portraits/poses in qwen-image-edit-extractions-prep
    w9_repo = "AbstractPhil/qwen-image-edit-extractions-prep"
    want_prefixes = (
        "extractions/relational_edit_v1/RE_wave9_p4_real_hands_crafts",
        "extractions/relational_edit_v1/RE_wave9_p4_real_portrait_grooming",
        "extractions/relational_edit_v1/RE_wave9_p2_anime_dynamic_poses",
        "extractions/relational_edit_v1/RE_wave9_p2_anime_grooming_identity",
        "extractions/relational_edit_v1/RE_wave9_p4_real_object_align",
        "extractions/relational_edit_v1/RE_wave9_p4_real_street_weather",
    )
    try:
        all_w9 = api.list_repo_files(w9_repo, repo_type="dataset")
        w9_pqs = sorted(f for f in all_w9 if f.endswith(".parquet") and any(f.startswith(p) for p in want_prefixes))
        print(f"[{ds}] Found {len(w9_pqs)} Wave 9 trait parquets in {w9_repo}", flush=True)
    except Exception as exc:
        print(f"[{ds} warn] Wave 9 list failed: {exc}", flush=True)
        w9_pqs = []

    for rpq in w9_pqs:
        if wr.new_rows >= rem_quota or _should_stop(stop_file):
            break
        try:
            lp = _dl_ephemeral(w9_repo, rpq, tmp_root / "dl_owned")
            tbl = pq.read_table(lp)
            names = set(tbl.schema.names)
            img_cols = [c for c in ("dst_image_webp", "src_image_webp", "image_webp", "target_image", "source_image") if c in names]
            for i in range(tbl.num_rows):
                if wr.new_rows >= rem_quota or _should_stop(stop_file):
                    break
                for ic in img_cols:
                    raw = tbl[ic][i].as_py()
                    if isinstance(raw, dict) and "bytes" in raw:
                        raw = raw["bytes"]
                    if not isinstance(raw, (bytes, bytearray)) or len(raw) < 1024:
                        continue
                    try:
                        with Image.open(io.BytesIO(raw)) as im0:
                            im0.load()
                            im = im0.convert("RGB")
                        if min(im.size) < 768:
                            continue
                        dh = compute_dhash64(im)
                        webp_b, w, h = _encode_webp(im, max_side=wr.max_side, quality=wr.webp_q)
                        need_thumb = len(wr.audit_tiles) < 24 and not (wr.dst_dir / "_audit_sheet_24.png").is_file()
                        thumb = None
                        if need_thumb:
                            thumb = im.copy()
                            thumb.thumbnail((320, 320), Image.LANCZOS)
                        sid = f"w9_{Path(rpq).stem}_{i}_{ic[:3]}"
                        if wr.add_encoded(
                            sample_id=f"v21_{sid[:26]}",
                            source="owned_wave9_qwen_apache",
                            source_id=sid,
                            source_url=f"hf://{w9_repo}/{rpq}",
                            license_tier="apache_2_0",
                            license_str="Apache-2.0",
                            webp_b=webp_b,
                            w=w,
                            h=h,
                            dh=dh,
                            thumb=thumb,
                            val_fraction=0.01,
                            helper_caption=str(tbl["instruction"][i].as_py() if "instruction" in names else ""),
                            gap_bucket="wave9_apache",
                        ):
                            counts["wave9_apache"] += 1
                    except Exception:
                        pass
            _safe_rm(lp)
        except Exception as exc:
            print(f"[{ds} warn] {rpq}: {exc}", flush=True)

    # Source B: Clean `dst` targets from AbstractPhil/synth-edit (`hand_repair`, `face_swap`, `style_grooming`)
    se_repo = "AbstractPhil/synth-edit"
    try:
        se_files = api.list_repo_files(se_repo, repo_type="dataset")
        se_pqs = sorted(
            f for f in se_files
            if f.endswith(".parquet") and any(k in f.lower() for k in ("hand_repair", "face_swap", "grooming", "spatial", "character"))
        )
        print(f"[{ds}] Found {len(se_pqs)} SynthEdit trait parquets in {se_repo}", flush=True)
    except Exception as exc:
        print(f"[{ds} warn] SynthEdit list failed: {exc}", flush=True)
        se_pqs = []

    for rpq in se_pqs:
        if wr.new_rows >= rem_quota or _should_stop(stop_file):
            break
        try:
            lp = _dl_ephemeral(se_repo, rpq, tmp_root / "dl_owned")
            tbl = pq.read_table(lp)
            names = set(tbl.schema.names)
            ic = next((c for c in ("dst_image_webp", "target_image", "dst_image", "edited_image") if c in names), None)
            if ic is None:
                _safe_rm(lp)
                continue
            for i in range(tbl.num_rows):
                if wr.new_rows >= rem_quota or _should_stop(stop_file):
                    break
                raw = tbl[ic][i].as_py()
                if isinstance(raw, dict) and "bytes" in raw:
                    raw = raw["bytes"]
                if not isinstance(raw, (bytes, bytearray)) or len(raw) < 1024:
                    continue
                try:
                    with Image.open(io.BytesIO(raw)) as im0:
                        im0.load()
                        im = im0.convert("RGB")
                    if min(im.size) < 768:
                        continue
                    dh = compute_dhash64(im)
                    webp_b, w, h = _encode_webp(im, max_side=wr.max_side, quality=wr.webp_q)
                    need_thumb = len(wr.audit_tiles) < 24 and not (wr.dst_dir / "_audit_sheet_24.png").is_file()
                    thumb = None
                    if need_thumb:
                        thumb = im.copy()
                        thumb.thumbnail((320, 320), Image.LANCZOS)
                    sid = f"se_{Path(rpq).stem}_{i}"
                    if wr.add_encoded(
                        sample_id=f"v21_{sid[:26]}",
                        source="owned_synthedit_apache",
                        source_id=sid,
                        source_url=f"hf://{se_repo}/{rpq}",
                        license_tier="apache_2_0",
                        license_str="Apache-2.0",
                        webp_b=webp_b,
                        w=w,
                        h=h,
                        dh=dh,
                        thumb=thumb,
                        val_fraction=0.01,
                        helper_caption=str(tbl["instruction"][i].as_py() if "instruction" in names else ""),
                        gap_bucket="synthedit_apache",
                    ):
                        counts["synthedit_apache"] += 1
                except Exception:
                    pass
            _safe_rm(lp)
        except Exception as exc:
            print(f"[{ds} warn] {rpq}: {exc}", flush=True)

    if _should_stop(stop_file) and wr.total_rows < int(quota * 0.80):
        wr.flush()
        wr._write_audit_sheet_if_ready()
        return {"dataset": ds, "total_rows": wr.total_rows, "new_rows": wr.new_rows, "stopped_early": True, "counts": dict(counts)}
    return wr.finalize("v21", {"counts": dict(counts)})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dst-root", default="/workspace/datasets/core_v2_1_traits")
    ap.add_argument("--core-v2-dir", default="/workspace/datasets/commercial_highres_v2")
    ap.add_argument("--tmp-root", default="/content/tmp_v21_mine")
    ap.add_argument("--sources", default="owned,megalith,pd12m,pxhere")
    ap.add_argument("--target-megalith", type=int, default=45000)
    ap.add_argument("--target-pd12m", type=int, default=25000)
    ap.add_argument("--target-pxhere", type=int, default=10000)
    ap.add_argument("--target-owned", type=int, default=8000)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--stop-file", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        samples = [
            "Close-up photo of a woman holding a ceramic teacup with both hands in a cafe",
            "Full body photo of an athlete running and jumping on a sunlit track",
            "Two friends talking together side by side in a sunlit park",
            "Portrait of a smiling child playing with toys",
            "Empty rocky mountain peak at sunset",
        ]
        print(json.dumps({s: classify_v21_real_trait_bucket(s) for s in samples}, indent=2))
        return 0

    dst_root = Path(args.dst_root)
    core_v2_dir = Path(args.core_v2_dir)
    tmp_root = Path(args.tmp_root)
    stop_file = Path(args.stop_file) if args.stop_file else None
    dst_root.mkdir(parents=True, exist_ok=True)
    tmp_root.mkdir(parents=True, exist_ok=True)

    wanted = [x.strip().lower() for x in args.sources.split(",") if x.strip()]
    summary: Dict[str, Any] = {}
    if "owned" in wanted and args.target_owned > 0 and not _should_stop(stop_file):
        summary["owned"] = mine_owned_apache_wave9_synthedit(dst_root, tmp_root, quota=args.target_owned, stop_file=stop_file)
    if "megalith" in wanted and args.target_megalith > 0 and not _should_stop(stop_file):
        summary["megalith"] = mine_megalith_v21_traits(dst_root, core_v2_dir, tmp_root, quota=args.target_megalith, workers=args.workers, stop_file=stop_file)
    if "pd12m" in wanted and args.target_pd12m > 0 and not _should_stop(stop_file):
        summary["pd12m"] = mine_pd12m_v21_traits(dst_root, core_v2_dir, tmp_root, quota=args.target_pd12m, workers=args.workers, stop_file=stop_file)
    if "pxhere" in wanted and args.target_pxhere > 0 and not _should_stop(stop_file):
        summary["pxhere"] = mine_pxhere_v21_traits(dst_root, core_v2_dir, tmp_root, quota=args.target_pxhere, stop_file=stop_file)

    (dst_root / "_mine_real_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[MINE REAL V2.1 DONE]", json.dumps({k: v.get("total_rows") for k, v in summary.items()}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
