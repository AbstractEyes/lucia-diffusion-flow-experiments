#!/usr/bin/env python3
"""Torch-free CPU selector for balanced multi-domain crucible shard roster & disjoint holdout IDs.

Uses ONLY Python stdlib + `pyarrow` so it executes cleanly inside lightweight `python:3.12-slim`
CPU pods without installing `torch` or GPU packages.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import pyarrow.parquet as pq

# Balanced multi-domain splits spanning real CC0 photos, anime, cartoon, 3D PBR, typography, COCO, & v1 deep
DEFAULT_CRUCIBLE_SPLITS: Tuple[str, ...] = (
    "megalith_cc0_v3",
    "pd12m_wikimedia_modern_cc0",
    "pd12m_inaturalist_cc0",
    "pxhere_cc0_v3",
    "wave_c_z_anime_clear",
    "wave_c_z_anime_distill8",
    "wave_c_z_cartoon_saturday",
    "infinigen_3d_v2_clean",
    "arb_objaverse_cc0_v2",
    "wave_d_z_text_scenes",
    "wave_d_synth_glyph_cards",
    "scenedoc_translated_coco2017",
    "scenedoc_translated_omniedit",
    "simple_prompt_t2i_v1",
    "pd12m_modern_w2",
    "qwen_deepfashion_fused",
)


def select_crucible_shards_and_holdout(
    *,
    corpus_parquet: Path,
    triple_depth_parquet: Path,
    out_dir: Path,
    target_splits: Sequence[str] = DEFAULT_CRUCIBLE_SPLITS,
    shards_per_split: int = 2,
    val_size: int = 256,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Select a stratified multi-domain shard roster and disjoint `wf_q & wf_m & wf_d` holdout IDs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t_corp = pq.read_table(corpus_parquet, columns=["sample_id", "split_name"])
    t_td = pq.read_table(
        triple_depth_parquet,
        columns=["sample_id", "repo_id", "split_name", "shard_path", "row_index", "wf_quick", "wf_medium", "wf_deep"],
    )

    corp_ids = [str(x).strip() for x in t_corp["sample_id"].to_pylist()]
    corp_set = set(corp_ids)
    td_ids = [str(x).strip() for x in t_td["sample_id"].to_pylist()]
    td_repos = [str(x) for x in t_td["repo_id"].to_pylist()]
    td_splits = [str(x) for x in t_td["split_name"].to_pylist()]
    td_shards = [str(x) for x in t_td["shard_path"].to_pylist()]
    wf_q = t_td["wf_quick"].to_pylist()
    wf_m = t_td["wf_medium"].to_pylist()
    wf_d = t_td["wf_deep"].to_pylist()

    split_shards: Dict[str, Dict[Tuple[str, str], List[Tuple[str, bool]]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    for sid, repo, sp, shp, q, m, d in zip(td_ids, td_repos, td_splits, td_shards, wf_q, wf_m, wf_d):
        if sid not in corp_set:
            continue
        split_shards[sp][(repo, shp)].append((sid, bool(q and m and d)))

    avail_splits = [sp for sp in target_splits if sp in split_shards]
    if not avail_splits:
        avail_splits = sorted(split_shards.keys())

    rng = random.Random(int(seed))
    chosen_shards: List[Dict[str, Any]] = []
    wf_candidates_by_split: Dict[str, List[str]] = collections.defaultdict(list)
    total_roster_rows = 0

    for sp in avail_splits:
        sh_keys = sorted(split_shards[sp].keys())
        sh_keys_sorted = sorted(sh_keys, key=lambda k: (-len(split_shards[sp][k]), k))
        picked_keys = sh_keys_sorted[: max(1, int(shards_per_split))]
        for repo, shp in picked_keys:
            rows_in_sh = split_shards[sp][(repo, shp)]
            total_roster_rows += len(rows_in_sh)
            chosen_shards.append({
                "repo_id": repo,
                "split_name": sp,
                "shard_path": shp,
                "n_rows": len(rows_in_sh),
                "n_all_wf": sum(1 for _, ok in rows_in_sh if ok),
            })
            for sid, ok in rows_in_sh:
                if ok:
                    wf_candidates_by_split[sp].append(sid)

    for sp in avail_splits:
        rng.shuffle(wf_candidates_by_split[sp])
    holdout_ids: List[str] = []
    holdout_by_split: Dict[str, int] = collections.Counter()
    cursors = {sp: 0 for sp in avail_splits}
    while len(holdout_ids) < int(val_size):
        progressed = False
        for sp in avail_splits:
            if len(holdout_ids) >= int(val_size):
                break
            lst = wf_candidates_by_split[sp]
            if cursors[sp] < len(lst):
                holdout_ids.append(lst[cursors[sp]])
                cursors[sp] += 1
                holdout_by_split[sp] += 1
                progressed = True
        if not progressed:
            break

    holdout_txt = out_dir / "crucible_holdout_ids.txt"
    holdout_txt.write_text("\n".join(holdout_ids) + "\n", encoding="utf-8")
    roster = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": int(seed),
        "n_splits": len(avail_splits),
        "n_shards": len(chosen_shards),
        "total_roster_rows": int(total_roster_rows),
        "val_size": len(holdout_ids),
        "holdout_by_split": dict(holdout_by_split),
        "holdout_ids_file": str(holdout_txt),
        "shards": chosen_shards,
    }
    roster_p = out_dir / "crucible_shard_roster.json"
    roster_p.write_text(json.dumps(roster, indent=2), encoding="utf-8")
    print(
        f"[CRUCIBLE-ROSTER] Selected {len(chosen_shards)} shards across {len(avail_splits)} splits "
        f"({total_roster_rows:,} rows) + {len(holdout_ids)} disjoint holdout IDs -> {holdout_txt}",
        flush=True,
    )
    return roster


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--balancer-v1-dir", default="/workspace/datasets/core_v2_balancer")
    ap.add_argument("--triple-depth-parquet", default="/workspace/datasets/core_v2_triple_depth/all_417k_triple_depth.parquet")
    ap.add_argument("--out-dir", default="/workspace/datasets/core_v2_balancer_v2_crucible")
    ap.add_argument("--shards-per-split", type=int, default=2)
    ap.add_argument("--val-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    select_crucible_shards_and_holdout(
        corpus_parquet=Path(args.balancer_v1_dir) / "corpus_text_columns.parquet",
        triple_depth_parquet=Path(args.triple_depth_parquet),
        out_dir=Path(args.out_dir),
        shards_per_split=int(args.shards_per_split),
        val_size=int(args.val_size),
        seed=int(args.seed),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
