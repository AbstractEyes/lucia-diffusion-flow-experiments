#!/usr/bin/env python3
"""Fast Multi-GPU Stratified Pure-Apache T2I + 3D-Blob Replay Shard Builder (`shards_<stage>`).

Builds a compact, persistent pure-Apache `ApacheMmapBucketStore` replay cache (e.g. `~8k-11k`
stratified `768px` rows across ALL 14 pure-Apache `v1.1` datasets on `/workspace/datasets/commercial_highres_v1`)
in ~2-3 minutes on 4x Blackwell so `train_chicken_run_scene_edit_ddp.py` ALWAYS has live
bit-exact T2I + `SceneBlobBridge` + `CoreImprint3D` replay & frozen teacher anchoring!
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.distributed as dist

_SCRIPTS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _SCRIPTS_DIR.parent
for _p in (str(_ROOT_DIR / "src"), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_chicken_run_apache_ddp as cr_train
from lucia_flow_exp.chicken_run.corpus import (
    ApacheMmapBucketStore,
    cache_apache_corpus_ddp,
    stage_apache_base_manifest,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["256", "512", "768"], default="768")
    ap.add_argument("--volume-dir", type=str, default="/workspace/datasets/commercial_highres_v1")
    ap.add_argument("--cache-root", type=str, default="/workspace/chicken_run_t2i_replay_768")
    ap.add_argument("--latent-stats-json", type=str, required=True)
    ap.add_argument("--max-per-source", type=int, default=800, help="Stratified cap per pure-Apache dataset (800 -> ~10k total diverse rows)")
    ap.add_argument("--seed", type=int, default=20261220)
    args = ap.parse_args()

    rank, world, local_rank, device = cr_train.init_dist_if_launched()
    cache_root = Path(args.cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    shards_dir = cache_root / f"shards_{args.stage}"
    replay_manifest_p = cache_root / f"replay_manifest_{args.stage}.json"
    tok_hf = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()

    def _cache_fully_done() -> bool:
        if not (shards_dir / "uncond.pt").is_file():
            return False
        return all((shards_dir / f".rank{r}_done.json").is_file() for r in range(max(1, world)))

    already_done = _cache_fully_done()
    if rank == 0:
        if already_done:
            st_check = ApacheMmapBucketStore(shards_dir)
            print(f"[REPLAY-CACHE r0] Already built & verified: {shards_dir} ({sum(st_check.bucket_totals.values()):,} samples)", flush=True)
        else:
            summary = stage_apache_base_manifest(
                volume_dir=Path(args.volume_dir),
                out_dir=cache_root,
                stage=args.stage,
                allow_cc_by=False,
                hf_token=tok_hf or None,
                seed=args.seed,
            )
            full_rows: List[Dict[str, Any]] = json.loads(
                (cache_root / f"train_manifest_{args.stage}.json").read_text(encoding="utf-8")
            )
            by_ds: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
            for r in full_rows:
                by_ds[str(r.get("dataset") or "unknown")].append(r)

            rng = random.Random(args.seed)
            selected: List[Dict[str, Any]] = []
            sel_counts: Dict[str, int] = {}
            for ds in sorted(by_ds.keys()):
                rows_ds = list(by_ds[ds])
                rng.shuffle(rows_ds)
                cap = int(args.max_per_source) if int(args.max_per_source) > 0 else len(rows_ds)
                take = rows_ds[:cap]
                selected.extend(take)
                sel_counts[ds] = len(take)

            replay_manifest_p.write_text(json.dumps(selected, ensure_ascii=False), encoding="utf-8")
            print(
                f"[REPLAY-CACHE r0] Stage {args.stage}px stratified pure-Apache replay: "
                f"{len(selected):,} / {len(full_rows):,} rows across {len(sel_counts)} datasets -> {sel_counts}",
                flush=True,
            )

    if dist.is_initialized():
        done_t = torch.tensor([1 if already_done else 0], device=device, dtype=torch.int32)
        dist.all_reduce(done_t, op=dist.ReduceOp.MIN)
        already_done = bool(done_t.item() > 0)
        dist.barrier()

    if not already_done:
        replay_rows = json.loads(replay_manifest_p.read_text(encoding="utf-8"))
        cache_apache_corpus_ddp(
            replay_rows,
            cache_root=cache_root,
            stage=args.stage,
            rank=rank,
            world_size=world,
            device=device,
            latent_stats_path=Path(args.latent_stats_json),
            seed=args.seed,
        )

    if rank == 0:
        st_v = ApacheMmapBucketStore(shards_dir)
        pairs, _ = cr_train.build_step_schedule_weights(st_v, weights_preset="v11_polish")
        print(
            f"[REPLAY-CACHE r0 READY] {shards_dir} verified: {sum(st_v.bucket_totals.values()):,} samples | "
            f"{len(pairs)} (source, bucket) pairs active under v11_polish!",
            flush=True,
        )
        if not pairs:
            raise RuntimeError(f"Built {shards_dir} but zero v11_polish pairs loaded!")

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
