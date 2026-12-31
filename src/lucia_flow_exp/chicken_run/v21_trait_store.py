"""Rolling-Window 1024px Dual-Aligned Mask & Tri-Format Conditioning Store for `chicken-run-v2.1`.

Serves `70%` augmented trait microbatches from `/workspace/caches/core_v2_1_traits/` alongside
`CoreV2WindowedStore` (`30%` preservation replay from `/workspace/caches/core_v2_unified/`):
  - Returns the EXACT same microbatch tensor schema as `CoreV2WindowedStore.sample_microbatch_cpu`
    PLUS:
      * `spatial_weight`:      `[B, gh*gw, 1]` float32 (mean-normalized 1.0 weakness mask from
                               `ResolutionPotentialArbitrator.build_dual_aligned_patch_weights`)
      * `teacher_anchor_mask`: `[B, gh*gw, 1]` float32 (`0.0` inside weakness ROIs, `lambda_bg`
                               outside -> lets model overwrite melted hands/extra limbs freely
                               while keeping background & lighting rock-steady!)
      * `cm_in`:               uses segmented per-entity `entity_cluster_map` (`1..8` left-to-right)
                               when `>= 2` entities exist so `SceneBlobBridge` binds Entity A vs B
                               attributes cleanly without bleeding!
  - Samples conditioning dynamically across all 8 `V21_CONDITIONING_REGIMES` (`uncond`, `short_tags`,
    `plain_caption`, `tags_plus_caption`, `large_composite`, `scenedoc_only`, `caption_plus_scenedoc`,
    `composite_plus_scenedoc`) coupled with `Arm R1` reasoning levels (`0/1/2/3`)!
  - Supports dynamic **Phase 3 Outcome-Adaptive Leaf Reweighting (`leaf_weight_mults` / `split_weight_mults`)**
    strictly in RAM without rebuilding a single cache shard!
"""
from __future__ import annotations

import collections
import concurrent.futures
import json
import random
import threading
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from lucia_flow_exp.chicken_run.core_v2_store import (
    BUCKET_LIST_BY_STAGE,
    _drop_file_page_cache,
    _reclaim_host_memory,
    _resize_undertone_and_cm,
    safe_torch_load_from_fuse,
)
from lucia_flow_exp.chicken_run.corpus import (
    ALL_CHICKEN_BUCKETS,
    MAX_SCENE_SECTIONS,
    MAX_SEQ_LEN,
)
from lucia_flow_exp.chicken_run.trait_trie import V21_CONDITIONING_REGIMES
from lucia_flow_exp.imprint_3d.metrics_3d import coarsen_undertone_to_soft_blob


class _LoadedV21Shard:
    __slots__ = ("shard_id", "split_name", "vis", "geo", "txt", "weights", "leaves", "sample_ids", "lat_row_pos")

    def __init__(self, shard_id: int, split_name: str, vis: Dict[str, Any], geo: Dict[str, Any], txt: Dict[str, Any]) -> None:
        self.shard_id = int(shard_id)
        self.split_name = str(split_name)
        self.vis = vis
        self.geo = geo
        self.txt = txt
        self.weights: np.ndarray = np.asarray(txt["base_weight"].tolist(), dtype=np.float64)
        self.leaves: List[str] = [str(x) for x in txt.get("trie_leaves", [])]
        self.sample_ids: List[str] = [str(x) for x in txt.get("sample_ids", [])]
        self.lat_row_pos: Dict[int, Tuple[str, int]] = {}
        for bname, pos_t in vis["row_indices_by_bucket"].items():
            for pos_i, loc_r in enumerate(pos_t.tolist()):
                self.lat_row_pos[int(loc_r)] = (str(bname), int(pos_i))


def _load_one_v21_shard(cache_root: Path, shard_id: int, split_name: str) -> _LoadedV21Shard:
    vis_p = cache_root / "vision_v21" / f"s{shard_id:04d}_lat1024_masks.pt"
    geo_p = cache_root / "vision_v21" / f"s{shard_id:04d}_geo512.pt"
    txt_p = cache_root / "text_v21" / f"s{shard_id:04d}.pt"
    # Persist all 49 core_v2_1_traits shards (~116 GB total) in shared local NVMe across all 4 ranks!
    vis = safe_torch_load_from_fuse(vis_p, weights_only=True, persist_nvme_subdir="v21_traits")
    geo = safe_torch_load_from_fuse(geo_p, weights_only=True, persist_nvme_subdir="v21_traits")
    txt = safe_torch_load_from_fuse(txt_p, weights_only=False, persist_nvme_subdir="v21_traits")
    return _LoadedV21Shard(shard_id, split_name, vis, geo, txt)


def _load_v21_quarantine(path: Optional[Path]) -> Tuple[Dict[int, set[int]], set[str], str]:
    """Load optional per-row / per-sample_id quarantine manifest (`quarantine_rows.json`) and its SHA-256 digest."""
    import hashlib
    shard_rows: Dict[int, set[int]] = {}
    sample_ids: set[str] = set()
    if path is None or not Path(path).is_file():
        return shard_rows, sample_ids, ""
    raw_bytes = Path(path).read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    data = json.loads(raw_bytes.decode("utf-8"))
    for k, rows in (data.get("excluded_shard_rows") or {}).items():
        sid = int(k)
        shard_rows[sid] = {int(r) for r in (rows or ())}
    for s in (data.get("excluded_sample_ids") or ()):
        ss = str(s).strip()
        if ss:
            sample_ids.add(ss)
    return shard_rows, sample_ids, digest


class V21TraitWindowedStore:
    """Rolling-RAM 1024px store for `/workspace/caches/core_v2_1_traits` with dual-aligned masks & adaptive reweighting."""

    def __init__(
        self,
        cache_root: Path,
        *,
        uncond_pt: Path,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 2121,
        window_shards: int = 48,
        rotate_count: int = 6,
        active_3d_prob: float = 0.25,
        async_rotate: bool = True,
        split_weight_mults: Optional[Mapping[str, float]] = None,
        leaf_weight_mults: Optional[Mapping[str, float]] = None,
        bg_teacher_weight: float = 0.10,
        roi_power: float = 1.0,
        quarantine_rows_path: Optional[Path] = None,
    ) -> None:
        self.cache_root = Path(cache_root)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = int(seed)
        self.active_3d_prob = float(active_3d_prob)
        self.split_weight_mults = {str(k): float(v) for k, v in (split_weight_mults or {}).items()}
        self.leaf_weight_mults = {str(k): float(v) for k, v in (leaf_weight_mults or {}).items()}
        self.bg_teacher_weight = float(bg_teacher_weight)
        self.roi_power = max(0.5, float(roi_power))
        q_path = Path(quarantine_rows_path) if quarantine_rows_path is not None else (self.cache_root / "quarantine_rows.json")
        self._quarantined_shard_rows, self._quarantined_sample_ids, self.quarantine_manifest_sha256 = _load_v21_quarantine(q_path)
        self.quarantine_manifest_path = str(q_path) if self.quarantine_manifest_sha256 else ""
        if self.rank == 0 and (self._quarantined_shard_rows or self._quarantined_sample_ids):
            n_qr = sum(len(v) for v in self._quarantined_shard_rows.values())
            print(
                f"  [TRAIT-QUARANTINE] Active from {q_path} (sha256={self.quarantine_manifest_sha256[:16]}): "
                f"{n_qr} shard-row exclusions, {len(self._quarantined_sample_ids)} sample_id exclusions",
                flush=True,
            )

        unc = safe_torch_load_from_fuse(uncond_pt, weights_only=True, persist_nvme_subdir="shared_meta")
        self.uncond_emb: torch.Tensor = unc["uncond_emb"].to(dtype=torch.bfloat16)
        self.uncond_mask: torch.Tensor = unc["uncond_mask"].to(dtype=torch.bool)

        specs = json.loads((self.cache_root / "shard_specs.json").read_text(encoding="utf-8"))
        # Only register shards whose text + vision + geo files are all complete on disk!
        ready_specs = []
        for sp in specs:
            sid = int(sp["shard_id"])
            if (
                (self.cache_root / "text_v21" / f"s{sid:04d}.pt").is_file()
                and (self.cache_root / "vision_v21" / f"s{sid:04d}_lat1024_masks.pt").is_file()
                and (self.cache_root / "vision_v21" / f"s{sid:04d}_geo512.pt").is_file()
            ):
                ready_specs.append(sp)
        if not ready_specs:
            raise RuntimeError(f"No complete v2.1 cached shards found in {self.cache_root}")

        self.spec_by_id: Dict[int, Dict[str, Any]] = {int(sp["shard_id"]): sp for sp in ready_specs}
        # Hard eligibility: never enqueue or pin shards from explicitly zeroed/quarantined splits!
        self.all_shard_ids: List[int] = sorted(
            sid for sid, sp in self.spec_by_id.items()
            if float(self.split_weight_mults.get(sp["split_name"], 1.0)) > 0.0
        )
        if not self.all_shard_ids:
            raise RuntimeError("No eligible v2.1 trait shards remain after applying split_weight_mults")

        # Compute full-corpus bucket probabilities across all eligible ready shards
        b_totals = collections.Counter()
        for sid in self.all_shard_ids:
            sp = self.spec_by_id[sid]
            mult = float(self.split_weight_mults.get(sp["split_name"], 1.0)) * float(sp.get("base_weight", 1.0))
            if mult <= 0.0:
                continue
            for bn, cnt in (sp.get("bucket_counts") or {}).items():
                if cnt > 0:
                    b_totals[bn] += float(cnt) * mult
        self.bucket_names = [b.name for b in BUCKET_LIST_BY_STAGE["1024"] if b_totals[b.name] > 0]
        if not self.bucket_names:
            self.bucket_names = ["1024x1024"]
        tot_b = sum(b_totals[bn] for bn in self.bucket_names) or 1.0
        self.bucket_probs = [b_totals[bn] / tot_b for bn in self.bucket_names]

        # Conditioning regime CDF
        self._regimes = list(V21_CONDITIONING_REGIMES)
        rp = np.asarray([r.prob for r in self._regimes], dtype=np.float64)
        rp = rp / rp.sum()
        self._regime_cdf = np.cumsum(rp)
        self._regime_cdf[-1] = 1.0

        self.window_shards = min(int(window_shards), len(self.all_shard_ids))
        self.rotate_count = min(int(rotate_count), max(1, len(self.all_shard_ids) - self.window_shards))
        self._full_resident = self.window_shards >= len(self.all_shard_ids)
        self._lock = threading.Lock()
        self._rng_order = random.Random(self.seed + self.rank * 7919)
        self._queue: collections.deque[int] = collections.deque()
        self._refill_queue()

        self._active: collections.deque[_LoadedV21Shard] = collections.deque()
        self._pinned_donors: Dict[str, _LoadedV21Shard] = {}
        self._io_pool: Optional[concurrent.futures.ThreadPoolExecutor] = (
            concurrent.futures.ThreadPoolExecutor(max_workers=1) if (async_rotate and not self._full_resident) else None
        )
        self._pending_futs: List[concurrent.futures.Future] = []

        # Realized draw telemetry (per bmo audit 5b429ac)
        self._bucket_source: Dict[str, str] = {}
        self._tel_active_draws: int = 0
        self._tel_donor_draws: int = 0
        self._tel_sub_draws: int = 0
        self._tel_req_buckets: collections.Counter = collections.Counter()
        self._tel_deliv_buckets: collections.Counter = collections.Counter()
        self._tel_split_draws: collections.Counter = collections.Counter()
        self._tel_leaf_draws: collections.Counter = collections.Counter()

        init_ids = [self._pop_next_id() for _ in range(self.window_shards)]
        for i_s, sid in enumerate(init_ids):
            self._active.append(_load_one_v21_shard(self.cache_root, sid, self.spec_by_id[sid]["split_name"]))
            if self.rank == 0 and ((i_s + 1) % 4 == 0 or (i_s + 1) == len(init_ids)):
                print(f"  [TRAIT-INIT rank=0] Loaded {i_s + 1}/{len(init_ids)} initial trait shards", flush=True)
        # Pin one eligible donor per bucket (must have sp_mult > 0 and >=1 positive-weight row in that bucket!)
        self._ensure_eligible_donors()
        self._bucket_entries: Dict[str, List[Tuple[_LoadedV21Shard, int, int]]] = {}
        self._bucket_cdf: Dict[str, np.ndarray] = {}
        self._rebuild_active_tables()

    def _row_effective_weight(self, bdl: _LoadedV21Shard, loc_r: int) -> float:
        q_rows = getattr(self, "_quarantined_shard_rows", None)
        if q_rows and loc_r in q_rows.get(bdl.shard_id, ()):
            return 0.0
        q_sids = getattr(self, "_quarantined_sample_ids", None)
        if q_sids and loc_r < len(bdl.sample_ids) and bdl.sample_ids[loc_r] in q_sids:
            return 0.0
        sp_mult = float(self.split_weight_mults.get(bdl.split_name, 1.0))
        if sp_mult <= 0.0:
            return 0.0
        leaf = bdl.leaves[loc_r] if loc_r < len(bdl.leaves) else ""
        lf_mult = float(self.leaf_weight_mults.get(leaf, 1.0))
        if lf_mult <= 0.0:
            return 0.0
        base_w = float(bdl.weights[loc_r])
        if base_w <= 0.0:
            return 0.0
        return base_w * sp_mult * lf_mult

    def _shard_has_eligible_rows_for_bucket(self, bdl: _LoadedV21Shard, bn: str) -> bool:
        if float(self.split_weight_mults.get(bdl.split_name, 1.0)) <= 0.0:
            return False
        for loc_r, (b_k, _) in bdl.lat_row_pos.items():
            if b_k == bn and self._row_effective_weight(bdl, loc_r) > 0.0:
                return True
        return False

    def _ensure_eligible_donors(self) -> None:
        if self._full_resident:
            return
        active_by_id = {b.shard_id: b for b in self._active}
        for bn in self.bucket_names:
            # Prefer an already-loaded active shard with eligible positive-weight rows
            found = None
            for bdl in self._active:
                if self._shard_has_eligible_rows_for_bucket(bdl, bn):
                    found = bdl
                    break
            if found is not None:
                self._pinned_donors[bn] = found
                continue
            # Otherwise search remaining eligible specs ordered by bucket count descending
            cands = sorted(
                (
                    self.spec_by_id[sid]
                    for sid in self.all_shard_ids
                    if int((self.spec_by_id[sid].get("bucket_counts") or {}).get(bn, 0)) > 0
                ),
                key=lambda sp: int((sp.get("bucket_counts") or {}).get(bn, 0)),
                reverse=True,
            )
            for sp in cands:
                sid = int(sp["shard_id"])
                bdl = active_by_id.get(sid) or _load_one_v21_shard(self.cache_root, sid, sp["split_name"])
                if self._shard_has_eligible_rows_for_bucket(bdl, bn):
                    self._pinned_donors[bn] = bdl
                    break

    def _refill_queue(self) -> None:
        ids = list(self.all_shard_ids)
        self._rng_order.shuffle(ids)
        self._queue.extend(ids)

    def _pop_next_id(self) -> int:
        if not self._queue:
            self._refill_queue()
        return self._queue.popleft()

    def _rebuild_active_tables(self) -> None:
        b_entries: Dict[str, List[Tuple[_LoadedV21Shard, int, int]]] = collections.defaultdict(list)
        b_weights: Dict[str, List[float]] = collections.defaultdict(list)
        b_source: Dict[str, str] = {}
        for bdl in self._active:
            if float(self.split_weight_mults.get(bdl.split_name, 1.0)) <= 0.0:
                continue
            for loc_r, (bn, lat_pos) in bdl.lat_row_pos.items():
                w = self._row_effective_weight(bdl, loc_r)
                if w <= 0.0:
                    continue
                b_entries[bn].append((bdl, loc_r, lat_pos))
                b_weights[bn].append(w)
                b_source[bn] = "active"

        for bn, donor in self._pinned_donors.items():
            if b_entries.get(bn):
                continue
            if float(self.split_weight_mults.get(donor.split_name, 1.0)) <= 0.0:
                continue
            for loc_r, (b_k, lat_pos) in donor.lat_row_pos.items():
                if b_k != bn:
                    continue
                # Preserve exact row x split x leaf weights on donor fallback (never flatten to 1.0!)
                w = self._row_effective_weight(donor, loc_r)
                if w <= 0.0:
                    continue
                b_entries[bn].append((donor, loc_r, lat_pos))
                b_weights[bn].append(w)
            if b_entries.get(bn):
                b_source[bn] = "donor"

        b_cdf: Dict[str, np.ndarray] = {}
        for bn, ws in b_weights.items():
            arr = np.asarray(ws, dtype=np.float64)
            s = float(arr.sum())
            if s <= 0.0:
                continue
            arr = arr / s
            cdf = np.cumsum(arr)
            cdf[-1] = 1.0
            b_cdf[bn] = cdf
        self._bucket_entries = {bn: v for bn, v in b_entries.items() if bn in b_cdf}
        self._bucket_cdf = b_cdf
        self._bucket_source = b_source

    def active_bucket_counts(self) -> Dict[str, int]:
        with self._lock:
            return {bn: len(v) for bn, v in sorted(self._bucket_entries.items())}

    def realized_telemetry(self) -> Dict[str, Any]:
        with self._lock:
            tot = self._tel_active_draws + self._tel_donor_draws + self._tel_sub_draws
            q_rows = getattr(self, "_quarantined_shard_rows", None) or {}
            q_sids = getattr(self, "_quarantined_sample_ids", None) or set()
            return {
                "rank": self.rank,
                "total_row_draws": tot,
                "active_draws": self._tel_active_draws,
                "donor_draws": self._tel_donor_draws,
                "bucket_sub_draws": self._tel_sub_draws,
                "donor_frac": round(self._tel_donor_draws / max(1, tot), 6),
                "sub_frac": round(self._tel_sub_draws / max(1, tot), 6),
                "requested_buckets": dict(self._tel_req_buckets),
                "delivered_buckets": dict(self._tel_deliv_buckets),
                "split_draws": dict(self._tel_split_draws.most_common()),
                "leaf_draws": dict(self._tel_leaf_draws.most_common()),
                "quarantined_shard_rows": sum(len(v) for v in q_rows.values()),
                "quarantined_sample_ids": len(q_sids),
                "quarantine_manifest_sha256": str(getattr(self, "quarantine_manifest_sha256", "")),
                "quarantine_manifest_path": str(getattr(self, "quarantine_manifest_path", "")),
            }

    def start_async_rotation(self) -> None:
        if self._full_resident or self._io_pool is None or self._pending_futs:
            return
        next_ids = [self._pop_next_id() for _ in range(self.rotate_count)]
        self._pending_futs = [
            self._io_pool.submit(_load_one_v21_shard, self.cache_root, sid, self.spec_by_id[sid]["split_name"])
            for sid in next_ids
        ]

    def finish_rotation_if_ready(self, *, wait: bool = False) -> int:
        if self._full_resident or not self._pending_futs:
            return 0
        if (not wait) and (not all(f.done() for f in self._pending_futs)):
            return 0
        loaded = [f.result() for f in self._pending_futs]
        self._pending_futs = []
        evicted: List[_LoadedV21Shard] = []
        with self._lock:
            for bdl in loaded:
                if len(self._active) >= self.window_shards:
                    evicted.append(self._active.popleft())
                self._active.append(bdl)
            self._rebuild_active_tables()
        if evicted:
            evicted.clear()
            _reclaim_host_memory()
        return len(loaded)

    def rotate_sync(self) -> int:
        """Deterministic synchronous shard rotation (guarantees bit-identical draw order across ablation arms)."""
        if self._full_resident:
            return 0
        next_ids = [self._pop_next_id() for _ in range(self.rotate_count)]
        loaded = [
            _load_one_v21_shard(self.cache_root, sid, self.spec_by_id[sid]["split_name"])
            for sid in next_ids
        ]
        evicted: List[_LoadedV21Shard] = []
        with self._lock:
            for bdl in loaded:
                if len(self._active) >= self.window_shards:
                    evicted.append(self._active.popleft())
                self._active.append(bdl)
            self._rebuild_active_tables()
        if evicted:
            evicted.clear()
            _reclaim_host_memory()
        return len(loaded)

    def close(self) -> None:
        if self._io_pool is not None:
            self._io_pool.shutdown(wait=False, cancel_futures=True)
            self._io_pool = None
        self._pending_futs.clear()

    def sample_microbatch_cpu(
        self,
        bucket_name: str,
        batch_size: int,
        rng: random.Random,
        *,
        pin_memory: bool = False,
    ) -> Dict[str, Any]:
        with self._lock:
            use_bn = bucket_name
            substituted = False
            if use_bn not in self._bucket_entries or not self._bucket_entries[use_bn]:
                if not self._bucket_entries:
                    raise RuntimeError("V21TraitWindowedStore has zero eligible rows across all buckets")
                # Deterministic tie-break by canonical bucket name (rank-consistent!)
                use_bn = sorted(self._bucket_entries.keys(), key=lambda bn: (-len(self._bucket_entries[bn]), bn))[0]
                substituted = True
            entries = self._bucket_entries[use_bn]
            cdf = self._bucket_cdf[use_bn]
            src_kind = "sub" if substituted else self._bucket_source.get(use_bn, "active")
            chosen = [entries[min(int(np.searchsorted(cdf, rng.random(), side="right")), len(entries) - 1)] for _ in range(batch_size)]
            self._tel_req_buckets[bucket_name] += batch_size
            self._tel_deliv_buckets[use_bn] += batch_size
            if src_kind == "sub":
                self._tel_sub_draws += batch_size
            elif src_kind == "donor":
                self._tel_donor_draws += batch_size
            else:
                self._tel_active_draws += batch_size
            for bdl, loc_r, _ in chosen:
                self._tel_split_draws[bdl.split_name] += 1
                lf = bdl.leaves[loc_r] if loc_r < len(bdl.leaves) else ""
                if lf:
                    self._tel_leaf_draws[lf] += 1

        spec = ALL_CHICKEN_BUCKETS[use_bn]
        lat_h, lat_w = spec.lat_h, spec.lat_w
        gh, gw = lat_h // 2, lat_w // 2

        lats_list, sw_list, ta_list = [], [], []
        wu_list, ec_list = [], []
        leaf_names, split_names = [], []
        u_ins, u_gts, cm_ins, cm_l2s = [], [], [], []
        looses, actives, valid_spine = [], [], []
        c_rows, s_rows = [], []
        lvl_ids, facet_only, is_uncond_row = [], [], []
        max_l, max_s = 1, 1

        p3d_tot = float(self.active_3d_prob)
        p3d_l0, p3d_l1 = p3d_tot * 0.17, p3d_tot * 0.50

        for bdl, loc_r, lat_pos in chosen:
            vis, geo, txt = bdl.vis, bdl.geo, bdl.txt
            lats_list.append(vis["latents_by_bucket"][use_bn][lat_pos].float())
            sw_2d = vis["spatial_weight_by_bucket"][use_bn][lat_pos].float()
            if abs(self.roi_power - 1.0) > 1e-3:
                sw_2d = sw_2d.clamp(min=0.05).pow(self.roi_power)
                sw_2d = sw_2d / sw_2d.mean().clamp(min=1e-4)
            wu_2d = vis["weakness_union_by_bucket"][use_bn][lat_pos].bool()
            ec_2d = vis["entity_cluster_by_bucket"][use_bn][lat_pos].long()
            # Recompute teacher_anchor cleanly from current bg_teacher_weight hyperparameter!
            ta_2d = torch.where(wu_2d, torch.zeros_like(sw_2d), torch.full_like(sw_2d, self.bg_teacher_weight))
            sw_list.append(sw_2d.reshape(gh * gw, 1))
            ta_list.append(ta_2d.reshape(gh * gw, 1))
            wu_list.append(wu_2d)
            ec_list.append(ec_2d)
            leaf_names.append(bdl.leaves[loc_r] if loc_r < len(bdl.leaves) else "")
            split_names.append(bdl.split_name)

            # 3D Spine + Entity Cluster Map routing for SceneBlobBridge
            g_bn = str(geo["bucket_names"][int(geo["row_bucket_idx"][loc_r].item())])
            g_pos = int(geo["row_bucket_pos"][loc_r].item())
            u0_i, cm0_i = _resize_undertone_and_cm(geo["u_l0_by_bucket"][g_bn][g_pos], geo["cm_l0_by_bucket"][g_bn][g_pos], lat_h, lat_w)
            u2_i, cm2_i = _resize_undertone_and_cm(geo["u_l2_by_bucket"][g_bn][g_pos], geo["cm_l2_by_bucket"][g_bn][g_pos], lat_h, lat_w)
            d_std = float(geo["depth_std"][loc_r].item())
            has_valid_3d = d_std >= 0.06
            # If Tier-1 entity segmentation found >= 2 distinct entities, route them explicitly through SceneBlobBridge!
            has_multi_ent = int(ec_2d.max().item()) >= 2

            # Distributed Conditioning Regime Selection across V21_CONDITIONING_REGIMES
            reg = self._regimes[int(np.searchsorted(self._regime_cdf, rng.random(), side="right"))]
            is_unc = reg.name == "uncond"
            use_scene = reg.uses_scenedoc and (not is_unc)
            use_text = (reg.uses_tags or reg.uses_plain or reg.uses_composite) and (not is_unc)
            r_lvl = int(rng.choice(reg.reasoning_levels)) if use_scene else 0
            f_only = bool(use_scene and rng.random() < 0.12)

            r3d = rng.random()
            if (not has_valid_3d) or is_unc or (r3d >= p3d_tot):
                u_in_i, cm_in_i, loose_i, act_i = u0_i, (ec_2d if has_multi_ent else cm0_i), 0.0, (1.0 if has_multi_ent and (not is_unc) and rng.random() < 0.5 else 0.0)
            elif r3d < p3d_l0:
                u_in_i, cm_in_i, loose_i, act_i = u0_i, (ec_2d if has_multi_ent else cm0_i), 0.0, 1.0
            elif r3d < p3d_l1:
                sig = rng.uniform(2.0, 4.5)
                u_in_i = coarsen_undertone_to_soft_blob(u0_i, sigma=sig, scale_to_resolution=True)
                cm_in_i = ec_2d if has_multi_ent else cm0_i
                loose_i = 0.25 + 0.30 * ((sig - 2.0) / 2.5)
                act_i = 1.0
            else:
                u_in_i, cm_in_i, loose_i, act_i = u2_i, (ec_2d if has_multi_ent else cm2_i), rng.uniform(0.60, 0.85), 1.0

            u_ins.append(u_in_i)
            u_gts.append(u0_i)
            cm_ins.append(cm_in_i)
            cm_l2s.append(cm2_i)
            looses.append(loose_i)
            actives.append(act_i)
            valid_spine.append(has_valid_3d and (not is_unc))
            is_uncond_row.append(is_unc)

            if use_text:
                if reg.name == "short_tags":
                    ck, ok = "tags_cond", "tags_offsets"
                elif reg.name in ("plain_caption", "caption_plus_scenedoc"):
                    ck, ok = "plain_cond", "plain_offsets"
                elif reg.name == "tags_plus_caption":
                    ck, ok = "tagcap_cond", "tagcap_offsets"
                else:
                    ck, ok = "comp_cond", "comp_offsets"
                a0, a1 = int(txt[ok][loc_r].item()), int(txt[ok][loc_r + 1].item())
                c_i = txt[ck][a0:a1]
                c_rows.append(c_i)
                max_l = max(max_l, int(c_i.shape[0]))
            else:
                c_rows.append(None)

            if use_scene:
                dname = {1: "quick", 2: "medium", 3: "deep"}.get(r_lvl, "deep")
                pref = f"sec_{dname}"
                s0, s1 = int(txt[f"{pref}_offsets"][loc_r].item()), int(txt[f"{pref}_offsets"][loc_r + 1].item())
                if s1 > s0:
                    s_rows.append((
                        txt[f"{pref}_embs"][s0:s1],
                        txt[f"{pref}_roles"][s0:s1],
                        txt[f"{pref}_facets"][s0:s1],
                        txt[f"{pref}_provs"][s0:s1],
                    ))
                    max_s = max(max_s, s1 - s0)
                    lvl_ids.append(r_lvl)
                    facet_only.append(f_only)
                else:
                    s_rows.append(None)
                    lvl_ids.append(0)
                    facet_only.append(False)
            else:
                s_rows.append(None)
                lvl_ids.append(0)
                facet_only.append(False)

        pad_l = min(MAX_SEQ_LEN, ((max_l + 7) // 8) * 8)
        cond = torch.zeros((batch_size, pad_l, 2048), dtype=torch.bfloat16)
        cmask = torch.zeros((batch_size, pad_l), dtype=torch.bool)
        u_e = self.uncond_emb[0, :pad_l]
        u_m = self.uncond_mask[0, :pad_l]
        for i, c_i in enumerate(c_rows):
            if c_i is None:
                l_u = min(pad_l, int(u_e.shape[0]))
                cond[i, :l_u] = u_e[:l_u]
                cmask[i, :l_u] = u_m[:l_u]
            else:
                l_i = min(pad_l, int(c_i.shape[0]))
                cond[i, :l_i] = c_i[:l_i]
                cmask[i, :l_i] = True

        pad_s = min(MAX_SCENE_SECTIONS, max(1, max_s))
        sec_embs = torch.zeros((batch_size, pad_s, 2048), dtype=torch.bfloat16)
        sec_roles = torch.zeros((batch_size, pad_s), dtype=torch.long)
        sec_facets = torch.zeros((batch_size, pad_s), dtype=torch.long)
        sec_provs = torch.zeros((batch_size, pad_s), dtype=torch.long)
        sec_valid = torch.zeros((batch_size, pad_s), dtype=torch.bool)
        for i, sr in enumerate(s_rows):
            if sr is not None:
                ns = min(pad_s, int(sr[0].shape[0]))
                if ns > 0:
                    sec_embs[i, :ns] = sr[0][:ns]
                    sec_roles[i, :ns] = sr[1][:ns].long()
                    sec_facets[i, :ns] = sr[2][:ns].long()
                    sec_provs[i, :ns] = sr[3][:ns].long()
                    sec_valid[i, :ns] = True

        batch = {
            "spec": spec,
            "bucket_name": use_bn,
            "x0": torch.stack(lats_list, dim=0),
            "spatial_weight": torch.stack(sw_list, dim=0),
            "teacher_anchor_mask": torch.stack(ta_list, dim=0),
            "weakness_union": torch.stack(wu_list, dim=0),
            "entity_cluster": torch.stack(ec_list, dim=0),
            "trie_leaves": leaf_names,
            "split_names": split_names,
            "u_in": torch.stack(u_ins, dim=0),
            "u_gt": torch.stack(u_gts, dim=0),
            "cm_in": torch.stack(cm_ins, dim=0),
            "cm_l2": torch.stack(cm_l2s, dim=0),
            "loose": torch.tensor(looses, dtype=torch.float32),
            "active": torch.tensor(actives, dtype=torch.float32),
            "valid_3d_spine": torch.tensor(valid_spine, dtype=torch.bool),
            "is_uncond": torch.tensor(is_uncond_row, dtype=torch.bool),
            "cond": cond,
            "cmask": cmask,
            "sec_embs": sec_embs,
            "sec_roles": sec_roles,
            "sec_facets": sec_facets,
            "sec_provs": sec_provs,
            "sec_valid": sec_valid,
            "reasoning_level": torch.tensor(lvl_ids, dtype=torch.long),
            "facet_only": torch.tensor(facet_only, dtype=torch.bool),
            "is_replay": False,
        }
        if pin_memory:
            for k, v in list(batch.items()):
                if isinstance(v, torch.Tensor):
                    batch[k] = v.pin_memory()
        return batch
