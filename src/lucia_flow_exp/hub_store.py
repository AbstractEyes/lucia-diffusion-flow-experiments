"""
Compact Real-Safetensors Adapter Store & Hugging Face Experiment Uploader
=========================================================================

Stores compact trainable adapter/LoRA checkpoints into the central staging repository:

    AbstractPhil/lucia-diffusion-flow-loras/<model_slug>/<experiment>/<step_folder>/
      adapter_weights.safetensors   (real safetensors with content_sha256 + base_model metadata)
      adapter_config.json           (architecture, rank, targets, trunk_fingerprint)
      metrics.json                  (Val v_MSE, causal deltas, WiSE-FT sweep, 16-layer RMS)
      samples/                      (labeled comparison grids)

Updates `README.md` ONLY inside `<!-- experiments index: start --> ... <!-- experiments index: end -->`
so hand-written notes in the card are preserved cleanly, and retries transient Hub 429/5xx errors.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, TypeVar

import torch
from safetensors.torch import load_file, save_file

DEFAULT_HF_LORA_REPO = "AbstractPhil/lucia-diffusion-flow-loras"
INDEX_START = "<!-- experiments index: start -->"
INDEX_END = "<!-- experiments index: end -->"
GALLERY_START = "<!-- visual gallery: start -->"
GALLERY_END = "<!-- visual gallery: end -->"

_T = TypeVar("_T")


def format_step_folder(step: int) -> str:
    """Canonical step folder name (`step_004000`)."""
    return f"step_{int(step):06d}"


def state_content_sha256(state: Dict[str, torch.Tensor]) -> str:
    """Deterministic SHA-256 across sorted tensor keys, shapes, dtypes, and bytes."""
    h = hashlib.sha256()
    for k in sorted(state.keys()):
        t = state[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def save_adapter_bundle(
    out_dir: Path | str,
    adapter_state: Dict[str, torch.Tensor],
    adapter_config: Dict[str, Any],
    metrics: Optional[Dict[str, Any]] = None,
    *,
    save_dtype: Optional[torch.dtype] = None,
) -> Dict[str, Any]:
    """Save real `.safetensors` weights + `adapter_config.json` + optional `metrics.json`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tensors: Dict[str, torch.Tensor] = {}
    for k, v in adapter_state.items():
        t = v.detach().cpu().contiguous()
        if save_dtype is not None and t.is_floating_point():
            t = t.to(save_dtype)
        tensors[k] = t

    sha = state_content_sha256(tensors)
    cfg = dict(adapter_config)
    cfg["content_sha256"] = sha
    cfg["save_dtype"] = str(save_dtype or "native_fp32")

    st_meta = {
        "format": str(cfg.get("format", "lucia_flow_adapter_v1")),
        "base_model_id": str(cfg.get("base_model_id", "")),
        "trunk_fingerprint": str(cfg.get("trunk_fingerprint", "")),
        "content_sha256": sha,
        "adapter_config_json": json.dumps(cfg, sort_keys=True),
    }

    weights_path = out / "adapter_weights.safetensors"
    save_file(tensors, str(weights_path), metadata=st_meta)
    (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if metrics is not None:
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "out_dir": str(out),
        "weights_path": str(weights_path),
        "content_sha256": sha,
        "num_tensors": len(tensors),
        "bytes": int(weights_path.stat().st_size),
    }


def load_adapter_bundle(bundle_dir: Path | str, *, verify_sha: bool = True) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Load real `.safetensors` adapter weights + `adapter_config.json`, verifying SHA-256 integrity."""
    d = Path(bundle_dir)
    cfg_p = d / "adapter_config.json"
    w_p = d / "adapter_weights.safetensors"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    state = load_file(str(w_p))
    if verify_sha and cfg.get("content_sha256"):
        got = state_content_sha256(state)
        if got != cfg["content_sha256"]:
            raise ValueError(f"Adapter SHA-256 mismatch in {w_p}: expected {cfg['content_sha256']}, got {got}")
    return state, cfg


def merge_index_readme(existing_readme: str, table_markdown: str) -> str:
    """Replace ONLY the region between `INDEX_START` and `INDEX_END`, preserving all manual prose."""
    block = f"{INDEX_START}\n{table_markdown.strip()}\n{INDEX_END}"
    if INDEX_START in existing_readme and INDEX_END in existing_readme:
        pre, rest = existing_readme.split(INDEX_START, 1)
        _, post = rest.split(INDEX_END, 1)
        return pre + block + post
    sep = "\n\n" if existing_readme and not existing_readme.endswith("\n\n") else ""
    return existing_readme + sep + "## Experiments Index\n\n" + block + "\n"


def merge_gallery_readme(existing_readme: str, gallery_markdown: str) -> str:
    """Replace ONLY the region between `GALLERY_START` and `GALLERY_END`, preserving all manual prose."""
    block = f"{GALLERY_START}\n{gallery_markdown.strip()}\n{GALLERY_END}"
    if GALLERY_START in existing_readme and GALLERY_END in existing_readme:
        pre, rest = existing_readme.split(GALLERY_START, 1)
        _, post = rest.split(GALLERY_END, 1)
        return pre + block + post
    sep = "\n\n" if existing_readme and not existing_readme.endswith("\n\n") else ""
    return existing_readme + sep + "## Visual Comparison Sheets\n\n" + block + "\n"


def render_index_table_markdown(rows: Sequence[Dict[str, Any]]) -> str:
    """Render the sorted Experiments Index Markdown table from `index.json` rows."""
    lines = [
        "| Model | Experiment | Step | Optimizer | Mode | Val v_MSE | Layer RMS (mean) | Notes |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        vmse = f"{float(r['val_v_mse']):.5f}" if r.get("val_v_mse") is not None else "—"
        lrms = f"{float(r['layer_rms_mean']):.5f}" if r.get("layer_rms_mean") is not None else "—"
        lines.append(
            f"| `{r['model_slug']}` | `{r['experiment']}` | `{format_step_folder(r['step'])}` "
            f"| `{r.get('optimizer', '—')}` | `{r.get('mode', '—')}` | `{vmse}` | `{lrms}` | {r.get('notes', '')} |"
        )
    return "\n".join(lines)


def _sheet_sort_key(path_str: str) -> Tuple[int, str]:
    name = Path(path_str).name.lower()
    if "landscape" in name and "_s0." not in name:
        return (0, name)
    if "square" in name and "_s0." not in name:
        return (1, name)
    if "portrait" in name and "tall" not in name and "_s0." not in name:
        return (2, name)
    if "tall_portrait" in name and "_s0." not in name:
        return (3, name)
    if "wide" in name and "ultra" not in name and "_s0." not in name:
        return (4, name)
    if "ultrawide" in name and "_s0." not in name:
        return (5, name)
    return (6, name)


def render_visual_gallery_markdown(rows: Sequence[Dict[str, Any]]) -> str:
    """Render embedded Hugging Face comparison sheets for the latest checkpoint of each experiment."""
    latest_by_exp: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in rows:
        sheets = r.get("sample_sheets") or []
        if not sheets:
            continue
        k = (str(r.get("model_slug", "")), str(r.get("experiment", "")))
        prev = latest_by_exp.get(k)
        if prev is None or int(r.get("step", 0)) >= int(prev.get("step", 0)):
            latest_by_exp[k] = r

    if not latest_by_exp:
        return "_No visual comparison sheets uploaded yet._"

    lines: List[str] = [
        "Every comparison grid uses **identical initial noise** and `CFG=5.0` across 6 columns on held-out unseen validation photos:",
        "**`Tags Only [LESS]` | `Plain English` | `Scene Only` (primary text set to null) | `Plain+Tags+Scene [MORE]` | `Wrong Scene` (causal swap) | `Real Ref`**.",
        "",
    ]

    for (_, exp), r in sorted(latest_by_exp.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        step_str = format_step_folder(int(r["step"]))
        vmse = f"{float(r['val_v_mse']):.5f}" if r.get("val_v_mse") is not None else "—"
        lrms = f"{float(r['layer_rms_mean']):.5f}" if r.get("layer_rms_mean") is not None else "—"
        notes = str(r.get("notes", "")).strip()
        sheets = sorted([str(s).lstrip("/") for s in r.get("sample_sheets", [])], key=_sheet_sort_key)
        lines.append(f"### `{exp}` (`{step_str}` · `{r.get('optimizer', '—')}` · `Val v_MSE={vmse}` · `L_rms={lrms}`)")
        if notes:
            lines.append(f"_{notes}_")
        lines.append("")
        primary = sheets[0]
        p_label = Path(primary).stem.replace("_", " ")
        lines.append(f"![{exp} {step_str} — {p_label}]({primary})")
        lines.append("")
        if len(sheets) > 1:
            lines.append(f"<details><summary>View all {len(sheets)} aspect-bucket & scale sheets for <code>{exp}</code> ({step_str})</summary>")
            lines.append("")
            for sp in sheets[1:]:
                s_label = Path(sp).stem.replace("_", " ")
                lines.append(f"**{s_label}**")
                lines.append("")
                lines.append(f"![{exp} {step_str} — {s_label}]({sp})")
                lines.append("")
            lines.append("</details>")
            lines.append("")

    return "\n".join(lines).strip()


def _with_hub_retries(fn: Callable[[], _T], *, what: str, max_tries: int = 6) -> _T:
    delay = 10.0
    for attempt in range(1, max_tries + 1):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc)
            retryable = any(code in msg for code in ("429", "500", "502", "503", "504", "Timeout", "Connection"))
            if not retryable or attempt == max_tries:
                raise
            print(f"  [HUB-RETRY] {what} attempt {attempt}/{max_tries} failed ({msg[:120]}); sleeping {delay:.0f}s", flush=True)
            time.sleep(delay)
            delay = min(120.0, delay * 2.0)
    raise RuntimeError(f"Unreachable retry loop for {what}")


def build_remote_path(model_slug: str, experiment: str, step: int) -> str:
    """Build Phil's canonical Hub folder path `<model_slug>/<experiment>/step_<NNNNNN>`."""
    m = str(model_slug).strip().strip("/")
    e = str(experiment).strip().strip("/")
    return f"{m}/{e}/{format_step_folder(step)}"


def upload_adapter_checkpoint(
    local_dir: Path | str,
    *,
    model_slug: str,
    experiment: str,
    step: int,
    repo_id: str = DEFAULT_HF_LORA_REPO,
    index_row: Optional[Dict[str, Any]] = None,
) -> str:
    """Upload one checkpoint bundle to `repo_id/<model_slug>/<experiment>/step_<NNNNNN>/` and refresh README index & gallery."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    remote_dir = build_remote_path(model_slug, experiment, step)
    local_p = Path(local_dir)
    _with_hub_retries(
        lambda: api.upload_folder(
            folder_path=str(local_p),
            path_in_repo=remote_dir,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Upload {remote_dir}",
        ),
        what=f"upload_folder({remote_dir})",
    )

    if index_row is not None:
        # Discover uploaded PNG sample sheets in local_dir/samples/
        samples_dir = local_p / "samples"
        rel_sheets: List[str] = []
        if samples_dir.is_dir():
            for png in sorted(samples_dir.glob("*.png")):
                rel_sheets.append(f"{remote_dir}/samples/{png.name}")

        # Read/update central index.json and delimited README index + visual gallery cleanly
        rows: List[Dict[str, Any]] = []
        try:
            idx_p = hf_hub_download(repo_id, "index.json", repo_type="model")
            rows = json.loads(Path(idx_p).read_text(encoding="utf-8"))
        except Exception:
            rows = []

        key = (str(model_slug), str(experiment), int(step))
        rows = [r for r in rows if (str(r.get("model_slug")), str(r.get("experiment")), int(r.get("step", -1))) != key]
        row_entry = {
            "model_slug": str(model_slug),
            "experiment": str(experiment),
            "step": int(step),
            "path": remote_dir,
            **index_row,
        }
        if rel_sheets:
            row_entry["sample_sheets"] = rel_sheets
        rows.append(row_entry)
        rows.sort(key=lambda r: (str(r["model_slug"]), str(r["experiment"]), int(r["step"])))

        table_md = render_index_table_markdown(rows)
        gallery_md = render_visual_gallery_markdown(rows)

        try:
            rm_p = hf_hub_download(repo_id, "README.md", repo_type="model")
            existing_rm = Path(rm_p).read_text(encoding="utf-8")
        except Exception:
            existing_rm = "# Lucia Diffusion Flow — Experimental LoRAs & Scene Adapters\n"
        new_rm = merge_index_readme(existing_rm, table_md)
        new_rm = merge_gallery_readme(new_rm, gallery_md)

        _with_hub_retries(
            lambda: api.upload_file(
                path_or_fileobj=(json.dumps(rows, indent=2) + "\n").encode("utf-8"),
                path_in_repo="index.json",
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Update index.json for {remote_dir}",
            ),
            what="upload index.json",
        )
        _with_hub_retries(
            lambda: api.upload_file(
                path_or_fileobj=new_rm.encode("utf-8"),
                path_in_repo="README.md",
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Update experiments index & visual gallery for {remote_dir}",
            ),
            what="upload README.md",
        )

    return f"https://huggingface.co/{repo_id}/tree/main/{remote_dir}"


def refresh_hub_gallery(repo_id: str = DEFAULT_HF_LORA_REPO) -> int:
    """Scan existing repo `index.json` + `samples/*.png` files and refresh README index & visual gallery in place."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    repo_files = set(api.list_repo_files(repo_id=repo_id, repo_type="model"))
    idx_p = hf_hub_download(repo_id, "index.json", repo_type="model")
    rows: List[Dict[str, Any]] = json.loads(Path(idx_p).read_text(encoding="utf-8"))

    for r in rows:
        prefix = f"{str(r['path']).rstrip('/')}/samples/"
        found = sorted([f for f in repo_files if f.startswith(prefix) and f.endswith(".png")], key=_sheet_sort_key)
        if found:
            r["sample_sheets"] = found

    rows.sort(key=lambda r: (str(r["model_slug"]), str(r["experiment"]), int(r["step"])))
    table_md = render_index_table_markdown(rows)
    gallery_md = render_visual_gallery_markdown(rows)

    rm_p = hf_hub_download(repo_id, "README.md", repo_type="model")
    existing_rm = Path(rm_p).read_text(encoding="utf-8")
    new_rm = merge_index_readme(existing_rm, table_md)
    new_rm = merge_gallery_readme(new_rm, gallery_md)

    _with_hub_retries(
        lambda: api.upload_file(
            path_or_fileobj=(json.dumps(rows, indent=2) + "\n").encode("utf-8"),
            path_in_repo="index.json",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Sync sample_sheets into index.json",
        ),
        what="refresh index.json",
    )
    _with_hub_retries(
        lambda: api.upload_file(
            path_or_fileobj=new_rm.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Embed visual comparison sheets on model card",
        ),
        what="refresh README.md gallery",
    )
    return sum(len(r.get("sample_sheets") or []) for r in rows)
