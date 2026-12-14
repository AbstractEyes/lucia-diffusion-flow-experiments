#!/usr/bin/env python3
"""Refresh `index.json` and embed visual comparison sheets into `README.md` on Hugging Face."""

from __future__ import annotations

import argparse

from lucia_flow_exp.hub_store import DEFAULT_HF_LORA_REPO, refresh_hub_gallery


def main() -> None:
    ap = argparse.ArgumentParser(description="Refresh HF experiments table and visual sheet gallery on README.md.")
    ap.add_argument("--repo-id", default=DEFAULT_HF_LORA_REPO)
    args = ap.parse_args()
    n = refresh_hub_gallery(args.repo_id)
    print(f"[HUB-GALLERY] Refreshed {args.repo_id} README.md & index.json ({n} sheet paths indexed).", flush=True)


if __name__ == "__main__":
    main()
