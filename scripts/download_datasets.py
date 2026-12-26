#!/usr/bin/env python3
"""Download SafeSplit dataset bundles from GitHub Releases, verify and extract them.

Usage (from the repository root):
  python scripts/download_datasets.py --list
  python scripts/download_datasets.py --set v8
  python scripts/download_datasets.py --set v10
  python scripts/download_datasets.py --set all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "datasets" / "manifest.json"

SETS = {
    "v8": {"v8"},
    "v10": {"v10"},
}
SETS["all"] = set().union(*SETS.values())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_extract(zip_path: Path, root: Path) -> int:
    root_res = root.resolve()
    count = 0
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = info.filename.replace("\\", "/")
            rel_path = Path(rel)
            if rel_path.is_absolute() or ".." in rel_path.parts:
                raise RuntimeError(f"unsafe path in archive: {info.filename}")
            dest = (root / rel_path).resolve()
            if root_res not in dest.parents:
                raise RuntimeError(f"archive path escapes repository: {info.filename}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out, length=1024 * 1024)
            count += 1
    return count


def download_one(item: dict, base_url: str, force: bool, keep_zip: bool) -> bool:
    targets = [ROOT / d for d in item["contains"]]
    if not force and all(t.is_dir() and any(t.iterdir()) for t in targets):
        print(f"SKIP (already present): {', '.join(item['contains'])}")
        return True

    zip_path = ROOT / item["name"]
    part_path = ROOT / (item["name"] + ".part")
    try:
        if zip_path.exists():
            if zip_path.stat().st_size == item["size_bytes"] and sha256_file(zip_path) == item["sha256"]:
                print(f"REUSE verified archive: {item['name']}")
            else:
                zip_path.unlink()
        if not zip_path.exists():
            url = base_url + item["name"]
            print(f"DOWNLOAD {item['name']} ({item['size_bytes'] / 1048576:.1f} MiB)")
            req = urllib.request.Request(url, headers={"User-Agent": "safesplit-download-datasets"})
            with urllib.request.urlopen(req, timeout=120) as resp, part_path.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
            if part_path.stat().st_size != item["size_bytes"]:
                raise RuntimeError(f"size mismatch: got {part_path.stat().st_size}, expected {item['size_bytes']}")
            digest = sha256_file(part_path)
            if digest != item["sha256"]:
                raise RuntimeError(f"SHA256 mismatch: got {digest}, expected {item['sha256']}")
            part_path.replace(zip_path)
            print(f"OK archive verified: {item['name']}")

        print(f"EXTRACT {item['name']} -> {', '.join(item['contains'])}")
        n = safe_extract(zip_path, ROOT)
        print(f"OK extracted {n} files")
        if not keep_zip:
            zip_path.unlink(missing_ok=True)
        return True
    except Exception:
        try:
            part_path.unlink(missing_ok=True)
        except OSError:
            pass
        if zip_path.exists():
            # Keep a verified archive for retry if extraction failed midway.
            print(f"NOTE: verified archive kept at {zip_path} for retry.", file=sys.stderr)
        raise


def main() -> int:
    ap = argparse.ArgumentParser(description="Download SafeSplit datasets from GitHub Releases.")
    ap.add_argument("--set", choices=sorted(SETS.keys()), default="all", help="Dataset bundle to download (default: all).")
    ap.add_argument("--list", action="store_true", help="List manifest entries without downloading.")
    ap.add_argument("--force", action="store_true", help="Re-download/extract even if the dataset directories exist.")
    ap.add_argument("--keep-zip", action="store_true", help="Keep the downloaded zip after successful extraction.")
    args = ap.parse_args()

    if not MANIFEST.exists():
        print(f"manifest not found: {MANIFEST}", file=sys.stderr)
        return 1
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    desired = SETS[args.set]

    if args.list:
        print(f"{manifest['project']} {manifest['release']} datasets ({manifest['license']}):")
        for item in manifest["datasets"]:
            print(f"  [{item['bundle_id']}] {item['name']} ({item['size_bytes'] / 1048576:.2f} MiB)")
            print(f"      models: {', '.join(item['models'])}")
            print(f"      contains: {', '.join(item['contains'])} | {item['episodes']} episodes | split {item['split']}")
        return 0

    failed = 0
    for item in manifest["datasets"]:
        if item["bundle_id"] not in desired:
            continue
        try:
            download_one(item, manifest["base_url"], args.force, args.keep_zip)
        except Exception as e:
            failed += 1
            print(f"FAILED {item['name']}: {e}", file=sys.stderr)
    if failed:
        print(f"{failed} dataset(s) failed. If GitHub is unreachable directly, retry with HTTPS_PROXY set.", file=sys.stderr)
        return 1
    print("All requested datasets downloaded, verified and extracted.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
