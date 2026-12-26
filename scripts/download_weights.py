#!/usr/bin/env python3
"""Download SafeSplit model weights from GitHub Releases and place them in the repo.

Usage (from the repository root):
  python scripts/download_weights.py --list
  python scripts/download_weights.py --set v10
  python scripts/download_weights.py --set full1000
  python scripts/download_weights.py --set vla
  python scripts/download_weights.py --set all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "weights" / "manifest.json"

SETS = {
    "v10": {"v8_pure_base_v10"},
    "full1000": {"v8_pure_base_full1000"},
    "vla": {"v8_vla_sensor_nohist_20ep_rest500"},
}
SETS["all"] = set().union(*SETS.values())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_one(item: dict, base_url: str, force: bool) -> bool:
    target = ROOT / item["target"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not force:
        if sha256_file(target) == item["sha256"]:
            print(f"SKIP (already verified): {item['target']}")
            return True
        print(f"WARNING: existing file checksum mismatch, replacing: {item['target']}")

    url = base_url + item["name"]
    print(f"DOWNLOAD {item['name']} ({item['size_bytes'] / 1048576:.1f} MiB)")
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=item["name"] + ".", suffix=".part", dir=str(target.parent))
    os.close(tmp_fd)
    tmp = Path(tmp_name)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "safesplit-download-weights"})
        with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
        digest = sha256_file(tmp)
        if digest != item["sha256"]:
            raise RuntimeError(f"SHA256 mismatch for {item['name']}: got {digest}, expected {item['sha256']}")
        if tmp.stat().st_size != item["size_bytes"]:
            raise RuntimeError(f"Size mismatch for {item['name']}: got {tmp.stat().st_size}, expected {item['size_bytes']}")
        tmp.replace(target)
        print(f"OK -> {item['target']}")
        return True
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def main() -> int:
    ap = argparse.ArgumentParser(description="Download SafeSplit weights from GitHub Releases.")
    ap.add_argument("--set", choices=sorted(SETS.keys()), default="v10", help="Weight set to download (default: v10).")
    ap.add_argument("--list", action="store_true", help="List manifest entries without downloading.")
    ap.add_argument("--force", action="store_true", help="Re-download even if the file already passes verification.")
    args = ap.parse_args()

    if not MANIFEST.exists():
        print(f"manifest not found: {MANIFEST}", file=sys.stderr)
        return 1
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    desired = SETS[args.set]

    if args.list:
        print(f"{manifest['project']} {manifest['release']} weights ({manifest['license']}):")
        for item in manifest["weights"]:
            print(f"  [{item['version']}] {item['name']} ({item['size_bytes'] / 1048576:.2f} MiB)")
            print(f"      -> {item['target']}")
        return 0

    failed = 0
    for item in manifest["weights"]:
        if item["version"] not in desired:
            continue
        try:
            download_one(item, manifest["base_url"], args.force)
        except Exception as e:
            failed += 1
            print(f"FAILED {item['name']}: {e}", file=sys.stderr)
    if failed:
        print(f"{failed} download(s) failed. If GitHub is unreachable directly, retry with HTTPS_PROXY set.", file=sys.stderr)
        return 1
    print("All requested weights downloaded and verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
