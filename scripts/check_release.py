#!/usr/bin/env python3
"""Static sanity checks for the open-source release folder.

Checks:
  * no local absolute paths or obvious secrets in tracked text files
  * no binary dataset/model/checkpoint assets
  * required top-level files and report paths exist
Run from anywhere:  python scripts/check_release.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TEXT_EXT = {
    ".py", ".js", ".mjs", ".ts", ".json", ".md", ".yaml", ".yml", ".txt",
    ".html", ".css", ".toml", ".cfg", ".ini", ".sh", ".bat", ".ps1",
}
FORBIDDEN_DIRS = {
    "node_modules", "test/shots", "__pycache__", ".venv", ".git",
}
FORBIDDEN_SUFFIXES = {".pt", ".pth", ".npy", ".npz", ".pkl", ".ckpt", ".onnx", ".png", ".jpg", ".jpeg", ".zip"}
REQUIRED = [
    "README.md",
    "LICENSE",
    "requirements.txt",
    "package.json",
    ".gitignore",
    "model-test.html",
    "server/infer_server.py",
    "docs/architecture.md",
    "docs/datasets.md",
    "docs/checkpoints.md",
    "docs/benchmarks.md",
    "benchmarks/README.md",
    "weights/README.md",
    "weights/manifest.json",
    "scripts/download_weights.py",
    "datasets/README.md",
    "datasets/manifest.json",
    "scripts/download_datasets.py",
    "benchmarks/reports/random_init_20_v8_pure_base_v10_report.json",
    "benchmarks/reports/random_init_30_broadpose_v8_pure_base_v10_report.json",
    "benchmarks/reports/obstacle_block_v8_pure_base_v10_report.json",
]

PATH_PATTERNS = [
    re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+", re.I),
    re.compile(r"C:[\\/]+Users[\\/]+webot", re.I),
    re.compile(r"Desktop[\\/]+机器人训练模型", re.I),
    re.compile(r"miniconda3", re.I),
]
SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"(?i)api[_-]?key\s*[:=]\s*['\"][A-Za-z0-9_\-]{16,}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
]


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def main() -> int:
    errors: list[str] = []
    for item in REQUIRED:
        if not (ROOT / item).exists():
            errors.append(f"missing required file: {item}")

    files = []
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        r = rel(p)
        if any(part in FORBIDDEN_DIRS for part in p.parts):
            continue
        files.append(p)

    binary_hits = [rel(p) for p in files if p.suffix.lower() in FORBIDDEN_SUFFIXES]
    for r in binary_hits:
        errors.append(f"forbidden asset/binary: {r}")

    path_hits = []
    for p in files:
        if p.suffix.lower() not in TEXT_EXT or rel(p) == "scripts/check_release.py":
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for pat in PATH_PATTERNS:
            if pat.search(text):
                path_hits.append(rel(p))
                break
        for pat in SECRET_PATTERNS:
            if pat.search(text):
                errors.append(f"possible secret pattern in {rel(p)}")
                break
    for r in path_hits:
        errors.append(f"local absolute path in {r}")

    total_bytes = sum(p.stat().st_size for p in files)
    print(f"release root: {ROOT}")
    print(f"checked files: {len(files)}  size: {total_bytes / 1024 / 1024:.2f} MiB")
    if errors:
        print(f"FAILED ({len(errors)} issue(s)):")
        for e in errors:
            print(f"  - {e}")
        return 1
    print("PASS: no local absolute paths, secrets, or bundled dataset/model assets found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
