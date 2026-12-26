"""为 dataset_v4（500 条 · 双固定相机）构建快速帧缓存（两个 uint8 memmap）。

只读取 dataset_v4，不修改旧数据集；输出写入 training_v4/cache/：
  frames_cam0_u8.npy  [total_frames, 128, 128, 3] uint8
  frames_cam1_u8.npy  [total_frames, 128, 128, 3] uint8
  index.json          episode_id -> offset / frame_count

用法（项目根目录）:
  python training_v4/build_frame_cache_v4.py --workers 8
"""
import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "dataset_v4"
DEFAULT_CACHE = ROOT / "training_v4" / "cache"
VIEWS = ("cam0", "cam1")


def _load_episode(args):
    ep_id, data_dir = args
    dec_path = Path(data_dir) / "episodes" / ep_id / "decisions.json"
    with open(dec_path, "r", encoding="utf-8") as f:
        dec = json.load(f)
    n = len(dec["arrays"]["times"])
    out = []
    for view in VIEWS:
        frames_dir = Path(data_dir) / "episodes" / ep_id / "frames" / view
        arr = np.empty((n, 128, 128, 3), dtype=np.uint8)
        for i in range(n):
            p = frames_dir / f"{i:06d}.png"
            img = Image.open(p).convert("RGB")
            if img.size != (128, 128):
                img = img.resize((128, 128), Image.BILINEAR)
            arr[i] = np.asarray(img, dtype=np.uint8)
        out.append(arr)
    return ep_id, out[0], out[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA))
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    data_dir = Path(args.data_dir).resolve()
    cache_dir = Path(args.cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    index_path = cache_dir / "index.json"
    path0 = cache_dir / "frames_cam0_u8.npy"
    path1 = cache_dir / "frames_cam1_u8.npy"

    episodes_dir = data_dir / "episodes"
    ep_ids = sorted(p.name for p in episodes_dir.iterdir() if p.is_dir() and p.name.startswith("ep_"))
    counts = {}
    total = 0
    for ep in ep_ids:
        with open(episodes_dir / ep / "decisions.json", "r", encoding="utf-8") as f:
            dec = json.load(f)
        n = len(dec["arrays"]["times"])
        counts[ep] = n
        total += n
    print(f"[cache-v4] episodes={len(ep_ids)} total_frames={total} per_view_GB={total * 128 * 128 * 3 / 1e9:.2f}", flush=True)

    mm0 = np.memmap(str(path0), dtype=np.uint8, mode="w+", shape=(total, 128, 128, 3))
    mm1 = np.memmap(str(path1), dtype=np.uint8, mode="w+", shape=(total, 128, 128, 3))
    offsets = {}
    offset = 0
    t0 = time.time()
    tasks = [(ep, str(data_dir)) for ep in ep_ids]
    with Pool(processes=max(1, args.workers)) as pool:
        for k, (ep_id, arr0, arr1) in enumerate(pool.imap(_load_episode, tasks, chunksize=1)):
            n = arr0.shape[0]
            if n != counts[ep_id] or arr1.shape[0] != n:
                raise RuntimeError(f"frame count mismatch for {ep_id}")
            mm0[offset:offset + n] = arr0
            mm1[offset:offset + n] = arr1
            offsets[ep_id] = {"offset": offset, "n_frames": n}
            offset += n
            if (k + 1) % 50 == 0 or (k + 1) == len(ep_ids):
                mm0.flush(); mm1.flush()
                print(f"[cache-v4] {k + 1}/{len(ep_ids)} episodes frames={offset} elapsed={time.time() - t0:.1f}s", flush=True)
    del mm0, mm1
    index = {
        "version": "v4-dual-view-frame-cache",
        "data_dir": str(data_dir),
        "views": list(VIEWS),
        "frame_file_cam0": path0.name,
        "frame_file_cam1": path1.name,
        "shape": [total, 128, 128, 3],
        "dtype": "uint8",
        "total_frames": total,
        "episodes": offsets,
    }
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False)
    print(f"[cache-v4] done total_frames={total} elapsed={time.time() - t0:.1f}s -> {cache_dir}", flush=True)


if __name__ == "__main__":
    main()
