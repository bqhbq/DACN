"""
run_ablations.py
----------------
Ablation của phần MARL trên môi trường giả lập: học độc lập, 10 seed, lưu lượng
khác nhau (het) và giống nhau (hom).

    dqn        : DQN, state đầy đủ (mốc so sánh)
    qlearning  : Q-learning một bước (không replay, không target network)
    no_phase   : DQN nhưng state bỏ khối [one-hot pha | elapsed]
    step_5s    : DQN, quyết định mỗi 5 s thay vì 10 s

    python -m scripts.run_ablations --workers 5        # chạy các lần còn thiếu rồi tổng hợp
    python -m scripts.run_ablations --aggregate-only

Ghi ``results/ablation/*.csv`` và ``results/ablation/summary.csv``.
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "ablation"
VARIANTS = {
    "dqn": [],
    "qlearning": ["--algo", "qlearning"],
    "no_phase": ["--include_phase", "0"],
    "step_5s": ["--decision_s", "5"],
}
SETTINGS = {"het": "1", "hom": "0"}
SEEDS = range(10)


def tag(variant: str, setting: str, seed: int) -> str:
    """Tên file kết quả của một lần chạy."""
    return f"{variant}_{setting}_s{seed}"


def run(job: tuple[str, str, int]) -> tuple[str, int, str]:
    """Chạy một lần huấn luyện bằng train_fedmarl.py (1 luồng torch)."""
    variant, setting, seed = job
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
    cmd = [sys.executable, "-m", "scripts.train_fedmarl", "--modes", "independent",
           "--hetero", SETTINGS[setting], "--seed", str(seed),
           "--tag", f"ablation/{tag(variant, setting, seed)}", *VARIANTS[variant]]
    result = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True,
                            encoding="utf-8", errors="replace")
    return tag(variant, setting, seed), result.returncode, result.stderr[-800:]


def queue_of(variant: str, setting: str, seed: int) -> float | None:
    """Hàng đợi trung bình lúc đánh giá; None nếu chưa chạy."""
    path = OUT_DIR / f"{tag(variant, setting, seed)}_summary.csv"
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        return float(next(csv.DictReader(f))["mean_queue"])


def aggregate() -> list[dict]:
    """Mean ± std và hiệu cặp đôi (cùng seed) so với ``dqn``."""
    rows: list[dict] = []
    for setting in SETTINGS:
        ref = {s: queue_of("dqn", setting, s) for s in SEEDS}
        for variant in VARIANTS:
            values = {s: v for s in SEEDS if (v := queue_of(variant, setting, s)) is not None}
            if not values:
                continue
            v = np.array(list(values.values()))
            diff = np.array([values[s] - ref[s] for s in values if ref[s] is not None])
            compare = variant != "dqn" and len(diff) > 1
            rows.append({
                "setting": setting, "variant": variant, "n": len(v),
                "mean_queue": round(float(v.mean()), 2),
                "std": round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 2),
                "diff_vs_dqn": round(float(diff.mean()), 2) if compare else "",
                "diff_std": round(float(diff.std(ddof=1)), 2) if compare else "",
                "dqn_better_in": f"{int((diff > 0).sum())}/{len(diff)}" if compare else "",
            })
    return rows


def main() -> None:
    """Chạy các tổ hợp còn thiếu rồi ghi bảng tổng hợp."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--aggregate-only", action="store_true")
    args = p.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not args.aggregate_only:
        jobs = [(v, st, s) for s in SEEDS for st in SETTINGS for v in VARIANTS
                if queue_of(v, st, s) is None]
        print(f"{len(jobs)} runs to do", flush=True)
        failed = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i, future in enumerate(as_completed([pool.submit(run, j) for j in jobs]), 1):
                name, code, err = future.result()
                failed += code != 0
                print(f"[{i}/{len(jobs)}] {name} exit={code}", err if code else "", flush=True)
        print(f"failed runs: {failed}")

    rows = aggregate()
    if not rows:
        print("No results yet.")
        return
    with (OUT_DIR / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
