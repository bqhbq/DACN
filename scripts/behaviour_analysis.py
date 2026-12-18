"""
behaviour_analysis.py
---------------------
Agent đã học làm gì: ghi lại từng quyết định trong episode đánh giá trên CityFlow
(cùng cấu hình và seed với ``experiments_cityflow.py``), rồi tổng hợp.

    python -m scripts.behaviour_analysis --workers 4     # trong container; chạy lại thì bỏ qua lần đã có

Ghi ``results/behaviour/{trace.csv, runs.csv}``; replay của một lần chạy (uneven,
seed 0, DQN) vào ``cityflow/sample/behaviour_replay/``.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from scripts import experiments_cityflow as exp

OUT_DIR = exp.ROOT / "results" / "behaviour"
REPLAY_DIR = exp.ROOT / "cityflow" / "sample" / "behaviour_replay"
MODES = ("greedy_queue", "independent")
REPLAY_RUN = ("hetero", "independent", 0)


def collect(job: tuple[str, str, int], episodes: int) -> tuple[dict, list[dict]]:
    """Một lần chạy (kịch bản, phương pháp, seed) kèm trace của episode đánh giá."""
    trace: list[dict] = []
    row, _ = exp.run_one(*job, episodes, trace=trace,
                         replay_dir=REPLAY_DIR if job == REPLAY_RUN else None)
    return row, trace


def main() -> None:
    """Chạy các tổ hợp còn thiếu."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--episodes", type=int, default=20)
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = {(r["scenario"], r["mode"], int(r["seed"])) for r in exp.read_rows(OUT_DIR / "runs.csv")}
    jobs = [(sc, m, s) for s in range(args.seeds) for sc in exp.SCENARIOS for m in MODES
            if (sc, m, s) not in done]
    print(f"{len(jobs)} runs to do", flush=True)
    failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(collect, job, args.episodes): job for job in jobs}
        for i, future in enumerate(as_completed(futures), 1):
            job = futures[future]
            try:
                row, trace = future.result()
            except Exception as exc:  # một lần chạy lỗi không được làm hỏng cả đợt
                failed += 1
                print(f"[{i}/{len(jobs)}] FAILED {job}: {exc!r}", flush=True)
                continue
            exp.append_rows(OUT_DIR / "trace.csv", trace)
            exp.append_rows(OUT_DIR / "runs.csv", [row])
            print(f"[{i}/{len(jobs)}] {job} travel={row['avg_travel_time']:.1f}", flush=True)
    print(f"failed runs: {failed}")


if __name__ == "__main__":
    main()
