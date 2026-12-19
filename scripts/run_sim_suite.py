"""Chạy bộ mô phỏng của Chương 4 bằng cityflow/tools/simulate.py và gộp kết quả.

Chạy trong container, từ gốc repo:  python -m scripts.run_sim_suite
Ghi vào results/sim/: runs.csv, queue.csv, phase_trace.csv, replays/ (để vẽ hình).
"""
from __future__ import annotations

import csv
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HERE = REPO / "results" / "sim"
sys.path.insert(0, str(REPO / "cityflow" / "tools"))
from simulate import METHODS, SimConfig, run  # noqa: E402

WORK = REPO / "cityflow" / "sample" / "suite"
SEEDS = (0, 1, 2)
TRACE_CASE = ("grid1x2", "heavy", "greedy_queue")
HETERO_1X2 = {"road_1_0_1": 3, "road_1_2_3": 3, "road_2_0_1": 15, "road_2_2_3": 15}

# (mạng lưới, kịch bản) -> tham số của simulate.py
CASES: dict[tuple[str, str], dict] = {
    ("grid1x2", "light"): dict(rows=1, cols=2, interval=10),
    ("grid1x2", "medium"): dict(rows=1, cols=2, interval=5),
    ("grid1x2", "heavy"): dict(rows=1, cols=2, interval=2),
    ("grid1x2", "hetero"): dict(rows=1, cols=2, interval=10, route_interval=HETERO_1X2),
    ("arterial1x5", "arterial"): dict(rows=1, cols=5, interval=12,
                                      route_interval={"road_0_1_0": 3, "road_6_1_2": 3}),
    ("grid3x3", "medium"): dict(rows=3, cols=3, interval=5),
    ("grid3x3_turn", "turn"): dict(rows=3, cols=3, turn=True, interval=10),
    ("grid5x5", "medium"): dict(rows=5, cols=5, interval=5),
}


def one(net: str, scenario: str, method: str, seed: int) -> tuple[dict, list[dict], list[dict]]:
    """Chạy một ca; trả (dòng KPI, chuỗi hàng đợi, nhật ký pha)."""
    out = WORK / f"{net}_{scenario}_{method}_{seed}"
    keep = seed == 0 and method == "greedy_queue"
    traced = (net, scenario, method) == TRACE_CASE and seed == 0
    cfg = SimConfig(method=method, seed=seed, replay=keep, trace=traced, out=out,
                    **CASES[(net, scenario)])
    kpi = run(cfg)
    kpi = {"network": net, "scenario": scenario, **{k: v for k, v in kpi.items() if k != "network"}}
    tag = {"network": net, "scenario": scenario, "method": method, "seed": seed}
    queue = [{**tag, **r} for r in _read(out / "queue.csv")]
    trace = _read(out / "phase_trace.csv") if traced else []
    if keep:
        shutil.copytree(out / "render", HERE / "replays" / f"{net}_{scenario}", dirs_exist_ok=True)
    if seed == 0 and method == METHODS[0]:
        (HERE / "roadnets").mkdir(exist_ok=True)
        shutil.copy(out / "roadnet.json", HERE / "roadnets" / f"{net}.json")
    shutil.rmtree(out, ignore_errors=True)
    return kpi, queue, trace


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    """Chạy mọi ca song song rồi ghi CSV."""
    HERE.mkdir(parents=True, exist_ok=True)
    jobs = [(n, s, m, seed) for (n, s) in CASES for m in METHODS for seed in SEEDS]
    runs, queue, trace = [], [], []
    with ProcessPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(one, *j): j for j in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                kpi, q, t = fut.result()
            except Exception as exc:  # một ca lỗi không dừng cả bộ
                print(f"[{i}/{len(jobs)}] FAILED {futs[fut]}: {exc!r}", flush=True)
                continue
            runs.append(kpi); queue += q; trace += t
            print(f"[{i}/{len(jobs)}] {futs[fut]} travel={kpi['avg_travel_time']}", flush=True)
    runs.sort(key=lambda r: (r["network"], r["scenario"], r["method"], r["seed"]))
    _write(HERE / "runs.csv", runs)
    _write(HERE / "queue.csv", queue)
    _write(HERE / "phase_trace.csv", trace)


if __name__ == "__main__":
    main()
