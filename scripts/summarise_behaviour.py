"""
summarise_behaviour.py
----------------------
Tổng hợp ``results/behaviour/{trace,runs}.csv`` (do behaviour_analysis.py ghi):

    summary.csv        theo kịch bản × phương pháp × giao lộ: tỉ lệ quyết định để xanh
                       từng pha, tỉ lệ chọn pha đông xe nhất, tỉ lệ đổi pha, bị từ chối
    refusals.csv       số đề xuất bị từ chối và bao nhiêu trong đó ngay sau một lần đổi pha
    repeatability.csv  RL độc lập: trung bình thời gian di chuyển của hai lượt chạy
                       cùng cấu hình và seed (results/cityflow/raw.csv và runs.csv)
    fig_timeline.tex   hàng đợi và pha xanh theo thời gian (uneven, seed 0, giao lộ 1)

    python -m scripts.summarise_behaviour
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "results" / "behaviour"
SCENARIOS = ("light", "medium", "heavy", "hetero")
MODES = ("greedy_queue", "independent")
NUM_PHASES = 4
TIMELINE = ("hetero", "independent", "0", "intersection_1_1")
TIMELINE_DECISIONS = 60


def read(path: Path) -> list[dict]:
    """Đọc một file CSV."""
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(path: Path, rows: list[dict]) -> None:
    """Ghi list dict ra CSV."""
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def queues(row: dict) -> list[int]:
    """Số xe chờ theo pha tại lúc ra quyết định."""
    return [int(row[f"queue_p{k}"]) for k in range(NUM_PHASES)]


def phase_summary(trace: list[dict]) -> list[dict]:
    """Thống kê hành vi theo (kịch bản, phương pháp, giao lộ), gộp mọi seed."""
    out: list[dict] = []
    for sc in SCENARIOS:
        for mode in MODES:
            for inter in ("intersection_1_1", "intersection_2_1"):
                rows = [r for r in trace
                        if (r["scenario"], r["mode"], r["intersection"]) == (sc, mode, inter)]
                if not rows:
                    continue
                share = np.bincount([int(r["phase_after"]) for r in rows],
                                    minlength=NUM_PHASES) / len(rows)
                longest = [queues(r)[int(r["phase_after"])] == max(queues(r))
                           for r in rows if max(queues(r)) > 0]
                out.append({
                    "scenario": sc, "mode": mode, "intersection": inter, "decisions": len(rows),
                    **{f"share_p{k}": round(float(share[k]), 3) for k in range(NUM_PHASES)},
                    "serves_longest": round(float(np.mean(longest)), 3),
                    "switch_rate": round(float(np.mean(
                        [r["phase_after"] != r["phase_before"] for r in rows])), 3),
                    "refused_rate": round(float(np.mean([int(r["refused"]) for r in rows])), 3),
                })
    return out


def refusals(trace: list[dict]) -> list[dict]:
    """Đề xuất bị từ chối, và số xảy ra ở quyết định ngay sau một lần đổi pha."""
    out: list[dict] = []
    for mode in MODES:
        switched: dict[tuple, bool] = {}
        total = after = 0
        for r in trace:                         # trace ghi theo thứ tự quyết định
            if r["mode"] != mode:
                continue
            key = (r["scenario"], r["seed"], r["intersection"])
            if int(r["refused"]):
                total += 1
                after += switched.get(key, False)
            switched[key] = r["phase_after"] != r["phase_before"]
        out.append({"mode": mode, "refused": total, "right_after_a_switch": after})
    return out


def repeatability() -> list[dict]:
    """Hai lượt huấn luyện cùng cấu hình và seed: trung bình và độ lệch từng seed."""
    a = read(ROOT / "results" / "cityflow" / "raw.csv")
    b = read(DIR / "runs.csv")
    out: list[dict] = []
    for sc in SCENARIOS:
        x = {r["seed"]: float(r["avg_travel_time"]) for r in a
             if r["scenario"] == sc and r["mode"] == "independent"}
        y = {r["seed"]: float(r["avg_travel_time"]) for r in b
             if r["scenario"] == sc and r["mode"] == "independent"}
        seeds = sorted(set(x) & set(y))
        diff = np.array([abs(x[s] - y[s]) for s in seeds])
        out.append({
            "scenario": sc, "n": len(seeds),
            "run_a_mean": round(float(np.mean([x[s] for s in seeds])), 1),
            "run_b_mean": round(float(np.mean([y[s] for s in seeds])), 1),
            "max_abs_diff": round(float(diff.max()), 1),
            "seeds_differing": int((diff > 0.05).sum()),
        })
    return out


def timeline(trace: list[dict]) -> str:
    """Hình pgfplots: hàng đợi hai hướng đi thẳng và pha xanh được chọn."""
    sc, mode, seed, inter = TIMELINE
    rows = [r for r in trace
            if (r["scenario"], r["mode"], r["seed"], r["intersection"]) == (sc, mode, seed, inter)]
    rows = sorted(rows, key=lambda r: int(r["decision"]))[:TIMELINE_DECISIONS]
    time = [int(r["decision"]) * 10 for r in rows]
    top = max(max(queues(r)) for r in rows)
    pts = lambda ys: " ".join(f"({t},{y})" for t, y in zip(time, ys))           # noqa: E731
    marks = lambda phase: " ".join(f"({t},{-0.12 * top:.2f})"                    # noqa: E731
                                   for t, r in zip(time, rows) if int(r["phase_after"]) == phase)
    return "\n".join([
        r"\begin{tikzpicture}",
        r"\begin{axis}[width=\textwidth, height=6cm, grid=major, grid style={gray!20},",
        r"  xlabel={Simulated time (s)}, ylabel={Waiting vehicles}, label style={font=\footnotesize},",
        r"  tick label style={font=\footnotesize}, legend columns=2,",
        r"  legend style={at={(0.5,1.03)}, anchor=south, draw=none, font=\footnotesize}]",
        r"\addplot[cA, thick] coordinates {%s};" % pts([queues(r)[0] for r in rows]),
        r"\addplot[cB, thick, dashed] coordinates {%s};" % pts([queues(r)[2] for r in rows]),
        r"\addplot[cA, only marks, mark=square*, mark size=1.6pt] coordinates {%s};" % marks(0),
        r"\addplot[cB, only marks, mark=triangle*, mark size=2pt] coordinates {%s};" % marks(2),
        r"\legend{Queue west/east, Queue south/north, Green west/east, Green south/north}",
        r"\end{axis}", r"\end{tikzpicture}",
    ])


def main() -> None:
    """Ghi các bảng tổng hợp và hình."""
    trace = read(DIR / "trace.csv")
    for name, rows in (("summary", phase_summary(trace)), ("refusals", refusals(trace)),
                       ("repeatability", repeatability())):
        write(DIR / f"{name}.csv", rows)
        print(f"== {name}")
        for r in rows:
            print(r)
    (DIR / "fig_timeline.tex").write_text(timeline(trace), encoding="utf-8")


if __name__ == "__main__":
    main()
