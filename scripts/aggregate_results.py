"""
aggregate_results.py
--------------------
Gop ket qua nhieu seed cua ``train_fedmarl.py`` thanh bang mean +/- std, kem so
sanh CAP DOI voi ``independent`` (cung seed) cho tung mode hoc.

Quy uoc ten file (trong ``results/``): ``<prefix>_<het|hom>_<part>_summary.csv``
  prefix: seed 0 -> ``a``; seed k >= 1 -> ``s<k>``
  part  : ``base`` (fixed_time, greedy_queue, independent),
          ``fl`` (fedavg, fedprox), ``cen`` (centralized)

Vi du:
    python -m scripts.aggregate_results     # in bang + ghi results/multiseed_summary.csv
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
SETTINGS = ("het", "hom")
PARTS = ("base", "fl", "cen")
METRICS = ("mean_queue", "worst_queue", "throughput", "violation_rate")
SEED_PREFIX = {0: "a"}          # seed 0 dung tien to "a"; seed k dung "s<k>"
MODE_ORDER = ("fixed_time", "greedy_queue", "independent", "fedavg", "fedprox", "centralized")
REFERENCE_MODE = "independent"  # moc so sanh cap doi
NO_VARIANCE_MODES = ("fixed_time", "greedy_queue")   # khong huan luyen -> khong doi theo seed
SEED_FILE_RE = re.compile(r"^s(\d+)_(?:het|hom)_(?:base|fl|cen)_summary\.csv$")

# {(setting, mode): {metric: {seed: value}}}
Data = dict[tuple[str, str], dict[str, dict[int, float]]]


def summary_path(seed: int, setting: str, part: str) -> Path:
    """Duong dan file summary cua mot seed / thiet lap / nhom mode."""
    prefix = SEED_PREFIX.get(seed, f"s{seed}")
    return RESULTS_DIR / f"{prefix}_{setting}_{part}_summary.csv"


def discover_seeds() -> list[int]:
    """Cac seed co it nhat mot file summary (seed 0 luon duoc tinh)."""
    seeds = {0}
    for path in RESULTS_DIR.glob("s*_summary.csv"):
        match = SEED_FILE_RE.match(path.name)
        if match:
            seeds.add(int(match.group(1)))
    return sorted(seeds)


def load(seeds: list[int]) -> Data:
    """Doc moi summary co san thanh ``{(setting, mode): {metric: {seed: value}}}``."""
    data: Data = defaultdict(lambda: defaultdict(dict))
    for seed in seeds:
        for setting in SETTINGS:
            for part in PARTS:
                path = summary_path(seed, setting, part)
                if not path.exists():
                    continue
                with path.open(encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        for metric in METRICS:
                            data[(setting, row["mode"])][metric][seed] = float(row[metric])
    return data


def paired_vs_reference(
    data: Data, setting: str, mode: str, metric: str = "mean_queue"
) -> tuple[int, float, float, int]:
    """So sanh cap doi ``mode`` voi ``REFERENCE_MODE`` tren cac seed chung.

    Returns:
        (so seed chung, trung binh hieu, do lech chuan cua hieu, so seed ``mode`` tot hon).
        Hieu = mode - reference; am nghia la ``mode`` tot hon (hang doi thap hon).
    """
    mine = data.get((setting, mode), {}).get(metric, {})
    ref = data.get((setting, REFERENCE_MODE), {}).get(metric, {})
    common = sorted(set(mine) & set(ref))
    if not common:
        return 0, float("nan"), float("nan"), 0
    diff = np.array([mine[s] - ref[s] for s in common])
    std = float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
    return len(diff), float(diff.mean()), std, int((diff < 0).sum())


def main() -> None:
    """In bang mean +/- std, so sanh cap doi, va ghi ``multiseed_summary.csv``."""
    seeds = discover_seeds()
    data = load(seeds)
    rows: list[dict] = []
    for setting in SETTINGS:
        print(f"\n=== {setting} | seeds found: {seeds} | mean_queue: lower is better ===")
        print(f"{'mode':13s}{'queue mean +/- std':>22s}{'throughput':>12s}{'viol':>8s}{'n':>4s}"
              f"   vs {REFERENCE_MODE} (paired)")
        for mode in MODE_ORDER:
            metrics = data.get((setting, mode))
            if not metrics:
                continue
            values = {m: np.array(list(v.values())) for m, v in metrics.items()}
            n = len(values["mean_queue"])
            row: dict = {"setting": setting, "mode": mode, "n_seeds": n}
            for metric in METRICS:
                v = values[metric]
                row[f"{metric}_mean"] = float(v.mean())
                row[f"{metric}_std"] = float(v.std(ddof=1)) if n > 1 else 0.0
            pn, pmean, pstd, wins = paired_vs_reference(data, setting, mode)
            row.update(paired_n=pn, paired_diff_mean=pmean, paired_diff_std=pstd, paired_wins=wins)
            rows.append(row)
            paired = ""
            if mode not in NO_VARIANCE_MODES and mode != REFERENCE_MODE and pn:
                paired = f"{pmean:+7.1f} +/- {pstd:5.1f}  (better in {wins}/{pn} seeds)"
            print(f"{mode:13s}{row['mean_queue_mean']:12.1f} +/- {row['mean_queue_std']:5.1f}"
                  f"{row['throughput_mean']:12.0f}{row['violation_rate_mean']:8.3f}{n:4d}   {paired}")
    if rows:
        out = RESULTS_DIR / "multiseed_summary.csv"
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote results/{out.name}")


if __name__ == "__main__":
    main()
