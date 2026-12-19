"""Vẽ hình cho Chương 4 từ kết quả env_checks.py.

Chạy trong container:  python -m scripts.plot_sim_figures
Đọc results/sim/, ghi PDF vào report/main/4/resource/.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
HERE = REPO / "results" / "sim"
RES = REPO / "report" / "main" / "4" / "resource"
SNAPSHOT_STEP = 900
METHOD_STYLE = {
    "fixed_time": ("#9e9e9e", "fixed\\_time"),
    "fixed_2phase": ("#1f77b4", "fixed\\_2phase"),
    "greedy_queue": ("#d62728", "greedy\\_queue"),
}
NET_TITLE = {
    "grid1x2_heavy": "Lưới 1×2 (heavy)",
    "arterial1x5_arterial": "Trục chính 1×5",
    "grid3x3_medium": "Lưới 3×3, đi thẳng",
    "grid3x3_turn_turn": "Lưới 3×3, có rẽ",
    "grid5x5_medium": "Lưới 5×5",
}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "text.usetex": False, "pdf.fonttype": 42})


def label(method: str) -> str:
    """Tên phương pháp hiển thị (bỏ ký tự escape LaTeX)."""
    return METHOD_STYLE[method][1].replace("\\", "")


def draw_snapshot(ax: plt.Axes, replay_dir: Path, step: int) -> None:
    """Vẽ mạng lưới và vị trí xe tại một bước từ tệp replay của CityFlow."""
    static = json.loads((replay_dir / "replay_roadnet.json").read_text())["static"]
    segs = []
    for e in static["edges"]:
        pts = e["points"]
        segs += [[tuple(pts[i]), tuple(pts[i + 1])]
                 for i in range(len(pts) - 1)]
    ax.add_collection(LineCollection(segs, colors="#cfcfcf", linewidths=3.5, zorder=1))
    for n in static["nodes"]:
        x, y = n["point"]
        if n["virtual"]:
            ax.plot(x, y, "o", ms=3, color="#bbbbbb", zorder=2)
        else:
            ax.plot(x, y, "s", ms=6, color="#444444", zorder=2)
    with (replay_dir / "replay.txt").open() as f:
        for i, line in enumerate(f):
            if i == step:
                cars = [c.split() for c in line.split(";")[0].split(",") if c.strip()]
                break
    xs = [float(c[0]) for c in cars]
    ys = [float(c[1]) for c in cars]
    ax.scatter(xs, ys, s=2.5, color="#d62728", zorder=3, linewidths=0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"{len(cars)} xe", fontsize=8, loc="right")


def fig_networks() -> None:
    """Hình 5 mạng lưới kèm vị trí xe tại t = SNAPSHOT_STEP."""
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.2),
                             gridspec_kw={"width_ratios": [1.1, 2.0, 1.0, 1.0, 1.4]})
    for ax, (key, title) in zip(axes, NET_TITLE.items()):
        draw_snapshot(ax, HERE / "replays" / key, SNAPSHOT_STEP)
        ax.set_title(title, fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(RES / "sim-networks.pdf", bbox_inches="tight")
    fig.savefig(RES / "sim-networks.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_queue(q: pd.DataFrame) -> None:
    """Tổng số xe chờ theo thời gian: lưới 1×2 (4 kịch bản) và 3 mạng còn lại."""
    q = q[q.seed == 0]
    panels = [("grid1x2", s, f"Lưới 1×2 — {s}") for s in ("light", "medium", "heavy", "hetero")]
    panels += [("arterial1x5", "arterial", "Trục chính 1×5"),
               ("grid3x3", "medium", "Lưới 3×3, đi thẳng"),
               ("grid3x3_turn", "turn", "Lưới 3×3, có rẽ"),
               ("grid5x5", "medium", "Lưới 5×5")]
    fig, axes = plt.subplots(3, 3, figsize=(10, 7.2))
    axes = axes.ravel()
    for ax, (net, sc, title) in zip(axes, panels):
        for m, (color, _) in METHOD_STYLE.items():
            d = q[(q.network == net) & (q.scenario == sc) & (q.method == m)]
            ax.plot(d.t / 60, d.waiting, color=color, lw=1.1, label=label(m))
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlabel("Thời gian (phút)")
        ax.set_xlim(0, 30)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Số xe chờ")
    axes[3].set_ylabel("Số xe chờ")
    axes[6].set_ylabel("Số xe chờ")
    axes[-1].axis("off")
    h, lab = axes[0].get_legend_handles_labels()
    axes[-1].legend(h, lab, loc="center", frameon=False, title="Phương pháp")
    fig.tight_layout()
    fig.savefig(RES / "sim-queue.pdf", bbox_inches="tight")
    fig.savefig(RES / "sim-queue.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_phase(trace: pd.DataFrame, t0: int = 0, t1: int = 240) -> None:
    """Đồng hồ pha của intersection_1_1: pha xanh, khoảng vàng, thời gian xanh đã trôi."""
    d = trace[(trace.intersection == "intersection_1_1") & (trace.step > t0) & (trace.step <= t1)]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 3.4), sharex=True,
                                 gridspec_kw={"height_ratios": [1.2, 1]})
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    for _, r in d.iterrows():
        c = "#f2c200" if r.yellow else colors[int(r.green)]
        y = -1 if r.yellow else int(r.green)
        a1.barh(y, 1, left=r.step - 1, height=0.8, color=c, linewidth=0)
    a1.set_yticks([-1, 0, 1, 2, 3])
    a1.set_yticklabels(["vàng", "k=0", "k=1", "k=2", "k=3"])
    a1.set_ylabel("Pha")
    a1.invert_yaxis()
    for t in range(t0, t1 + 1, 10):
        a1.axvline(t, color="#dddddd", lw=0.5, zorder=0)
    a2.plot(d.step, d.green_elapsed, color="#333333", lw=1)
    a2.axhline(10, color="#d62728", ls="--", lw=0.8)
    a2.text(t1, 10.5, "xanh tối thiểu 10 s", color="#d62728", ha="right", fontsize=8)
    a2.set_ylabel("Xanh đã trôi (s)")
    a2.set_xlabel("Bước mô phỏng (s)")
    a2.set_xlim(t0, t1)
    fig.tight_layout()
    fig.savefig(RES / "sim-phase-trace.pdf", bbox_inches="tight")
    fig.savefig(RES / "sim-phase-trace.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Vẽ mọi hình."""
    RES.mkdir(parents=True, exist_ok=True)
    fig_networks()
    fig_queue(pd.read_csv(HERE / "queue.csv"))
    fig_phase(pd.read_csv(HERE / "phase_trace.csv"))


if __name__ == "__main__":
    main()
