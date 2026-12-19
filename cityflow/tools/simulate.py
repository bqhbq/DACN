"""Chạy một mô phỏng CityFlow trên lưới bất kỳ với một phương pháp điều khiển theo luật.

Script tự chứa: chỉ cần ``cityflow`` và ``numpy`` (không cần PyTorch hay mã tác tử).
Chạy trong container, từ gốc repo:

    python cityflow/tools/simulate.py --rows 5 --cols 5 --interval 5 --replay
    python cityflow/tools/simulate.py --rows 3 --cols 3 --turn --interval 10 --method fixed_time
    python cityflow/tools/simulate.py --rows 1 --cols 5 --interval 12 \\
        --route-interval road_0_1_0=3 road_6_1_2=3          # trục chính: trục ngang đông hơn

Kết quả ghi vào ``--out`` (mặc định cityflow/sample/sim/<tên lưới>/):
    roadnet.json, flow.json, config.json   kịch bản đã sinh
    summary.json                           các chỉ số của episode
    queue.csv                              tổng số xe chờ tại mỗi lần quyết định
    phase_trace.csv                        (nếu --trace) pha đèn của mọi nút ở từng giây
    render/replay_roadnet.json, replay.txt (nếu --replay) để mở bằng cityflow/frontend
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

try:
    import cityflow
except ImportError as exc:  # chỉ có trong container
    raise SystemExit("Không import được cityflow: hãy chạy trong container Docker.") from exc

logger = logging.getLogger("simulate")

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parents[1]
GENERATOR_CANDIDATES = (
    TOOLS_DIR / "generators" / "generate_grid_scenario.py",
    TOOLS_DIR / "generator" / "generate_grid_scenario.py",
)
DEFAULT_OUT = REPO_ROOT / "cityflow" / "sample" / "sim"
RIGHT_TURN = "turn_right"
METHODS = ("fixed_time", "fixed_2phase", "greedy_queue")
FIXED_GREEN_DECISIONS = 2   # phương pháp thời gian cố định giữ mỗi pha 2 lần quyết định


@dataclass
class SimConfig:
    """Tham số của một lần mô phỏng."""

    rows: int = 1
    cols: int = 2
    turn: bool = False
    road_length: int = 300
    interval: float = 5.0
    route_interval: dict[str, float] = field(default_factory=dict)
    method: str = "greedy_queue"
    steps: int = 1800
    seed: int = 0
    decision_interval: int = 10
    min_green: int = 10
    yellow_time: int = 3
    replay: bool = False
    trace: bool = False
    out: Path | None = None

    @property
    def name(self) -> str:
        """Tên thư mục mặc định, ví dụ grid5x5 hoặc grid3x3_turn."""
        return f"grid{self.rows}x{self.cols}" + ("_turn" if self.turn else "")


class SignalController:
    """Cầu nối giữa bộ điều khiển và đèn của MỘT nút giao trong CityFlow.

    Thực thi xanh tối thiểu và đèn vàng; bộ điều khiển chỉ gửi chỉ số pha xanh k.
    """

    def __init__(self, engine: Any, intersection: dict, roads: dict[str, dict],
                 min_green: int, yellow_time: int) -> None:
        self.engine = engine
        self.intersection_id: str = intersection["id"]
        self.min_green = min_green
        self.yellow_time = yellow_time
        self.incoming_lanes = [
            f"{rid}_{k}" for rid in intersection["roads"]
            if roads[rid]["endIntersection"] == self.intersection_id
            for k in range(len(roads[rid]["lanes"]))
        ]
        road_links = intersection["roadLinks"]
        phases = intersection["trafficLight"]["lightphases"]
        self.green_phases: list[int] = []
        self.yellow_phase: int | None = None
        for phase_id, phase in enumerate(phases):
            if any(road_links[l]["type"] != RIGHT_TURN for l in phase["availableRoadLinks"]):
                self.green_phases.append(phase_id)
            elif self.yellow_phase is None:
                self.yellow_phase = phase_id
        if not self.green_phases:
            raise ValueError(f"{self.intersection_id}: không có pha xanh nào")
        self.current_green = 0
        self._pending_green: int | None = None
        self._yellow_left = 0
        self._green_elapsed = 0
        self.switch_count = 0
        self.proposals = 0
        self.blocked_counts = {"min_green": 0, "in_transition": 0}
        self._set_phase(self.green_phases[0])

    @property
    def num_phases(self) -> int:
        """Số pha xanh mà bộ điều khiển được chọn."""
        return len(self.green_phases)

    @property
    def in_yellow(self) -> bool:
        """True khi đang ở pha vàng."""
        return self._pending_green is not None

    def _set_phase(self, phase_id: int) -> None:
        self.engine.set_tl_phase(self.intersection_id, phase_id)

    def apply_action(self, action: int) -> str:
        """Nhận pha xanh mong muốn; trả 'keep', 'switch' hoặc 'blocked'."""
        if not 0 <= action < self.num_phases:
            raise ValueError(f"{self.intersection_id}: pha {action} ngoài [0, {self.num_phases})")
        self.proposals += 1
        if action == self.current_green and self._pending_green is None:
            return "keep"
        if self._pending_green is not None:
            self.blocked_counts["in_transition"] += 1
            return "blocked"
        if self._green_elapsed < self.min_green:
            self.blocked_counts["min_green"] += 1
            return "blocked"
        self.switch_count += 1
        if self.yellow_phase is None or self.yellow_time <= 0:
            self._start_green(action)
        else:
            self._pending_green = action
            self._yellow_left = self.yellow_time
            self._set_phase(self.yellow_phase)
        return "switch"

    def tick(self) -> None:
        """Cập nhật đồng hồ pha; gọi đúng một lần sau mỗi engine.next_step()."""
        if self._pending_green is None:
            self._green_elapsed += 1
            return
        self._yellow_left -= 1
        if self._yellow_left <= 0:
            self._start_green(self._pending_green)

    def _start_green(self, green_idx: int) -> None:
        self.current_green = green_idx
        self._pending_green = None
        self._green_elapsed = 0
        self._set_phase(self.green_phases[green_idx])


def served_lanes(intersection: dict, phase_id: int) -> list[str]:
    """Làn vào được một pha phục vụ (bỏ rẽ phải vì luôn được đi)."""
    lanes: set[str] = set()
    for link_id in intersection["trafficLight"]["lightphases"][phase_id]["availableRoadLinks"]:
        link = intersection["roadLinks"][link_id]
        if link["type"] != RIGHT_TURN:
            lanes.update(f"{link['startRoad']}_{l['startLaneIndex']}" for l in link["laneLinks"])
    return sorted(lanes)


def straight_phases(intersection: dict, green_phases: list[int]) -> list[int]:
    """Vị trí (trong green_phases) của các pha có ít nhất một hướng đi thẳng."""
    phases = intersection["trafficLight"]["lightphases"]
    return [k for k, pid in enumerate(green_phases)
            if any(intersection["roadLinks"][l]["type"] == "go_straight"
                   for l in phases[pid]["availableRoadLinks"])]


def greedy_action(waiting: dict[str, int], phase_lanes: list[list[str]], current: int) -> int:
    """Pha phục vụ nhiều xe chờ nhất; hoà thì giữ pha hiện tại."""
    scores = [sum(waiting.get(lane, 0) for lane in lanes) for lanes in phase_lanes]
    best = int(np.argmax(scores))
    return best if scores[best] > scores[current] else current


def build_scenario(cfg: SimConfig, out: Path) -> tuple[Path, dict]:
    """Sinh roadnet.json, flow.json, config.json vào thư mục out."""
    generator = next((p for p in GENERATOR_CANDIDATES if p.is_file()), None)
    if generator is None:
        raise FileNotFoundError("Không tìm thấy generate_grid_scenario.py trong cityflow/tools/")
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(generator), str(cfg.rows), str(cfg.cols), "--dir", str(out),
           "--roadnetFile", "roadnet.json", "--flowFile", "flow.json", "--tlPlan"]
    cmd += ["--rowDistance", str(cfg.road_length), "--columnDistance", str(cfg.road_length)]
    if cfg.turn:
        cmd.append("--turn")
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Sinh lưới {cfg.rows}x{cfg.cols} lỗi:\n{exc.stderr}") from exc

    roadnet = json.loads((out / "roadnet.json").read_text(encoding="utf-8"))
    road_ids = {r["id"] for r in roadnet["roads"]}
    unknown = set(cfg.route_interval) - road_ids
    if unknown:
        raise ValueError(f"--route-interval có road không tồn tại: {sorted(unknown)}")
    flows = json.loads((out / "flow.json").read_text(encoding="utf-8"))
    for flow in flows:
        flow["interval"] = cfg.route_interval.get(flow["route"][0], cfg.interval)
    (out / "flow.json").write_text(json.dumps(flows, indent=2), encoding="utf-8")

    (out / "render").mkdir(exist_ok=True)
    config = {
        "interval": 1.0, "seed": cfg.seed, "dir": f"{out}/",
        "roadnetFile": "roadnet.json", "flowFile": "flow.json",
        "rlTrafficLight": True, "laneChange": True, "saveReplay": cfg.replay,
        "roadnetLogFile": "render/replay_roadnet.json", "replayLogFile": "render/replay.txt",
    }
    config_path = out / "config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return config_path, roadnet


def run(cfg: SimConfig) -> dict[str, Any]:
    """Sinh kịch bản, chạy một episode và ghi kết quả. Trả về dict các chỉ số."""
    if cfg.method not in METHODS:
        raise ValueError(f"Phương pháp không hợp lệ: {cfg.method}")
    out = Path(cfg.out) if cfg.out else DEFAULT_OUT / cfg.name
    config_path, roadnet = build_scenario(cfg, out)
    roads = {r["id"]: r for r in roadnet["roads"]}
    inters = [i for i in roadnet["intersections"] if not i["virtual"]]
    n_flows = len(json.loads((out / "flow.json").read_text(encoding="utf-8")))

    try:
        engine = cityflow.Engine(str(config_path), thread_num=1)
    except Exception as exc:  # lỗi phía C++ (config, roadnet)
        raise RuntimeError(f"Không khởi tạo được CityFlow từ {config_path}") from exc
    queue_rows: list[dict] = []
    trace_rows: list[dict] = []
    try:
        ctrls = {i["id"]: SignalController(engine, i, roads, cfg.min_green, cfg.yellow_time)
                 for i in inters}
        lanes = {i["id"]: [served_lanes(i, p) for p in ctrls[i["id"]].green_phases] for i in inters}
        straight = {i["id"]: straight_phases(i, ctrls[i["id"]].green_phases) for i in inters}
        seen: set[str] = set()
        backlog: list[int] = []
        decision = 0
        t0 = time.perf_counter()
        for step in range(cfg.steps):
            if step % cfg.decision_interval == 0:
                waiting = engine.get_lane_waiting_vehicle_count()
                for iid, c in ctrls.items():
                    if cfg.method == "fixed_time":
                        c.apply_action((decision // FIXED_GREEN_DECISIONS) % c.num_phases)
                    elif cfg.method == "fixed_2phase":
                        k = (decision // FIXED_GREEN_DECISIONS) % len(straight[iid])
                        c.apply_action(straight[iid][k])
                    else:
                        c.apply_action(greedy_action(waiting, lanes[iid], c.current_green))
                decision += 1
                running = engine.get_vehicles(include_waiting=False)
                seen.update(running)
                backlog.append(len(engine.get_vehicles(include_waiting=True)) - len(running))
                queue_rows.append({"t": step, "waiting": sum(
                    waiting.get(l, 0) for c in ctrls.values() for l in c.incoming_lanes)})
            engine.next_step()
            for c in ctrls.values():
                c.tick()
            if cfg.trace:
                trace_rows += [{"step": step + 1, "intersection": iid, "green": c.current_green,
                                "yellow": int(c.in_yellow), "green_elapsed": c._green_elapsed}
                               for iid, c in ctrls.items()]
        wall = time.perf_counter() - t0
        proposals = sum(c.proposals for c in ctrls.values())
        blocked_mg = sum(c.blocked_counts["min_green"] for c in ctrls.values())
        blocked_tr = sum(c.blocked_counts["in_transition"] for c in ctrls.values())
        summary = {
            "network": cfg.name, "method": cfg.method, "seed": cfg.seed,
            "intersections": len(inters), "roads": len(roads), "flows": n_flows,
            "green_phases": next(iter(ctrls.values())).num_phases,
            "avg_travel_time": round(float(engine.get_average_travel_time()), 3),
            "mean_waiting": round(float(np.mean([r["waiting"] for r in queue_rows])), 3),
            "finished": len(seen - set(engine.get_vehicles(include_waiting=False))),
            "backlog": round(float(np.mean(backlog)), 3),
            "switches": sum(c.switch_count for c in ctrls.values()),
            "proposals": proposals,
            "blocked_min_green": blocked_mg,
            "blocked_in_transition": blocked_tr,
            "violation_rate": round((blocked_mg + blocked_tr) / max(proposals, 1), 4),
            "wall_s": round(wall, 2),
            "steps_per_s": round(cfg.steps / wall, 1),
        }
    finally:
        del engine   # CityFlow ghi nốt replay khi engine được giải phóng

    (out / "summary.json").write_text(
        json.dumps({"config": {k: str(v) if isinstance(v, Path) else v
                               for k, v in asdict(cfg).items()}, "kpi": summary}, indent=2),
        encoding="utf-8")
    _write_csv(out / "queue.csv", queue_rows)
    if cfg.trace:
        _write_csv(out / "phase_trace.csv", trace_rows)
    return summary


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _parse_route_interval(items: list[str]) -> dict[str, float]:
    result: dict[str, float] = {}
    for item in items:
        road, sep, value = item.partition("=")
        if not sep:
            raise argparse.ArgumentTypeError(f"Cần dạng ROAD=GIÂY, nhận được {item!r}")
        result[road] = float(value)
    return result


def main() -> None:
    """Đọc tham số dòng lệnh, chạy mô phỏng và in các chỉ số."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", type=int, default=1, help="số hàng nút giao")
    p.add_argument("--cols", type=int, default=2, help="số cột nút giao")
    p.add_argument("--turn", action="store_true", help="sinh thêm luồng rẽ trái, rẽ phải")
    p.add_argument("--road-length", type=int, default=300, help="chiều dài road giữa hai nút (m)")
    p.add_argument("--interval", type=float, default=5.0,
                   help="khoảng cách sinh xe (giây) của mọi luồng")
    p.add_argument("--route-interval", nargs="*", default=[], metavar="ROAD=GIÂY",
                   help="khoảng cách riêng cho luồng bắt đầu từ ROAD")
    p.add_argument("--method", choices=METHODS, default="greedy_queue")
    p.add_argument("--steps", type=int, default=1800, help="số bước (giây) mô phỏng")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--decision-interval", type=int, default=10)
    p.add_argument("--min-green", type=int, default=10)
    p.add_argument("--yellow", type=int, default=3)
    p.add_argument("--replay", action="store_true", help="ghi replay cho cityflow/frontend")
    p.add_argument("--trace", action="store_true", help="ghi pha đèn từng giây")
    p.add_argument("--out", type=Path, help="thư mục kết quả")
    a = p.parse_args()
    cfg = SimConfig(rows=a.rows, cols=a.cols, turn=a.turn, road_length=a.road_length, interval=a.interval,
                    route_interval=_parse_route_interval(a.route_interval), method=a.method,
                    steps=a.steps, seed=a.seed, decision_interval=a.decision_interval,
                    min_green=a.min_green, yellow_time=a.yellow, replay=a.replay,
                    trace=a.trace, out=a.out)
    summary = run(cfg)
    for key, value in summary.items():
        logger.info("%-22s %s", key, value)
    logger.info("Kết quả: %s", cfg.out or DEFAULT_OUT / cfg.name)


if __name__ == "__main__":
    main()
