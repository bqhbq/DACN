"""
experiments_cityflow.py
-----------------------
Thí nghiệm nhiều seed trên CityFlow THẬT (chạy trong Docker), dùng lại
SignalController và decision_point của demo ``main_fedmarl.py``.

Phương pháp: fixed_time, fixed_2phase, greedy_queue, independent, fedavg, fedprox,
centralized. ``fixed_2phase`` chỉ luân phiên các pha đi thẳng (luồng xe của kịch bản
không có rẽ, nên pha rẽ trái của ``fixed_time`` là thời gian xanh bỏ phí).
Kịch bản lưu lượng (khoảng cách sinh xe, giây/xe cho mỗi luồng vào):
    light  : 10 ở mọi luồng
    medium : 5 ở mọi luồng
    heavy  : 2 ở mọi luồng (kịch bản gốc của demo, gần bão hòa)
    hetero : hướng ngang 10; dọc 3 ở intersection_1_1, dọc 15 ở intersection_2_1

Mỗi lần chạy: huấn luyện ``--episodes`` episode, rồi đánh giá MỘT episode greedy
(không học) với seed engine cố định. KPI chỉ lấy từ episode đánh giá.

    python -m scripts.experiments_cityflow --workers 6          # chạy (bỏ qua lần đã có)
    python -m scripts.experiments_cityflow --aggregate-only     # chỉ in bảng

Ghi ``results/cityflow/{raw,train,summary,learning}.csv``.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # main_fedmarl.py and src/ live at the repo root
    sys.path.insert(0, str(ROOT))
OUT_DIR = ROOT / "results" / "cityflow"
WORK_DIR = ROOT / "cityflow" / "sample" / "exp"

BASELINES = ("fixed_time", "fixed_2phase", "greedy_queue")
LEARNED = ("independent", "fedavg", "fedprox", "centralized")
MODES = BASELINES + LEARNED
SCENARIOS = ("light", "medium", "heavy", "hetero")
# Biến thể ablation (chỉ cho phương pháp học): "base" là thiết lập chính.
VARIANTS = ("base", "qlearning", "no_switch_penalty")
Q_EPSILON = 0.1                  # ε hằng số của Q-learning (như TrainConfig.q_epsilon)

EPISODE_STEPS = 1800
FL_INTERVAL = 100
FEDPROX_MU = 0.001
FIXED_GREEN_DECISIONS = 2       # xanh 20 s mỗi pha (Δt = 10 s), như baseline mock
EVAL_SEED = 999_983             # mọi phương pháp đánh giá trên cùng seed engine
# Hyperparameter DQN đã tinh chỉnh trên mock env (TrainConfig của train_fedmarl.py)
BATCH_SIZE = 64
GAMMA = 0.95
REWARD_SCALE = 0.1
TARGET_SYNC = 50
EPS_DECAY_FRAC = 0.4

KPIS = ("avg_travel_time", "mean_waiting", "finished", "backlog", "violation_rate")


def flow_interval(route: list[str], scenario: str) -> float:
    """Khoảng cách sinh xe (giây) của một luồng trong một kịch bản.

    Args:
        route: Danh sách road id của luồng (lưới 1×2).
        scenario: Một trong ``SCENARIOS``.

    Returns:
        Số giây giữa hai xe liên tiếp.

    Raises:
        ValueError: Nếu kịch bản không tồn tại.
    """
    uniform = {"light": 10.0, "medium": 5.0, "heavy": 2.0}
    if scenario in uniform:
        return uniform[scenario]
    if scenario != "hetero":
        raise ValueError(f"Kịch bản không hợp lệ: {scenario!r}")
    start = route[0]
    if start in ("road_1_0_1", "road_1_2_3"):      # dọc vào intersection_1_1
        return 3.0
    if start in ("road_2_0_1", "road_2_2_3"):      # dọc vào intersection_2_1
        return 15.0
    return 10.0                                    # trục ngang


def served_lanes(intersection: dict[str, Any], phase_id: int) -> list[str]:
    """Làn đi vào được một pha cho đi (bỏ luồng rẽ phải vì luôn được đi)."""
    lanes: set[str] = set()
    for link_id in intersection["trafficLight"]["lightphases"][phase_id]["availableRoadLinks"]:
        link = intersection["roadLinks"][link_id]
        if link["type"] == "turn_right":
            continue
        lanes.update(f"{link['startRoad']}_{l['startLaneIndex']}" for l in link["laneLinks"])
    return sorted(lanes)


def straight_phases(intersection: dict[str, Any], green_phases: list[int]) -> list[int]:
    """Index (trong ``green_phases``) của các pha cho ít nhất một luồng đi thẳng."""
    phases = intersection["trafficLight"]["lightphases"]
    return [
        k for k, phase_id in enumerate(green_phases)
        if any(intersection["roadLinks"][l]["type"] == "go_straight"
               for l in phases[phase_id]["availableRoadLinks"])
    ]


def greedy_action(waiting: dict[str, int], phase_lanes: list[list[str]], current: int) -> int:
    """Pha phục vụ nhiều xe đang chờ nhất; hòa thì giữ pha hiện tại."""
    scores = [sum(waiting.get(lane, 0) for lane in lanes) for lanes in phase_lanes]
    best = int(np.argmax(scores))
    return best if scores[best] > scores[current] else current


def run_one(
    scenario: str, mode: str, seed: int, episodes: int, variant: str = "base",
    trace: list[dict] | None = None, replay_dir: Path | None = None,
) -> tuple[dict, list[dict]]:
    """Huấn luyện (nếu cần) rồi đánh giá một tổ hợp (kịch bản, phương pháp, seed).

    Args:
        trace: Nếu có, được thêm một dòng cho mỗi quyết định của episode ĐÁNH GIÁ
            (xe chờ theo pha, pha đang xanh, pha được chọn, kết quả).
        replay_dir: Nếu có, lưu file replay của episode đánh giá vào thư mục này.

    Returns:
        (một dòng KPI đánh giá, log KPI từng episode huấn luyện).
    """
    # Import trong worker: chỉ tiến trình chạy mô phỏng mới cần cityflow / torch.
    import torch

    from scripts import main_fedmarl as demo
    from src.agents.dqn import DQNAgent
    from src.agents.q_learning import QLearningAgent
    from src.federated.server import FederatedServer

    torch.set_num_threads(1)
    if variant == "no_switch_penalty":
        demo.REWARD_PHASE_PENALTY = 0.0    # get_reward() đọc hằng số này mỗi lần gọi
    workdir = WORK_DIR / f"{variant}_{scenario}_{mode}_{seed}"
    demo.SCENARIO_DIR = workdir          # mỗi lần chạy một thư mục riêng → chạy song song được
    base = demo.DemoConfig(total_steps=EPISODE_STEPS, seed=1000 * seed, trainer="dqn")
    torch.manual_seed(base.seed)
    np.random.seed(base.seed)

    workdir.mkdir(parents=True, exist_ok=True)
    config_path, config, roadnet = demo.prepare_scenario(base)
    flow_path = workdir / config["flowFile"]
    flows = json.loads(flow_path.read_text(encoding="utf-8"))
    for flow in flows:
        flow["interval"] = flow_interval(flow["route"], scenario)
    flow_path.write_text(json.dumps(flows), encoding="utf-8")

    roads = {r["id"]: r for r in roadnet["roads"]}
    inters = [i for i in roadnet["intersections"] if not i["virtual"]]
    agents: dict[str, Any] = {}
    server = None

    recording = [False]         # bật replay chỉ cho episode đánh giá khi được yêu cầu

    def open_episode(engine_seed: int) -> tuple[Any, dict[str, Any]]:
        config.update(seed=engine_seed, saveReplay=recording[0])
        config_path.write_text(json.dumps(config), encoding="utf-8")
        engine = demo.cityflow.Engine(str(config_path), thread_num=1)
        controllers = {
            i["id"]: demo.SignalController(engine, i, roads, base.min_green, base.yellow_time)
            for i in inters
        }
        return engine, controllers

    def build(controllers: dict[str, Any]) -> None:
        nonlocal server
        total_decisions = episodes * (EPISODE_STEPS // base.decision_interval)
        shared = mode == "centralized"
        if shared:
            total_decisions *= len(controllers)
        for index, (iid, c) in enumerate(controllers.items()):
            if shared and agents:
                agents[iid] = next(iter(agents.values()))
                continue
            torch.manual_seed(base.seed + index)
            if variant == "qlearning":
                agents[iid] = QLearningAgent(
                    iid, c.obs_dim, c.num_phases, epsilon=Q_EPSILON, gamma=GAMMA,
                    reward_scale=REWARD_SCALE, lr=base.lr, seed=base.seed + index,
                )
                continue
            agents[iid] = DQNAgent(
                iid, c.obs_dim, c.num_phases, lr=base.lr, seed=base.seed + index,
                batch_size=BATCH_SIZE, gamma=GAMMA, reward_scale=REWARD_SCALE,
                target_sync_steps=TARGET_SYNC,
                eps_decay_steps=int(total_decisions * EPS_DECAY_FRAC),
            )
        if mode in ("fedavg", "fedprox"):
            if mode == "fedprox":
                for agent in agents.values():
                    agent.set_fedprox_mu(FEDPROX_MU)
            server = FederatedServer(list(agents.values()))
            server.aggregate([next(iter(agents.values())).extract_weights()])
            server.broadcast()

    def episode(engine_seed: int, learn: bool) -> dict[str, float]:
        engine, controllers = open_episode(engine_seed)
        try:
            if mode in LEARNED and not agents:
                build(controllers)
            phase_lanes = {
                i["id"]: [served_lanes(i, p) for p in controllers[i["id"]].green_phases]
                for i in inters
            }
            memories: dict[str, dict] = {iid: {} for iid in controllers}
            seen: set[str] = set()
            waiting_log: list[int] = []
            backlog_log: list[int] = []
            straight = {
                i["id"]: straight_phases(i, controllers[i["id"]].green_phases) for i in inters
            }
            decision = 0
            for step in range(EPISODE_STEPS):
                if step % base.decision_interval == 0:
                    waiting = engine.get_lane_waiting_vehicle_count()
                    for iid, c in controllers.items():
                        before = c.current_green
                        refused_before = sum(c.blocked_counts.values())
                        if mode == "fixed_time":
                            c.apply_action((decision // FIXED_GREEN_DECISIONS) % c.num_phases)
                        elif mode == "fixed_2phase":
                            turn = (decision // FIXED_GREEN_DECISIONS) % len(straight[iid])
                            c.apply_action(straight[iid][turn])
                        elif mode == "greedy_queue":
                            c.apply_action(greedy_action(waiting, phase_lanes[iid], c.current_green))
                        elif learn:
                            demo.decision_point(agents[iid], c, memories[iid])
                        else:
                            c.apply_action(agents[iid].select_action(c.get_state(), greedy=True))
                        if trace is not None and not learn:
                            chosen = c._pending_green if c._pending_green is not None else c.current_green
                            refused = sum(c.blocked_counts.values()) > refused_before
                            trace.append({
                                "scenario": scenario, "mode": mode, "seed": seed,
                                "decision": decision, "intersection": iid,
                                **{f"queue_p{k}": sum(waiting.get(l, 0) for l in lanes)
                                   for k, lanes in enumerate(phase_lanes[iid])},
                                "phase_before": before, "phase_after": chosen,
                                "refused": int(refused),
                                "descriptions": " | ".join(c.phase_descriptions),
                            })
                    decision += 1
                    waiting_log.append(sum(
                        waiting.get(l, 0) for c in controllers.values() for l in c.incoming_lanes
                    ))
                    running = engine.get_vehicles(include_waiting=False)
                    seen.update(running)
                    backlog_log.append(len(engine.get_vehicles(include_waiting=True)) - len(running))
                engine.next_step()
                for c in controllers.values():
                    c.tick()
                if learn and server is not None and (step + 1) % FL_INTERVAL == 0:
                    server.run_round(
                        algorithm=mode,
                        sample_counts=[a.num_local_samples for a in agents.values()],
                    )
            proposals = sum(c.proposals for c in controllers.values())
            blocked = sum(sum(c.blocked_counts.values()) for c in controllers.values())
            return {
                "avg_travel_time": float(engine.get_average_travel_time()),
                "mean_waiting": float(np.mean(waiting_log)),
                "finished": float(len(seen - set(engine.get_vehicles(include_waiting=False)))),
                "backlog": float(np.mean(backlog_log)),
                "violation_rate": blocked / max(proposals, 1),
            }
        finally:
            del engine

    keys = {"scenario": scenario, "mode": mode, "seed": seed}
    train_rows: list[dict] = []
    if mode in LEARNED:
        for ep in range(episodes):
            train_rows.append({**keys, "episode": ep, **episode(base.seed + ep, learn=True)})
    recording[0] = replay_dir is not None
    row = {**keys, "episodes": episodes if mode in LEARNED else 0,
           **episode(EVAL_SEED + seed, learn=False)}
    if replay_dir is not None:
        shutil.copytree(workdir / "render", replay_dir, dirs_exist_ok=True)
    shutil.rmtree(workdir, ignore_errors=True)
    return row, train_rows


def read_rows(path: Path) -> list[dict]:
    """Đọc CSV (rỗng nếu chưa có file)."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_rows(path: Path, rows: list[dict]) -> None:
    """Ghi nối vào CSV, tạo header nếu file mới."""
    if not rows:
        return
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            writer.writeheader()
        writer.writerows(rows)


def aggregate(raw: list[dict]) -> list[dict]:
    """Mean ± std theo (kịch bản, phương pháp) và so sánh cặp với independent theo seed."""
    table: dict[tuple[str, str], dict[int, dict]] = {}
    for r in raw:
        table.setdefault((r["scenario"], r["mode"]), {})[int(r["seed"])] = r
    out: list[dict] = []
    for scenario in SCENARIOS:
        for mode in MODES:
            runs = table.get((scenario, mode))
            if not runs:
                continue
            row: dict[str, Any] = {"scenario": scenario, "mode": mode, "n": len(runs)}
            for kpi in KPIS:
                v = np.array([float(r[kpi]) for r in runs.values()])
                row[f"{kpi}_mean"] = round(float(v.mean()), 3)
                row[f"{kpi}_std"] = round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 3)
            ref = table.get((scenario, "independent"), {})
            common = sorted(set(runs) & set(ref))
            diff = np.array([
                float(runs[s]["avg_travel_time"]) - float(ref[s]["avg_travel_time"]) for s in common
            ])
            compare = mode in LEARNED and mode != "independent" and len(diff) > 0
            row["diff_tt_mean"] = round(float(diff.mean()), 2) if compare else ""
            row["diff_tt_std"] = round(float(diff.std(ddof=1)), 2) if compare and len(diff) > 1 else ""
            row["better_in"] = f"{int((diff < 0).sum())}/{len(diff)}" if compare else ""
            out.append(row)
    return out


def learning_table(train: list[dict], first_episode: int = 10) -> list[dict]:
    """Số xe chờ trung bình TRONG LÚC HỌC (từ ``first_episode`` trở đi), so cặp theo seed.

    Args:
        train: Dòng của ``train.csv``.
        first_episode: Bỏ các episode trước đó (giai đoạn ε còn lớn).

    Returns:
        Mỗi dòng một (kịch bản, phương pháp học): mean và hiệu với ``independent``.
    """
    runs: dict[tuple[str, str], dict[int, list[float]]] = {}
    for r in train:
        if int(r["episode"]) >= first_episode:
            seeds = runs.setdefault((r["scenario"], r["mode"]), {})
            seeds.setdefault(int(r["seed"]), []).append(float(r["mean_waiting"]))
    out: list[dict] = []
    for scenario in SCENARIOS:
        ref = runs.get((scenario, "independent"), {})
        for mode in LEARNED:
            mine = runs.get((scenario, mode))
            if not mine:
                continue
            diff = np.array([
                np.mean(mine[s]) - np.mean(ref[s]) for s in sorted(set(mine) & set(ref))
            ])
            compare = mode != "independent" and len(diff) > 0
            out.append({
                "scenario": scenario, "mode": mode, "n": len(mine),
                "mean_waiting": round(float(np.mean([np.mean(v) for v in mine.values()])), 2),
                "diff_vs_independent": round(float(diff.mean()), 2) if compare else "",
                "better_in": f"{int((diff < 0).sum())}/{len(diff)}" if compare else "",
            })
    return out


def main() -> None:
    """Chạy các tổ hợp còn thiếu rồi ghi và in bảng tổng hợp."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=SCENARIOS)
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--variant", default="base", choices=VARIANTS,
                   help="ablation: kết quả ghi vào results/cityflow/<variant>/")
    p.add_argument("--aggregate-only", action="store_true")
    args = p.parse_args()

    out_dir = OUT_DIR if args.variant == "base" else OUT_DIR / args.variant
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path, train_path = out_dir / "raw.csv", out_dir / "train.csv"
    if not args.aggregate_only:
        done = {(r["scenario"], r["mode"], int(r["seed"])) for r in read_rows(raw_path)}
        jobs = [
            (sc, m, s)
            for s in range(args.seeds) for sc in args.scenarios for m in args.modes
            if (sc, m, s) not in done
        ]
        print(f"{len(jobs)} runs to do ({len(done)} already in raw.csv)", flush=True)
        failed = 0
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_one, *job, args.episodes, args.variant): job for job in jobs}
            for i, future in enumerate(as_completed(futures), 1):
                job = futures[future]
                try:
                    row, train_rows = future.result()
                except Exception as exc:  # một lần chạy lỗi không được làm hỏng cả đợt
                    failed += 1
                    print(f"[{i}/{len(jobs)}] FAILED {job}: {exc!r}", flush=True)
                    continue
                append_rows(train_path, train_rows)
                append_rows(raw_path, [row])
                print(f"[{i}/{len(jobs)}] {job} travel={row['avg_travel_time']:.1f} "
                      f"waiting={row['mean_waiting']:.1f}", flush=True)
        print(f"failed runs: {failed}")

    summary = aggregate(read_rows(raw_path))
    if not summary:
        print("No results yet.")
        return
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    learning = learning_table(read_rows(train_path))
    if learning:
        with (out_dir / "learning.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(learning[0].keys()))
            writer.writeheader()
            writer.writerows(learning)
    print(f"\n{'scenario':8s}{'mode':14s}{'n':>3s}{'travel_time':>17s}{'waiting':>15s}"
          f"{'finished':>10s}{'viol':>7s}   vs independent (travel)")
    for r in summary:
        cmp_text = (f"{r['diff_tt_mean']:+} +/- {r['diff_tt_std']} ({r['better_in']})"
                    if r["better_in"] else "")
        print(f"{r['scenario']:8s}{r['mode']:14s}{r['n']:3d}"
              f"{r['avg_travel_time_mean']:10.1f} +/-{r['avg_travel_time_std']:5.1f}"
              f"{r['mean_waiting_mean']:8.1f} +/-{r['mean_waiting_std']:5.1f}"
              f"{r['finished_mean']:10.0f}{r['violation_rate_mean']:7.3f}   {cmp_text}")


if __name__ == "__main__":
    main()
