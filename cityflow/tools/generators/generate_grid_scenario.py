"""Grid scenario generator: a rows x cols grid road network and its traffic flows.

Two ways to use it:
- command line, from this folder: python generate_grid_scenario.py 3 4 --tlPlan
- Python: generate_grid_scenario(...) writes roadnet + flow and returns both paths;
  generate_roadnet(...) keeps the older call used by the experiments.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

if __package__:  # imported as part of the package tools.generators
    from .generate_json_from_grid import gridToRoadnet
else:  # run as a script from this folder
    from generate_json_from_grid import gridToRoadnet

# Command-line option name -> generate_grid_scenario() parameter.
OPTION_TO_PARAM = {
    "rowNum": "row_num",
    "colNum": "col_num",
    "dir": "out_dir",
    "roadnetFile": "roadnet_file",
    "flowFile": "flow_file",
    "rowDistance": "row_distance",
    "columnDistance": "column_distance",
    "intersectionWidth": "intersection_width",
    "numLeftLanes": "num_left_lanes",
    "numStraightLanes": "num_straight_lanes",
    "numRightLanes": "num_right_lanes",
    "laneMaxSpeed": "lane_max_speed",
    "turn": "turn",
    "tlPlan": "tl_plan",
    "interval": "interval",
    "vehLen": "veh_len",
    "vehWidth": "veh_width",
    "vehMaxPosAcc": "veh_max_pos_acc",
    "vehMaxNegAcc": "veh_max_neg_acc",
    "vehUsualPosAcc": "veh_usual_pos_acc",
    "vehUsualNegAcc": "veh_usual_neg_acc",
    "vehMinGap": "veh_min_gap",
    "vehMaxSpeed": "veh_max_speed",
    "vehHeadwayTime": "veh_headway_time",
}


def build_parser():
    parser = argparse.ArgumentParser(
        description="Generate a grid road network and its traffic flows. "
                    "Options come from: built-in defaults < --config JSON < command-line flags.")
    # Optional here so they can come from --config; required in the end.
    parser.add_argument("rowNum", type=int, nargs="?")
    parser.add_argument("colNum", type=int, nargs="?")
    parser.add_argument("--config", type=str,
                        help="JSON file whose keys are option names (rowNum, numLeftLanes, tlPlan, ...); "
                             "a flag given on the command line wins over the same key in the file")
    parser.add_argument("--rowDistance", type=int, default=300)
    parser.add_argument("--columnDistance", type=int, default=300)
    parser.add_argument("--intersectionWidth", type=int, default=30)
    parser.add_argument("--numLeftLanes", type=int, default=1)
    parser.add_argument("--numStraightLanes", type=int, default=1)
    parser.add_argument("--numRightLanes", type=int, default=1)
    parser.add_argument("--laneMaxSpeed", type=float, default=16.67)
    parser.add_argument("--vehLen", type=float, default=5.0)
    parser.add_argument("--vehWidth", type=float, default=2.0)
    parser.add_argument("--vehMaxPosAcc", type=float, default=2.0)
    parser.add_argument("--vehMaxNegAcc", type=float, default=4.5)
    parser.add_argument("--vehUsualPosAcc", type=float, default=2.0)
    parser.add_argument("--vehUsualNegAcc", type=float, default=4.5)
    parser.add_argument("--vehMinGap", type=float, default=2.5)
    parser.add_argument("--vehMaxSpeed", type=float, default=16.67)
    parser.add_argument("--vehHeadwayTime", type=float, default=1.5)
    parser.add_argument("--dir", type=str, default="./")
    parser.add_argument("--roadnetFile", type=str)
    # --turn / --no-turn, --tlPlan / --no-tlPlan: the "no" form can switch off a true from the JSON.
    parser.add_argument("--turn", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--tlPlan", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--flowFile", type=str)
    return parser


def load_config(path):
    """Options from a JSON file: an object whose keys are command-line option names."""
    with open(path, encoding="utf-8") as f:
        values = json.load(f)
    if not isinstance(values, dict):
        raise ValueError("%s: expected a JSON object of options" % path)
    unknown = sorted(set(values) - set(OPTION_TO_PARAM))
    if unknown:
        raise ValueError("%s: unknown option(s) %s; valid: %s"
                         % (path, ", ".join(unknown), ", ".join(OPTION_TO_PARAM)))
    return values


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.config:
        # The JSON replaces the built-in defaults; parsing again lets the flags win.
        try:
            parser.set_defaults(**load_config(args.config))
        except (OSError, ValueError) as e:
            parser.error(str(e))
        args = parser.parse_args(argv)
    if args.rowNum is None or args.colNum is None:
        parser.error("rowNum and colNum are required, on the command line or in --config")
    return args


def generate_grid_scenario_from_config(config, **overrides):
    """generate_grid_scenario() with options from a JSON file (path) or a dict whose keys
    are command-line option names; `overrides` (parameter names, e.g. tl_plan=True) win."""
    values = load_config(config) if isinstance(config, (str, os.PathLike)) else dict(config)
    unknown = sorted(set(values) - set(OPTION_TO_PARAM))
    if unknown:
        raise ValueError("unknown option(s) %s" % ", ".join(unknown))
    kwargs = {OPTION_TO_PARAM[key]: value for key, value in values.items()}
    kwargs.update(overrides)
    return generate_grid_scenario(**kwargs)


def generate_route(rowNum, colNum, turn=False):
    routes = []
    move = [(1, 0), (0, 1), (-1, 0), (0, -1)]

    def get_straight_route(start, direction, step):
        x, y = start
        route = []
        for _ in range(step):
            route.append("road_%d_%d_%d" % (x, y, direction))
            x += move[direction][0]
            y += move[direction][1]
        return route

    for i in range(1, rowNum+1):
        routes.append(get_straight_route((0, i), 0, colNum+1))
        routes.append(get_straight_route((colNum+1, i), 2, colNum+1))
    for i in range(1, colNum+1):
        routes.append(get_straight_route((i, 0), 1, rowNum+1))
        routes.append(get_straight_route((i, rowNum+1), 3, rowNum+1))
    
    if turn == "all":
        # Mỗi hướng vào: rẽ trái / rẽ phải tại từng giao lộ trên đường đi, rồi đi thẳng ra biên.
        def inside(x, y):
            return 1 <= x <= colNum and 1 <= y <= rowNum

        entries = [((0, i), 0) for i in range(1, rowNum + 1)]
        entries += [((colNum + 1, i), 2) for i in range(1, rowNum + 1)]
        entries += [((i, 0), 1) for i in range(1, colNum + 1)]
        entries += [((i, rowNum + 1), 3) for i in range(1, colNum + 1)]
        for (x0, y0), d in entries:
            prefix = ["road_%d_%d_%d" % (x0, y0, d)]
            x, y = x0 + move[d][0], y0 + move[d][1]
            while inside(x, y):
                for nd in ((d + 1) % 4, (d + 3) % 4):  # trái, phải
                    route, tx, ty = list(prefix), x, y
                    while inside(tx, ty):
                        route.append("road_%d_%d_%d" % (tx, ty, nd))
                        tx, ty = tx + move[nd][0], ty + move[nd][1]
                    routes.append(route)
                prefix.append("road_%d_%d_%d" % (x, y, d))
                x, y = x + move[d][0], y + move[d][1]
        return routes

    if turn:
        def get_turn_route(start, direction):
            if direction[0] % 2 == 0:
                step = min(rowNum*2, colNum*2+1)
            else:
                step = min(colNum*2, rowNum*2+1)
            x, y = start
            route = []
            cur = 0
            for _ in range(step):
                route.append("road_%d_%d_%d" % (x, y, direction[cur]))
                x += move[direction[cur]][0]
                y += move[direction[cur]][1]
                cur = 1 - cur
            return route

        routes.append(get_turn_route((1, 0), (1, 0)))
        routes.append(get_turn_route((0, 1), (0, 1)))
        routes.append(get_turn_route((colNum+1, rowNum), (2, 3)))
        routes.append(get_turn_route((colNum, rowNum+1), (3, 2)))
        routes.append(get_turn_route((0, rowNum), (0, 3)))
        routes.append(get_turn_route((1, rowNum+1), (3, 0)))
        routes.append(get_turn_route((colNum+1, 1), (2, 1)))
        routes.append(get_turn_route((colNum, 0), (1, 2)))
    
    return routes

def generate_grid_scenario(
    row_num,
    col_num,
    out_dir=".",
    roadnet_file=None,
    flow_file=None,
    row_distance=300,
    column_distance=300,
    intersection_width=30,
    num_left_lanes=1,
    num_straight_lanes=1,
    num_right_lanes=1,
    lane_max_speed=16.67,
    turn=False,
    tl_plan=False,
    interval=2.0,
    veh_len=5.0,
    veh_width=2.0,
    veh_max_pos_acc=2.0,
    veh_max_neg_acc=4.5,
    veh_usual_pos_acc=2.0,
    veh_usual_neg_acc=4.5,
    veh_min_gap=2.5,
    veh_max_speed=16.67,
    veh_headway_time=1.5,
    turn_interval_factor=1.0,
):
    """Write the roadnet and flow files of a row_num x col_num grid into out_dir.

    Defaults are those of the command line. Returns (roadnet_path, flow_path).
    """
    if roadnet_file is None:
        roadnet_file = "roadnet_%d_%d%s.json" % (row_num, col_num, "_turn" if turn else "")
    if flow_file is None:
        flow_file = "flow_%d_%d%s.json" % (row_num, col_num, "_turn" if turn else "")

    grid = {
        "rowNumber": row_num,
        "columnNumber": col_num,
        "rowDistances": [row_distance] * (col_num-1),
        "columnDistances": [column_distance] * (row_num-1),
        "outRowDistance": row_distance,
        "outColumnDistance": column_distance,
        "intersectionWidths": [[intersection_width] * col_num] * row_num,
        "numLeftLanes": num_left_lanes,
        "numStraightLanes": num_straight_lanes,
        "numRightLanes": num_right_lanes,
        "laneMaxSpeed": lane_max_speed,
        "tlPlan": tl_plan
    }
    roadnet_path = os.path.join(out_dir, roadnet_file)
    with open(roadnet_path, "w") as f:
        json.dump(gridToRoadnet(**grid), f, indent=2)

    vehicle_template = {
        "length": veh_len,
        "width": veh_width,
        "maxPosAcc": veh_max_pos_acc,
        "maxNegAcc": veh_max_neg_acc,
        "usualPosAcc": veh_usual_pos_acc,
        "usualNegAcc": veh_usual_neg_acc,
        "minGap": veh_min_gap,
        "maxSpeed": veh_max_speed,
        "headwayTime": veh_headway_time
    }
    straight = {tuple(r) for r in generate_route(row_num, col_num, False)}
    flow = []
    for route in generate_route(row_num, col_num, turn):
        # Luồng rẽ thưa hơn luồng thẳng để tổng lưu lượng không tăng vọt.
        is_turn = tuple(route) not in straight
        flow.append({
            "vehicle": vehicle_template,
            "route": route,
            "interval": interval * turn_interval_factor if is_turn else interval,
            "startTime": 0,
            "endTime": -1
        })
    flow_path = os.path.join(out_dir, flow_file)
    with open(flow_path, "w") as f:
        json.dump(flow, f, indent=2)

    return roadnet_path, flow_path


def generate_roadnet(
    rows: int,
    cols: int,
    output_dir,
    roadnet_name: str = "roadnet.json",
    num_left_lanes: int | None = None,
    num_straight_lanes: int | None = None,
    num_right_lanes: int | None = None,
    row_distance: int | None = None,
    column_distance: int | None = None,
    tl_plan: bool = True,
    turn: bool | str = False,
    flow_name: str = "flow.json",
    turn_interval_factor: float = 1.0,
) -> Path:
    """Sinh roadnet (và flow `flow_name`) cho lưới rows x cols trong output_dir.

    Giữ cách gọi cũ: tạo thư mục nếu chưa có, bật tl_plan mặc định, trả về đường dẫn roadnet.
    Tham số để None thì dùng mặc định của generate_grid_scenario().
    """
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)  # tương đương mkdir -p

    optional = {
        "num_left_lanes": num_left_lanes,
        "num_straight_lanes": num_straight_lanes,
        "num_right_lanes": num_right_lanes,
        "row_distance": row_distance,
        "column_distance": column_distance,
    }
    kwargs = {key: value for key, value in optional.items() if value is not None}
    roadnet_path, _ = generate_grid_scenario(
        rows, cols, str(output_dir), roadnet_file=roadnet_name, flow_file=flow_name,
        tl_plan=tl_plan, turn=turn, turn_interval_factor=turn_interval_factor, **kwargs,
    )
    print(f"Roadnet: {roadnet_path}")
    return Path(roadnet_path)


if __name__ == '__main__':
    args = vars(parse_args())
    generate_grid_scenario(**{param: args[option] for option, param in OPTION_TO_PARAM.items()})
