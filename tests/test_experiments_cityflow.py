"""Test các hàm thuần của experiments_cityflow.py (không cần CityFlow / torch)."""
import pytest

from scripts import experiments_cityflow as exp

INTERSECTION = {
    "roadLinks": [
        {"type": "go_straight", "startRoad": "a", "laneLinks": [{"startLaneIndex": 1}]},
        {"type": "turn_left", "startRoad": "a", "laneLinks": [{"startLaneIndex": 0}]},
        {"type": "turn_right", "startRoad": "a", "laneLinks": [{"startLaneIndex": 2}]},
    ],
    "trafficLight": {"lightphases": [
        {"availableRoadLinks": [0, 2]},
        {"availableRoadLinks": [2]},
        {"availableRoadLinks": [1, 2]},
    ]},
}


def test_served_lanes_ignore_right_turns():
    assert exp.served_lanes(INTERSECTION, 0) == ["a_1"]
    assert exp.served_lanes(INTERSECTION, 2) == ["a_0"]


def test_straight_phases_returns_green_indices():
    assert exp.straight_phases(INTERSECTION, [0, 2]) == [0]


def test_greedy_picks_longest_queue_and_keeps_on_tie():
    lanes = [["a_1"], ["a_0"]]
    assert exp.greedy_action({"a_1": 1, "a_0": 5}, lanes, current=0) == 1
    assert exp.greedy_action({"a_1": 3, "a_0": 3}, lanes, current=1) == 1


def test_flow_intervals():
    assert exp.flow_interval(["road_0_1_0"], "heavy") == 2.0
    assert exp.flow_interval(["road_1_0_1"], "hetero") == 3.0
    assert exp.flow_interval(["road_2_2_3"], "hetero") == 15.0
    with pytest.raises(ValueError):
        exp.flow_interval(["road_0_1_0"], "rush")


def test_aggregate_and_learning_pair_by_seed():
    def raw(mode, seed, tt):
        return {"scenario": "light", "mode": mode, "seed": seed,
                **{k: 0 for k in exp.KPIS}, "avg_travel_time": tt}

    rows = [raw("independent", 0, 60), raw("independent", 1, 62),
            raw("fedavg", 0, 58), raw("fedavg", 1, 63)]
    fed = next(r for r in exp.aggregate(rows) if r["mode"] == "fedavg")
    assert fed["diff_tt_mean"] == -0.5 and fed["better_in"] == "1/2"

    train = [{"scenario": "light", "mode": m, "seed": 0, "episode": e, "mean_waiting": v}
             for m, e, v in (("independent", 0, 99), ("independent", 10, 8),
                             ("fedavg", 0, 99), ("fedavg", 10, 6))]
    fed = next(r for r in exp.learning_table(train) if r["mode"] == "fedavg")
    assert fed["diff_vs_independent"] == -2.0 and fed["better_in"] == "1/1"
