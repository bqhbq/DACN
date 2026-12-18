"""Kiểm thử harness thí nghiệm (train_fedmarl.py): baseline Centralized, --algo, tái lập."""
from __future__ import annotations

import pytest

from scripts import train_fedmarl as tf

# Cấu hình rất ngắn nhưng vẫn có cập nhật gradient (batch_size nhỏ), nếu không
# bài kiểm tra tái lập sẽ rỗng nghĩa: không có gì được học để so sánh.
TINY = dict(
    episodes=4, episode_s=200, eval_episodes=2, num_intersections=3,
    batch_size=8, decision_s=10, fl_every=2,
)
VOLATILE = {"wall_s"}


def _cfg(**over) -> tf.TrainConfig:
    return tf.TrainConfig(**{**TINY, **over})


def _strip(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if k not in VOLATILE} for r in rows]


def test_centralized_uses_one_shared_agent() -> None:
    cfg = _cfg()
    env = tf.make_env(cfg)
    agents = tf.build_learners(env, cfg, shared=True)
    assert set(agents) == set(env.ids)
    assert len({id(a) for a in agents.values()}) == 1          # cùng một đối tượng
    assert len({id(a.net) for a in agents.values()}) == 1      # cùng một mạng


def test_independent_agents_are_distinct() -> None:
    cfg = _cfg()
    env = tf.make_env(cfg)
    agents = tf.build_learners(env, cfg)
    assert len({id(a) for a in agents.values()}) == len(env.ids)


def test_shared_agent_epsilon_decays_slower_per_call() -> None:
    cfg = _cfg()
    env = tf.make_env(cfg)
    solo = tf.build_learners(env, cfg)[env.ids[0]]
    shared = tf.build_learners(env, cfg, shared=True)[env.ids[0]]
    assert shared.eps_decay_steps == solo.eps_decay_steps * len(env.ids)


def test_centralized_mode_collects_samples_from_every_intersection() -> None:
    cfg = _cfg(episodes=1)
    env = tf.make_env(cfg)
    agents = tf.build_learners(env, cfg, shared=True)
    tf.run_episode(env, lambda i, o: agents[i].select_action(o), seed=0, agents=agents, cfg=cfg)
    steps = cfg.episode_s // cfg.decision_s
    agent = agents[env.ids[0]]
    assert agent.num_local_samples == steps * len(env.ids)
    assert len(agent.buffer) == steps * len(env.ids)


@pytest.mark.parametrize("algo,cls", [("dqn", "DQNAgent"), ("qlearning", "QLearningAgent")])
def test_algo_option_builds_requested_agent(algo: str, cls: str) -> None:
    cfg = _cfg(algo=algo)
    agents = tf.build_learners(tf.make_env(cfg), cfg)
    assert {type(a).__name__ for a in agents.values()} == {cls}


def test_unknown_algo_is_rejected() -> None:
    cfg = _cfg(algo="ppo")
    with pytest.raises(ValueError):
        tf.build_learners(tf.make_env(cfg), cfg)


@pytest.mark.parametrize("mode", ["independent", "fedavg", "fedprox", "centralized"])
def test_every_learned_mode_runs_with_qlearning_too(mode: str) -> None:
    train, ev = tf.run_mode(mode, _cfg(algo="qlearning", episodes=2))
    assert len(train) == 2 and len(ev) == 2


@pytest.mark.parametrize("mode", ["independent", "fedavg", "fedprox", "centralized"])
def test_training_is_reproducible_for_same_seed(mode: str) -> None:
    a_train, a_eval = tf.run_mode(mode, _cfg(seed=3))
    b_train, b_eval = tf.run_mode(mode, _cfg(seed=3))
    assert _strip(a_train) == _strip(b_train)
    assert _strip(a_eval) == _strip(b_eval)


def test_different_seed_changes_the_result() -> None:
    """Chặn kiểm tra tái lập 'rỗng': seed khác phải cho kết quả khác."""
    a_train, _ = tf.run_mode("independent", _cfg(seed=0))
    b_train, _ = tf.run_mode("independent", _cfg(seed=1))
    assert _strip(a_train) != _strip(b_train)


def test_training_actually_updates_weights() -> None:
    """Đảm bảo cấu hình TINY thực sự huấn luyện (nếu không các test tái lập vô nghĩa)."""
    cfg = _cfg()
    env = tf.make_env(cfg)
    agents = tf.build_learners(env, cfg)
    before = {k: v.clone() for k, v in agents[env.ids[0]].extract_weights().items()}
    for ep in range(cfg.episodes):
        tf.run_episode(env, lambda i, o: agents[i].select_action(o), seed=ep, agents=agents, cfg=cfg)
    after = agents[env.ids[0]].extract_weights()
    assert any((before[k] != after[k]).any() for k in before)
