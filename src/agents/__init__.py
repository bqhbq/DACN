# agents/
# Các lớp Agent RL cho dự án FedMARL-ATSC.
#
# Module chính:
#   node_agent.py  — NodeAgent: Agent đơn giao lộ với kiến trúc phân rã
#   networks.py    — TrafficAgentNet: Mạng Nơ-ron PyTorch phân rã
#   dqn.py         — DQNTrainer (sẽ cài đặt)
#   ppo.py         — PPOTrainer (sẽ cài đặt)

<<<<<<< Updated upstream:agents/__init__.py
from agents.node_agent import NodeAgent
from agents.networks   import TrafficAgentNet
=======
Bộ khung (trung lập thuật toán):
    node_agent.py        NodeAgent — giao diện RL + giao diện FL
    networks.py          TrafficAgentNet — mạng phân rã backbone / head
    replay_buffer.py     Transition, TransitionBatch, ReplayBuffer

Thuật toán mẫu (mỗi thuật toán một module, là lớp con của NodeAgent):
    q_learning.py        QLearningAgent — ví dụ tối giản
    dqn.py               DQNAgent — replay buffer + target network
    behavior_cloning.py  BehaviorCloningAgent — học theo LLM (llm_expert.py)

Cách thêm thuật toán mới: docs/RL_INTEGRATION_GUIDE.md.
"""
from src.agents.networks import TrafficAgentNet
from src.agents.node_agent import NodeAgent

__all__ = ["NodeAgent", "TrafficAgentNet"]
>>>>>>> Stashed changes:src/agents/__init__.py
