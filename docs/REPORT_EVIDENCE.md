# Bằng chứng cho các số liệu và khẳng định trong báo cáo

Mỗi dòng: nội dung trong báo cáo → file trong repo → lệnh tạo lại. Chạy các lệnh CityFlow trong container.

## Bảng và hình
| Trong báo cáo | Dữ liệu | Tạo lại |
|---|---|---|
| Mock: hàng đợi 10 seed, so sánh cặp (Ch. 5, 7) | `results/{a,s1..s9}_{het,hom}_{base,fl,cen}_summary.csv`, `results/multiseed_summary.csv` | `python -m scripts.train_fedmarl ...`, `python -m scripts.aggregate_results` |
| CityFlow: thời gian di chuyển, so sánh cặp, số chuyến hoàn tất, tỉ lệ bị từ chối (Ch. 5, 6, 7, 8) | `results/cityflow/{raw,summary}.csv` | `python -m scripts.experiments_cityflow` |
| Đường cong học, số xe chờ episode 11–20 (Ch. 5) | `results/cityflow/{train,learning}.csv` | như trên |
| Q-learning, bỏ phạt đổi pha (Ch. 6) | `results/cityflow/{qlearning,no_switch_penalty}/` | `python -m scripts.experiments_cityflow --variant <tên> --modes independent` |
| Q-learning, bỏ thông tin pha, bước 5 s (Ch. 6, mock) | `results/ablation/` (`summary.csv`) | `python -m scripts.run_ablations` |
| Hành vi agent, bị từ chối, độ lặp lại, hình timeline (Ch. 6) | `results/behaviour/` | `python -m scripts.behaviour_analysis`, `python -m scripts.summarise_behaviour` |
| Ảnh replay (Ch. 6) | `results/behaviour/replay_uneven.png` | nạp `cityflow/sample/behaviour_replay/` vào `cityflow/frontend/` |
| 18 vòng FL, head không đổi, độ lệch về 0, 30.656 tham số (Ch. 5) | `results/cityflow_demo/fl_log.json` | `python -m scripts.main_fedmarl --trainer dqn --steps 1800 --fl-interval 100` |

## Mô tả hệ thống
| Trong báo cáo | Mã nguồn |
|---|---|
| State, chuẩn hoá | `env/obs_layout.py`; `SignalController.get_state` trong `main_fedmarl.py`; `env/mock_env.py` |
| Reward (CityFlow / mock) | hằng số `REWARD_*` và `get_reward` trong `main_fedmarl.py`; `env/mock_env.py` |
| Mạng, số tham số | `agents/networks.py`; `results/cityflow_demo/fl_log.json` |
| DQN, Q-learning, tham số | `agents/dqn.py`, `agents/q_learning.py`, `TrainConfig` trong `train_fedmarl.py`, đầu `experiments_cityflow.py` |
| n_k, target resync, FedProx, Adam | `agents/node_agent.py`, `agents/dqn.py` |
| Luật an toàn C-01…C-05 | `env/safety.py`; `SignalController` trong `main_fedmarl.py` |
| Server, clustering chỉ tổng hợp cụm đông nhất | `federated/server.py` |
| Lý do dùng LayerNorm | `docs/RL_INTEGRATION_GUIDE.md` |
| 49 test | `python -m pytest tests -q` |

## Tài liệu ngoài
Đã đối chiếu với toàn văn hoặc tóm tắt công khai: McMahan 2017, Li 2020 (FedProx), Arivazhagan 2019, Wang 2019, Tan 1993,
Lowe 2017, Wei survey 2019, PressLight, CoLight, CityFlow. Đã xác nhận thông tin thư mục (không đọc toàn văn): Mnih 2015,
Watkins & Dayan 1992, Littman 1994, Varaiya 2013 (mô tả max-pressure trong báo cáo dựa trên bài survey).

## Điều dữ liệu KHÔNG cho phép kết luận
- Vì sao DQN cho hướng bắc–nam nhiều xanh hơn ở mức nặng; vì sao Q-learning kém DQN; vì sao huấn luyện CityFlow không lặp lại chính xác.
- Negative transfer giữa các giao lộ khác cấu trúc: chưa thử.
