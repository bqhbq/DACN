# Báo cáo tiến độ phần MARL — khung RL cho FedMARL-ATSC

> **Ngày**: 2026-12-13 (cập nhật 10 seed trên mock và thí nghiệm CityFlow) · **Nhánh**: `marl/rl-frame` · **Phạm vi**: phần MARL (nhóm 3 người: CityFlow / FL / MARL)
> **Trạng thái**: khung RL chạy được và có test; bản port CityFlow **đã chạy trên engine thật** (Docker), có thí nghiệm 10 seed.

---

## 1. Mục tiêu giai đoạn

Dựng một **khung** (không cần hoàn hảo) cho phần RL: các agent DQN huấn luyện được, có đúng các hook ở ranh giới FL,
một bộ thí nghiệm so sánh có thể lặp lại, và demo CityFlow dùng cùng mã agent đó.

## 2. Hiện trạng ban đầu (sau lần pull `5e46d4b`)

- `agents/` đã được tái cấu trúc thành `NodeAgent` trung lập thuật toán, với `QLearningAgent`, `DQNAgent`,
  `BehaviorCloningAgent` là lớp con; giao diện FL là `extract_weights()` / `load_global_weights()`, `n_k = num_local_samples`.
- `main_fedmarl.py` (demo CityFlow) **không chạy được** với API mới: gọi `NodeAgent(epsilon=..., llm_provider=...)`,
  `train_local_step`, `expert_action_to_phase` — các hàm này không còn.
- Phía MARL của ranh giới FL còn thiếu: target network không đồng bộ lại sau FL, FedProx chưa có số hạng proximal ở
  client, seed chưa tái lập, observation thiếu pha hiện tại và thời gian xanh đã trôi (MDP_SPEC §2.1).
- Chưa có `env/`, `tests/`, baseline, `docs/RL_INTEGRATION_GUIDE.md` (code đã tham chiếu tới nó).

## 3. Những gì đã làm

### 3.1 Hook FL trong `NodeAgent` (trung lập thuật toán)
| Thay đổi | File |
|---|---|
| FedProx phía client: `set_fedprox_mu(mu)`; `train_local_model` cộng `μ/2·‖w_backbone − w_global‖²` cho mọi thuật toán | `agents/node_agent.py` |
| `load_global_weights` lưu neo `w_global` và gọi hook `on_global_weights_loaded()` (không ghi đè hàm FL) | `agents/node_agent.py` |
| `DQNAgent` ghi đè hook để chép backbone mới sang target net | `agents/dqn.py` |
| Tuỳ chọn `reset_optimizer_on_sync`; RNG riêng mỗi agent (`seed`); replay buffer nhận seed | `agents/node_agent.py`, `dqn.py`, `q_learning.py` |

### 3.2 Môi trường, an toàn, baseline
- `env/obs_layout.py` — **hợp đồng bố cục state duy nhất**: `[one-hot pha × P | elapsed | queue × L | speed × L | density × L]`.
  Mock env, baseline greedy, `SignalController` (CityFlow) và `behavior_cloning.ObservationLayout` cùng dùng, có test đối chiếu.
- `env/safety.py` — `PhaseSafetyController`: C-01…C-05 (xanh tối thiểu, vàng, all-red, pha không hợp lệ, thứ tự chu trình tuỳ chọn);
  đếm lý do ghi đè để tính `safety_violation_rate`.
- `env/mock_env.py` — `MockTrafficEnv`: mô phỏng hàng đợi nhiều giao lộ, 4 hồ sơ lưu lượng khác nhau (heterogeneity),
  bước quyết định cấu hình được (`delta_t_s`). Không import torch/cityflow.
- `agents/baselines/` — `fixed_time.py` và `actuated.py` (greedy longest-queue).

### 3.3 Bộ thí nghiệm
- `train_fedmarl.py` — so sánh `fixed_time`, `greedy_queue`, `independent`, `fedavg`, `fedprox`, `centralized` trên lưu lượng
  giống nhau (`--hetero 0`) hoặc khác nhau (`--hetero 1`). `centralized` là baseline Centralized MARL: **một** agent (một mạng,
  một replay buffer) điều khiển mọi giao lộ. `--algo dqn|qlearning` đổi thuật toán mà không sửa vòng lặp. Vòng 0 phát **một** backbone w⁰ chung; ghi KPI, độ lệch backbone,
  đếm vi phạm theo lý do; chạy lại với cùng seed cho kết quả giống hệt.
- `aggregate_results.py` — gộp nhiều seed thành bảng mean ± std và **so sánh cặp với `independent` trên cùng seed**
  (`results/multiseed_summary.csv`).

### 3.4 Port demo CityFlow (`main_fedmarl.py`)
- `build_agent()` chọn lớp con theo `--trainer` (`local` → `QLearningAgent`, `dqn` → `DQNAgent`, `llm` → `BehaviorCloningAgent`).
- `decision_point()` dùng chung cho mọi thuật toán: `get_state` → `get_reward` → `store_transition` + `train_local_model` → `select_action` → `apply_action`.
  Hành động bị lớp an toàn chặn vẫn được lưu (hành động đề xuất) kèm phạt `REWARD_OVERRIDE_PENALTY`.
- State có khối [pha | elapsed]; `SignalController` đếm số đề xuất và số lần bị chặn theo lý do.
- Thêm `--no-fl`, `--fedprox-mu`; ghi `render/kpi.csv` và `kpi_summary` trong `fl_log.json`; engine luôn được giải phóng trong `finally`.

- `experiments_cityflow.py` — thí nghiệm nhiều seed trên CityFlow thật (chạy song song, chạy lại thì bỏ qua lần đã có). Huấn luyện
  nhiều episode rồi đánh giá một episode greedy, không học; dùng lại `SignalController` và `decision_point` của demo.

### 3.5 Kiểm thử và tài liệu
- 49 test (`tests/`): kiến trúc Decoupled (không rò rỉ `local_policy_head`), FedAvg, các luật an toàn, DQN + biên giới FL
  (n_k, target resync, FedProx kéo về neo, seed), bố cục state, **tái lập toàn bộ quá trình huấn luyện** (4 mode học, cùng seed ⇒ cùng
  kết quả; seed khác ⇒ kết quả khác), baseline Centralized dùng chung một agent, tuỳ chọn `--algo`, và **bản port CityFlow chạy trên
  engine giả** (4 cấu hình end-to-end), và các hàm thuần của `experiments_cityflow.py`.
- `docs/RL_INTEGRATION_GUIDE.md` (§2 viết thuật toán mới, §3 thay mạng, biên giới FL, seed, bố cục state, khác biệt với PPO).
- Cập nhật `CLAUDE.md`, `README.md`; `.gitignore` thêm `!/env/` (luật `ENV/` đang ignore nhầm thư mục `env/` trên Windows).

## 4. Tinh chỉnh DQN

| Thay đổi | Tác động (hàng đợi TB, lưu lượng khác nhau, 1 seed) |
|---|---|
| Bước quyết định 5 s → **10 s** | 190 → ~140 (đòn bẩy lớn nhất: ở 5 s, đổi pha tốn 4 s vàng + all-red) |
| 100 episode, cập nhật mỗi bước, target sync 50, ε decay 0.4 | ~140 → 125–137 |
| FedProx μ 0.01 → **0.001** | 334 → ~118 (μ=0.01 quá mạnh) |

> **Đính chính (kiểm tra lại bằng 10 seed):** bước quyết định 5 s so với 10 s cho hàng đợi 135.0 ± 18.0 so với 132.3 ± 14.0
> (lưu lượng khác nhau) và 252.9 ± 20.2 so với 237.7 ± 15.0 (giống nhau), tức **không có khác biệt đáng tin**. Kết luận "đòn bẩy
> lớn nhất" ở bảng trên (1 seed) không được xác nhận. Ngoài ra, huấn luyện trên CityFlow **không lặp lại chính xác** giữa hai lần
> chạy cùng seed (`results/behaviour/repeatability.csv`).

## 5. Kết quả trên môi trường giả lập (hàng đợi TB, 10 seed 0–9, thấp hơn là tốt hơn)

Trung bình ± độ lệch chuẩn giữa các seed:

| Chế độ | Lưu lượng khác nhau | Lưu lượng giống nhau |
|---|---|---|
| fixed_time | 196.1 | 350.4 |
| greedy_queue | **114.0** | 221.3 |
| independent DQN | 124.3 ± 8.8 | 239.8 ± 15.1 |
| FedAvg | 128.4 ± 10.6 | 217.4 ± 11.0 |
| FedProx (μ=0.001) | 121.4 ± 5.5 | 219.7 ± 7.6 |
| Centralized (một agent cho mọi giao lộ) | 118.6 ± 4.3 | **211.4 ± 8.6** |

So sánh **cặp** với `independent` trên cùng seed (hiệu = mode − independent; âm = tốt hơn):

| Chế độ | Khác nhau: hiệu TB ± std (số seed tốt hơn) | Giống nhau: hiệu TB ± std (số seed tốt hơn) |
|---|---|---|
| FedAvg | +4.0 ± 14.3 (5/10) | −22.4 ± 16.7 (9/10) |
| FedProx | −3.0 ± 7.1 (8/10) | −20.1 ± 20.4 (9/10) |
| Centralized | −5.8 ± 10.0 (7/10) | −28.3 ± 18.0 (10/10) |

- **Lưu lượng giống nhau:** chia sẻ có lợi — cả ba cách tốt hơn independent ở 9–10/10 seed (hàng đợi giảm khoảng 8–12%).
- **Lưu lượng khác nhau:** các chênh lệch đều nhỏ hơn dao động giữa các seed → **chưa kết luận được**. Lợi thế của Centralized ở
  đây yếu hơn so với bản 5 seed (−10.0, 5/5 → −5.8, 7/10), nên không nói nó luôn tốt nhất.
- Trên mock, baseline greedy vẫn nhỉnh hơn mọi phương pháp học ở lưu lượng khác nhau.

Dữ liệu: `results/{a,s1…s9}_{het,hom}_{base,fl,cen}_*.csv`, `results/multiseed_summary.csv`; tái tạo bằng `python -m scripts.aggregate_results`.

## 5b. Kết quả trên CityFlow thật (10 seed)

**Thiết lập:** lưới 1×2 (2 giao lộ), episode 1800 s, quyết định mỗi 10 s. Phương pháp học: 20 episode huấn luyện, rồi 1 episode
đánh giá greedy (không học). FL mỗi 100 bước. DQN dùng hyperparameter đã tinh chỉnh trên mock (khác tham số mặc định của demo).

**Kịch bản lưu lượng** (giây giữa hai xe của mỗi luồng): *thấp* 10; *vừa* 5; *nặng* 2 (kịch bản gốc của demo, quá tải);
*lệch* = trục ngang 10, hướng dọc 3 ở giao lộ 1 và 15 ở giao lộ 2.

**Thời gian di chuyển trung bình (giây, thấp hơn là tốt hơn):**

| Lưu lượng | Đèn cố định 4 pha | Đèn cố định 2 pha | Greedy | RL độc lập | FedAvg | FedProx | Centralized |
|---|---|---|---|---|---|---|---|
| Thấp | 91.9 | 58.0 | 58.0 | **54.7** | 55.7 | **54.7** | 57.0 |
| Vừa | 486.3 | 62.7 | 62.7 | 61.9 | 61.8 | **59.0** | 62.4 |
| Nặng | 734.5 | 561.2 | 560.7 | 480.9 | **470.8** | 472.0 | 482.1 |
| Lệch | 465.0 | 276.9 | 79.1 | 62.4 | 62.8 | **60.4** | 61.0 |

Đèn cố định 4 pha yếu vì luồng xe không có rẽ trái (2 pha bị bỏ phí); dùng bản **2 pha** làm mốc so sánh đèn cố định.

**So sánh cặp với RL độc lập** (hiệu thời gian di chuyển, giây; số seed tốt hơn):

| Lưu lượng | FedAvg | FedProx | Centralized |
|---|---|---|---|
| Thấp | +1.0 ± 3.5 (5/10) | +0.0 ± 3.6 (6/10) | +2.3 ± 2.8 (2/10) |
| Vừa | −0.1 ± 3.4 (4/10) | −2.8 ± 3.7 (7/10) | +0.5 ± 4.1 (5/10) |
| Nặng | −10.1 ± 26.7 (6/10) | −9.0 ± 34.6 (6/10) | +1.2 ± 29.0 (7/10) |
| Lệch | +0.5 ± 2.4 (3/10) | −1.9 ± 3.4 (7/10) | −1.4 ± 3.1 (7/10) |

**Kết luận được:**
- RL có ích rõ khi giao thông khó: so với greedy, RL độc lập giảm thời gian di chuyển khoảng 14% (nặng) và 21% (lệch); số xe đi hết
  hành trình ở mức nặng khoảng 2600 so với 2100. Ở mức thấp và vừa, chênh lệch nhỏ.
- Sau khi học, **chưa thấy FL hơn hay kém RL độc lập một cách đáng tin**. Với 12 phép so sánh, một vài chênh lệch cỡ này có thể do may rủi.
- **Không quan sát thấy negative transfer**, kể cả ở kịch bản lệch.

**Dấu hiệu (phân tích thêm sau khi có kết quả chính, chưa phải kết luận):** số xe chờ trung bình **trong lúc học** (episode 10–19):

| Lưu lượng | RL độc lập | FedAvg (số seed tốt hơn) | FedProx | Centralized |
|---|---|---|---|---|
| Thấp | 3.15 | 3.08 (7/10) | 3.01 (7/10) | 3.25 (5/10) |
| Vừa | 28.3 | 26.6 (9/10) | 27.7 (6/10) | 27.0 (7/10) |
| Nặng | 92.3 | 87.2 (9/10) | 87.9 (7/10) | 89.6 (8/10) |
| Lệch | 20.9 | 19.2 (9/10) | 19.7 (7/10) | 19.0 (7/10) |

Dữ liệu: `results/cityflow/{raw,train,summary,learning}.csv`. Tái tạo (trong container, khoảng vài phút với 6 worker):

```bash
python -m scripts.experiments_cityflow --workers 6        # chỉ chạy các lần còn thiếu; xoá raw.csv và train.csv để chạy lại từ đầu
python -m scripts.experiments_cityflow --aggregate-only   # chỉ in bảng
```

## 6. Chưa xong / hạn chế

- **Thí nghiệm CityFlow còn hẹp:** 2 giao lộ cùng cấu trúc; lịch xe vào gần như cố định, nên 10 seed chủ yếu phản ánh độ ngẫu nhiên của
  agent chứ không phải của giao thông. Mức nặng quá tải (xe phải chờ ngoài mạng), nên thời gian di chuyển ở đó kém tin cậy hơn.
- Greedy trên CityFlow là "nhiều xe chờ nhất" trên các làn mỗi pha phục vụ, không phải actuated theo cảm biến vòng lặp.
- **Tính không đồng nhất trong môi trường giả lập chỉ ở lưu lượng.** Mọi giao lộ cùng 4 pha, 28 làn, cùng kích thước state. Vì vậy chưa
  kiểm tra được loại không đồng nhất mà negative transfer được kỳ vọng xuất hiện nhiều nhất (khác số làn, khác số pha); và baseline
  Centralized chỉ chạy được khi mọi giao lộ cùng kích thước state.
- **Các agent chưa phối hợp trực tiếp với nhau.** Mỗi agent chỉ thấy giao lộ của mình (chưa có neighbor embedding, MDP_SPEC §2.2); trong
  môi trường giả lập các giao lộ còn độc lập hoàn toàn. Liên hệ duy nhất giữa chúng là qua FL.
- Demo `main_fedmarl.py` chưa có chế độ `--eval` (đánh giá greedy hiện chỉ có trong `experiments_cityflow.py`).
- Nhiều đề xuất vẫn bị lớp an toàn chặn (mock khoảng 7–13%; CityFlow 13–39%, tuỳ kịch bản và phương pháp).
- `actuated.py` thực chất là greedy longest-queue, **không** phải bộ điều khiển actuated theo cảm biến vòng lặp như PROJECT_GUIDELINES §2.2 mô tả.
- `main_demo_fedmarl.py` là bản sao của file demo cũ (không còn khớp API agents) — cần xác nhận với người phụ trách trước khi xoá.
- Chưa làm: neighbor embedding, PPO, action masking, các topology Arterial/Corridor và các kịch bản nhu cầu.
- `metadata()` của agent chưa có thống kê lưu lượng để phân cụm.

## 7. Việc cần các thành viên còn lại

- **Người phụ trách FL:** sửa phân cụm (hiện chỉ tổng hợp cụm đông nhất nhưng `broadcast()` gửi cho mọi client); xác nhận FedProx
  nằm ở client (đã có hook) nên `server.fedprox_mu` không cần dùng.
- **Người phụ trách CityFlow:** thống nhất bố cục state (`env/obs_layout.py`); cung cấp quan hệ kề giữa các giao lộ cho neighbor embedding;
  topology/lưu lượng không đồng nhất (generator đã hỗ trợ số làn/khoảng cách, `main_fedmarl.py` mới chỉ dùng `rows/cols`).

## 8. Hướng dẫn chạy cho thành viên khác (đặc biệt người phụ trách FL)

> Demo CityFlow trên nhánh này **đã chạy được** với CityFlow thật trong Docker (1800 bước, có FL và không FL: đủ 18 vòng FL,
> `local_policy_head` giữ nguyên, độ lệch backbone về 0 sau mỗi vòng). Nếu có lỗi, hãy gửi lại toàn bộ thông báo lỗi.

### 8.1 Lấy nhánh về

```bash
git fetch origin
git checkout marl/rl-frame
```

### 8.2 Phần chạy không cần Docker / CityFlow (xác nhận nhanh môi trường và agent)

Cần Python ≥ 3.10, `numpy`, `torch` (bản CPU) và `pytest`. **`torch` và `pytest` không có trong `requirements.txt`**
(Dockerfile cài `torch` riêng; `pytest` chưa có ở đâu) nên cần cài tay:

```bash
pip install numpy pandas
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install pytest

python -m pytest tests -q                                      # kỳ vọng: 49 passed
python -m scripts.train_fedmarl --hetero 1 --episodes 100 --tag het    # independent / FedAvg / FedProx + 2 baseline (vài phút)
python -m scripts.train_fedmarl --hetero 0 --episodes 100 --tag hom    # đối chứng: giao lộ giống nhau
python -m scripts.aggregate_results                                    # gộp nhiều seed -> results/multiseed_summary.csv
```

Để thử `FederatedServer` mới của mình, chỉ cần thay `federated/server.py` rồi chạy lại hai lệnh `train_fedmarl.py` ở trên và
so sánh `results/*_summary.csv`. Agent chỉ dùng ba hàm của server: `extract_weights()`, `load_global_weights()`, `metadata()`
(chỉ khi bật phân cụm).

### 8.3 Demo CityFlow thật (trong Docker, Python 3.10)

```bash
cd cityflow
docker compose up -d --build        # lần đầu mất vài phút (build CityFlow từ source)

# chạy thử nhanh (vài giây)
docker compose exec cityflow python -m scripts.main_fedmarl --trainer dqn --steps 200 --fl-interval 100
```

**Kết quả đúng sẽ có:**
- Các khối `[FL Round 1]`, `[FL Round 2]` với ba chặng UPLINK → AGGREGATE → DOWNLINK.
- Dòng `local_policy_head giữ nguyên ✓` ở chặng DOWNLINK.
- Độ lệch backbone `... → 0.000000` sau mỗi vòng.
- Cuối buổi chạy: `Average travel time`, `Hàng đợi TB`, tỷ lệ `vi phạm/bị chặn`, và đường dẫn các file replay.

**Các biến thể:**

```bash
# đầy đủ hơn
docker compose exec cityflow python -m scripts.main_fedmarl --trainer dqn --steps 1800 --fl-interval 100

# đối chứng không FL
docker compose exec cityflow python -m scripts.main_fedmarl --trainer dqn --no-fl --steps 1800

# FedProx phía client
docker compose exec cityflow python -m scripts.main_fedmarl --trainer dqn --fedprox-mu 0.001 --steps 1800

# lưới lớn hơn (2x2 giao lộ)
docker compose exec cityflow python -m scripts.main_fedmarl --trainer dqn --rows 2 --cols 2 --steps 600

# Q-learning một bước (agent đơn giản nhất); '--trainer llm' cần API key trong .env, KHÔNG dùng để thử lần đầu
docker compose exec cityflow python -m scripts.main_fedmarl --trainer local --steps 200
```

Dừng container khi xong: `docker compose down`.

### 8.4 Xem kết quả

- KPI: `cityflow/sample/demo_fl/render/kpi.csv` (hàng đợi, số xe, reward TB, độ lệch backbone theo từng lần quyết định) và
  khối `kpi_summary` trong `render/fl_log.json`.
- Replay trên trình duyệt (chạy trên **host**, không phải trong container):

```bash
cd cityflow/frontend
python -m http.server 8000      # mở http://localhost:8000
```

Nạp `replay_roadnet.json` và `replay.txt` từ `cityflow/sample/demo_fl/render/`; tuỳ chọn thêm `fl_chart.txt` và `fl_log.json`.
Mỗi lần chạy **ghi đè** thư mục `cityflow/sample/demo_fl/`, nên hãy sao lưu `render/` nếu muốn giữ kết quả cũ.

### 8.5 Sự cố thường gặp

| Triệu chứng | Nguyên nhân / cách xử lý |
|---|---|
| `Read-only file system`, `Input/output error` khi build | Ổ chứa ổ đĩa ảo của Docker (mặc định ổ C:) đã đầy. Giải phóng ≥ 20 GB hoặc chuyển *Disk image location* của Docker Desktop sang ổ khác; rồi `docker builder prune -a -f` và `docker compose build --no-cache`. |
| `dpkg-preconfigure: ... not found` khi build | Cache build đã hỏng do ổ đầy: `docker builder prune -a -f`, sau đó build lại với `--no-cache`. |
| Container không thấy `main_fedmarl.py` / `/workspace` rỗng | Đường dẫn repo có ký tự không phải ASCII (ví dụ "Đ"): sao chép repo sang đường dẫn không dấu rồi chạy lại. |
| `No module named pytest` / `torch` | Cài tay như mục 8.2 (hai gói này chưa nằm trong `requirements.txt`). |
| `TypeError` / `AttributeError` khi tạo agent trong demo | Đang chạy nhầm `main_demo_fedmarl.py` (bản cũ, không còn khớp API `agents/`). Dùng `main_fedmarl.py`. |
| Lỗi khác trong demo CityFlow | Gửi lại toàn bộ thông báo lỗi (kèm vài dòng log phía trên nó). |
