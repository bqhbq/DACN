# Getting Started — FedMARL-ATSC trên CityFlow

Mọi lệnh Python chạy **trong Docker**; máy host chỉ cần Docker và trình duyệt. Dùng Dev Container thì bỏ tiền tố `docker compose exec cityflow`.

## 1. Build

```bash
docker compose up -d --build                                         # ở gốc repo; lần đầu mất vài phút
docker compose exec cityflow python -c "import cityflow; print('OK')"
```

## 2. Chạy demo

```bash
docker compose exec cityflow python -m scripts.main_fedmarl                                    # mặc định: 1×2, 600 bước, Q-learning
docker compose exec cityflow python -m scripts.main_fedmarl --trainer dqn --steps 200 --fl-interval 100   # chạy nhanh
docker compose exec cityflow python -m scripts.main_fedmarl --trainer dqn --no-fl              # đối chứng không FL
docker compose exec cityflow python -m scripts.main_fedmarl --no-turn --straight-lanes 1       # chỉ đi thẳng (như bản cũ)
```

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--rows`, `--cols` | 1, 2 | Kích thước lưới |
| `--steps` | 600 | Số bước mô phỏng |
| `--decision-interval` | 10 | Số bước giữa hai lần quyết định |
| `--fl-interval` | 100 | Số bước giữa hai vòng FL |
| `--trainer` | `local` | `local` (Q-learning), `dqn`, `llm` (cần key trong `.env`) |
| `--llm-provider` | `gemini` | `gemini` / `openai` |
| `--no-fl` | tắt | Các node học độc lập |
| `--fedprox-mu` | 0 | > 0 bật FedProx |
| `--seed` | 42 | Seed |
| `--no-turn` | tắt | Bỏ luồng rẽ trái/phải, chỉ đi thẳng |
| `--straight-lanes` | 2 | Số làn đi thẳng mỗi hướng (≥ 2 để xe chuyển làn) |

### Các kịch bản đường khác nhau

```bash
# Lưới nhỏ: 1 giao lộ
docker compose exec cityflow python -m scripts.main_fedmarl --rows 1 --cols 1 --trainer dqn
# Hành lang 1×4 (sóng xanh dọc trục chính)
docker compose exec cityflow python -m scripts.main_fedmarl --rows 1 --cols 4 --trainer dqn --steps 1800
# Lưới 2×2 / 3×3
docker compose exec cityflow python -m scripts.main_fedmarl --rows 2 --cols 2 --trainer dqn --steps 1800
docker compose exec cityflow python -m scripts.main_fedmarl --rows 3 --cols 3 --trainer dqn --steps 3600
# Đường rộng: 3 làn đi thẳng mỗi hướng (chuyển làn nhiều hơn)
docker compose exec cityflow python -m scripts.main_fedmarl --rows 2 --cols 2 --straight-lanes 3 --trainer dqn
# Đường hẹp, chỉ đi thẳng (kịch bản gốc)
docker compose exec cityflow python -m scripts.main_fedmarl --no-turn --straight-lanes 1
# Cùng kịch bản, khác seed / so sánh có-không FL
docker compose exec cityflow python -m scripts.main_fedmarl --rows 2 --cols 2 --trainer dqn --seed 7
docker compose exec cityflow python -m scripts.main_fedmarl --rows 2 --cols 2 --trainer dqn --no-fl
```

Mỗi lần chạy ghi đè `cityflow/sample/demo_fl/`; muốn giữ kết quả thì chép thư mục `render/` ra chỗ khác trước khi chạy kịch bản tiếp.

Kết quả ghi vào `cityflow/sample/demo_fl/render/`: `replay_roadnet.json`, `replay.txt`, `fl_log.json`, `fl_chart.txt`, `kpi.csv`.

## 3. Xem replay (trên host)

```bash
cd cityflow/frontend && python -m http.server 8000
```

Mở <http://localhost:8000>, nạp `replay_roadnet.json` + `replay.txt` (tuỳ chọn `fl_chart.txt`, `fl_log.json`, roadnet gốc `cityflow/sample/demo_fl/roadnet.json`). Phím: `P` dừng, `[` `]` lùi/tiến, `1` `2` chậm/nhanh.
