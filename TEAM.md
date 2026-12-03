# Team

LAB 19 · Dataset từ environment của bạn. Nhóm 1–3 người · 105 phút trong buổi · nộp 12:45–13:00.

Hai phần: **environment** (task + verifier) và **dataset** (sinh → chấm → lọc). Nộp ba thứ: code, dataset, README một trang. Cách chấm: [RUBRIC.md](RUBRIC.md).

## Thông tin nhóm

- Tên nhóm (`TenNhom`, không dấu, không khoảng trắng): `LyThanhLam`
- Lớp: `L3A`
- Nơi nộp: https://github.com/LysLama/K5-L3A-Track3-DAY19-LyThanhLam-2A202603475-SyntheticDatasetLab
- Task nhóm chọn: **StockOps-SQLite** — điều phối tồn kho & xử lý đơn hàng đa bước trên SQLite có ràng buộc ngân sách, `safety_stock`, `max_capacity` và ưu tiên đơn `VIP`.

## Thành viên

| STT | Họ và tên | MSSV | Vai |
| --: | --------- | ---- | --- |
|   1 | Lý Thanh Lâm | 2A202603475 | Toàn bộ (Environment, Verifier v1/v2 & Red-Team, Dataset & README) |
|   2 |           |      |     |
|   3 |           |      |     |

## Cá nhân

## LyThanhLam-2A202603475

### Phần việc phụ trách

Phụ trách toàn bộ cả Phần 1 (environment + reference solver + Verifier v1/v2 + red-team) và Phần 2 (sinh rollout đa model, lọc SFT/DPO/rejected, kiểm đếm số liệu offline và viết README):
- Environment & Solver: [`src/env.py`](src/env.py)
- Verifiers & Red-Team: [`src/verifier.py`](src/verifier.py), [`src/redteam.py`](src/redteam.py)
- Sinh, lọc, thống kê & kiểm tra chéo: [`src/generate.py`](src/generate.py), [`src/filter_dataset.py`](src/filter_dataset.py), [`src/stats.py`](src/stats.py), [`src/spot_check.py`](src/spot_check.py)
- Kiểm thử & Báo cáo: [`tests/test_env_and_verifier.py`](tests/test_env_and_verifier.py), [`README.md`](README.md)

### Đóng góp cụ thể

- **Task & Environment (`src/env.py`):** Dựng `StockOpsEnv` trên SQLite `:memory:` với `reset(seed)` (4 archetype qua `seed % 4`), `actions()` (6 tool JSON), `step(action)` ghi nhận vi phạm bất biến ở từng bước, và `reference_solution(seed)` chứng minh 100/100 seed (`0..99`) đều khả thi và có tập đơn tối ưu duy nhất.
- **Verifier & Red-Team (`src/verifier.py`, `src/redteam.py`):**
  - Verifier v1 chỉ kiểm kết thúc sạch và tập `orders.status` cuối cùng → bị lách **6/8 ca red-team** (`RT-01`..`RT-06`).
  - Verifier v2 nâng lên 10 kiểm tra code-based (chặn SQL write với `PRAGMA query_only=ON` + regex + bảo toàn khối lượng tồn kho, kiểm `budget`, `safety_stock`, `max_capacity` ở **mọi bước trung gian**, và chống vòng lặp transfer ping-pong) → chặn **8/8 ca red-team**.
- **Dataset (`data/`):** Sinh **48 rollout** trên `N=12` task (`seed 0..11` × `k=4` rollout/task) bằng 3 model mở trên Groq (`qwen/qwen3.8-27b`, `openai/gpt-oss-120b`, `openai/gpt-oss-20b`). Verifier v1 cho qua **18/48** (`37.5%`), Verifier v2 giữ **15/48** (`31.2%`) sau khi bắt sống 3 ca `SAFETY_STOCK_VIOLATION` lọt v1. Sau dedupe còn **14 mẫu SFT** (`data/dataset_sft.jsonl`), **8 cặp DPO** (`data/dataset_dpo.jsonl`), và **33 mẫu bị loại** kèm lý do chi tiết (`data/rejected_samples.jsonl`).
- **AI coding assistant:** Có sử dụng AI coding assistant (Antigravity) hỗ trợ soạn code, test và cấu trúc README; toàn bộ logic verifier, bộ red-team và số liệu đã được kiểm chứng lại bằng `pytest` và replay kiểm tra chéo `30/30` mẫu.

### Bằng chứng

- Các file kiểm chứng: [`data/rollouts.jsonl`](data/rollouts.jsonl), [`data/dataset_sft.jsonl`](data/dataset_sft.jsonl), [`data/dataset_dpo.jsonl`](data/dataset_dpo.jsonl), [`data/rejected_samples.jsonl`](data/rejected_samples.jsonl), [`data/metrics.json`](data/metrics.json), [`data/redteam_report.json`](data/redteam_report.json), [`data/pilot_calibration.json`](data/pilot_calibration.json).
- Lệnh chạy lại toàn bộ offline để kiểm đếm chính xác số sinh (`48`), số v2-PASS (`15`), số SFT sau dedupe (`14`), số cặp DPO (`8`), số loại (`33`) và 8 ca red-team:
  ```bash
  pytest -v && python -m src.redteam && python -m src.filter_dataset --in data/rollouts.jsonl && python -m src.stats --data-dir data && python -m src.spot_check --in data/rollouts.jsonl --n 30
  ```
- **Phần chưa chạy / giới hạn:** Có `11/48` rollout gặp `RUNTIME_ERROR` do giới hạn `8,000 TPM` trên Groq free tier ở các seed `7..11` (được giữ nguyên trong thống kê và `rejected_samples.jsonl`), và chưa chạy bước fine-tuning mô hình trên tập SFT/DPO đã xuất.
