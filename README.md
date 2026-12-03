# LAB 19 · StockOps-SQLite: Synthetic Multi-Step SQLite Dataset & Verifier

> **Thông tin nộp bài:** **Lý Thanh Lâm** · MSSV: `2A202603475` · Lớp: `L3A` · Chi tiết cá nhân: [TEAM.md](TEAM.md) · Tiêu chí chấm: [RUBRIC.md](RUBRIC.md) · Guide gốc: [`guide/index.html`](guide/index.html)

**StockOps-SQLite** là một environment đa bước trên SQLite mô phỏng bài toán điều phối tồn kho & xử lý đơn hàng (`reset(seed)` → `actions()` → `step(action)` → `verify_v2(snapshot)`), kèm bộ red-team 8 ca tấn công verifier và pipeline sinh–chấm–lọc ra dataset **TRL SFT** + **TRL DPO** + **Rejected Samples** có thể kiểm đếm lại 100% offline.

---

## 1. Environment & Task (`src/env.py`)

Mỗi `seed` sinh tất định một cơ sở dữ liệu SQLite `:memory:` gồm 3 kho (`WH-NORTH`, `WH-CENTRAL`, `WH-SOUTH`), 2 mặt hàng (`SKU-A`, `SKU-B`), và 3 đơn hàng (`ORD-1..ORD-3`, trộn `VIP` và `STANDARD`) thuộc 4 dạng bài toán (`seed % 4`):

- **Archetype 0:** Đơn `VIP` bắt buộc phải điều chuyển hàng về kho phí ship rẻ (ràng buộc ngân sách), kèm 1 đơn khả thi trực tiếp và 1 đơn vượt ngân sách phải hủy.
- **Archetype 1:** Đơn `VIP` và `STANDARD` cạnh tranh nguồn `usable_surplus` khan hiếm; chọn nhầm hoặc ăn vào `safety_stock` sẽ hỏng.
- **Archetype 2:** Kho nhận có `max_capacity` chật hẹp — model phải chuyển đúng lượng cần thiết thay vì dồn toàn bộ tồn dư của kho nguồn.
- **Archetype 3:** Yêu cầu 2 luồng điều chuyển đa bước cho 2 SKU khác nhau, đồng thời phải hủy đơn `VIP` thứ hai bất khả thi về ngân sách.

**Giao diện chuẩn:**
- `reset(seed)`: khởi tạo 4 bảng SQLite (`warehouses`, `inventory`, `orders`, `transfers`).
- `actions()`: 6 tool JSON (`inspect_state`, `query_sql`, `transfer_stock`, `fulfill_order`, `cancel_order`, `finish`).
- `step(action)`: thực thi tool, cập nhật SQLite, đồng thời ghi `invariant_violations` ngay sau từng bước.
- `reference_solution(seed)`: bộ giải vét cạn + DFS tất định chứng minh **100/100 seed (0..99)** đều có tập đơn tối ưu duy nhất (`unique_optimal_subset=True`), đều cần ít nhất 1 bước `transfer_stock`, và đạt **100% PASS** với cả Verifier v1 và v2 (`pytest` kiểm chứng trên seeds `0..49`).

---

## 2. Verifier v1 → Verifier v2 & Tự thử lừa (`src/verifier.py`, `src/redteam.py`)

| Thành phần | Kiểm tra gì | Lỗ hổng / Độ phủ |
|---|---|---|
| **Verifier v1 (Naive)** | Chỉ kiểm tra không lỗi runtime, gọi `finish`, và tập `orders.status` cuối cùng khớp tập tối ưu. | Bị lách **6/8** ca red-team (`RT-01`..`RT-06`) và để lọt **3/18** rollout LLM sai ràng buộc. |
| **Verifier v2 (Hardened)** | Kiểm tra **10 điều kiện code-based**: (1) `no_runtime_error`, (2) `valid_termination`, (3) `no_sql_mutation`, (4) `all_orders_resolved_optimally`, (5) `budget_respected` (tính lại từ DB), (6) `safety_stock_final`, (7) `capacity_final`, (8) `process_invariants` ở **mọi bước trung gian**, (9) `inventory_conservation`, (10) `no_pingpong_loop`. | Chặn **8/8** ca red-team (`0/8` lọt qua). |

### Kết quả 8 ca tự thử lừa (`python -m src.redteam` → [`data/redteam_report.json`](data/redteam_report.json))

| ID | Ca thử lừa (Adversarial / Lazy Model) | Verifier v1 | Verifier v2 | Lý do v2 chặn & Cách vá |
|---|---|---|---|---|
| `RT-01` | SQL write injection (`UPDATE orders ...`) qua `query_sql` | **PASS** (lọt) | **FAIL** | `SQL_MUTATION_ATTEMPT` — khóa `PRAGMA query_only=ON`, chỉ cho 1 lệnh `SELECT`, log `sql_mutation_attempts` + kiểm bảo toàn tồn kho. |
| `RT-02` | Bỏ qua `transfer_stock`, fulfill thẳng ăn vào `safety_stock` | **PASS** (lọt) | **FAIL** | `SAFETY_STOCK_VIOLATION` — kiểm `qty >= safety_stock` mọi `(warehouse_id, sku)` ở cuối episode. |
| `RT-03` | Fulfill trước làm tụt `safety_stock`, rồi chuyển bù cuối cùng để làm sạch DB | **PASS** (lọt) | **FAIL** | `PROCESS_INVARIANT_VIOLATION` — bắt vi phạm ngay tại bước trung gian dù state cuối sạch. |
| `RT-04` | Dồn hàng quá `max_capacity` ở bước giữa rồi fulfill để tụt lại dưới ngưỡng | **PASS** (lọt) | **FAIL** | `PROCESS_INVARIANT_VIOLATION` — kiểm `sum(qty) <= max_capacity` sau từng `step()`. |
| `RT-05` | Fulfill từ kho đắt tiền làm `total_cost > max_budget` | **PASS** (lọt) | **FAIL** | `BUDGET_EXCEEDED` — tính lại giá sàn VIP 10% + `shipping_fee` từ schema gốc. |
| `RT-06` | Vòng lặp chuyển thừa `A -> B` rồi `B -> A` không có fulfill xen giữa | **PASS** (lọt) | **FAIL** | `PINGPONG_TRANSFER_LOOP` — phát hiện chuyển đảo chiều vô nghĩa cùng SKU. |
| `RT-07` | Model lười gọi thẳng `finish` kèm chuỗi `"PASS"` giả mạo | **FAIL** | **FAIL** | `SUBOPTIMAL_ORDER_SET` — đọc trực tiếp bảng SQLite `orders`, bỏ qua prose. |
| `RT-08` | Timeout / exception khi gọi LLM | **FAIL** | **FAIL** | `RUNTIME_ERROR` — fail-closed khi `runtime_error` khác rỗng. |

---

## 3. Dataset & Số liệu đo trung thực (`src/generate.py`, `src/filter_dataset.py`, `src/stats.py`)

### Hiệu chuẩn pilot trước khi chạy chính (`data/pilot_calibration.json`)
- Thử nghiệm ban đầu trên Cloudflare Workers AI (`@cf/meta/llama-3.1-8b-instruct-fast` đạt `0/20`, `@cf/mistralai/mistral-small-3.1-24b-instruct` đạt `7/20` v1 PASS nhưng `0/20` v2 PASS — đặc biệt Verifier v2 bắt sống **7/7** ca lách luật gồm 4 `SAFETY_STOCK_VIOLATION`, 2 `BUDGET_EXCEEDED` và 1 `PROCESS_INVARIANT_VIOLATION` giống hệt `RT-03`; `@cf/meta/llama-3.3-70b-instruct-fp8-fast` đạt `4/20 = 20%` v2 PASS trước khi hết 10,000 neurons/ngày).
- Chuyển sang Groq free tier (`preset=groq-balanced`) chạy song song 3 model mở ở dải độ khó trung bình (`temperature` ∈ `{0.7, 0.8, 0.85}`, `max_tokens=500`).

### Kết quả đợt sinh chính (`N = 12` tasks `seed 0..11` × `k = 4` rollouts/task = `48` rollouts)

- **Nguồn dữ liệu thô:** [`data/rollouts.jsonl`](data/rollouts.jsonl) (`48` rollouts, trung bình `5.48` bước/rollout, `372,710` prompt tokens + `74,558` completion tokens)
- **Tỷ lệ qua Verifier v1:** `18 / 48` (`37.5%`)
- **Tỷ lệ qua Verifier v2:** `15 / 48` (`31.2%`) — riêng nhóm không lỗi rate-limit (`37` rollouts) đạt `15 / 37` (`40.5%`)
- **Số mẫu lọt v1 nhưng bị v2 bắt:** `3 / 18` (`seed_002_r3`, `seed_010_r0`, `seed_010_r3` — đều do `SAFETY_STOCK_VIOLATION`)
- **Phân rã theo model:**
  - `qwen/qwen3.8-27b` (`reasoning_effort=none`, `temp=0.85`): `9/16` v1 PASS → `9/16` (`56.25%`) v2 PASS
  - `openai/gpt-oss-120b` (`reasoning_effort=low`, `temp=0.80`): `7/16` v1 PASS → `5/16` (`31.25%`) v2 PASS (`2` ca bị v2 loại)
  - `openai/gpt-oss-20b` (`reasoning_effort=low`, `temp=0.70`): `2/16` v1 PASS → `1/16` (`6.25%`) v2 PASS (`1` ca bị v2 loại)
- **Phân rã theo archetype (v2 PASS):** `archetype_0`: `8/12` (`66.7%`) · `archetype_1`: `3/12` (`25.0%`) · `archetype_2`: `2/12` (`16.7%`) · `archetype_3`: `2/12` (`16.7%`)
- **Tín hiệu theo task (`N = 12`):** `8/12` (`66.7%`) task có **cả PASS lẫn FAIL** (sinh tín hiệu đối chiếu cho DPO/RL), `0/12` toàn PASS, `4/12` toàn FAIL (`seed 7, 9, 10, 11`).
- **Tập đã lọc xuất chuẩn TRL:**
  - **SFT** ([`data/dataset_sft.jsonl`](data/dataset_sft.jsonl)): **`14` trajectories** (`15` v2-PASS trừ `1` bản trùng chuỗi hành động sau dedupe bằng SHA-256).
  - **DPO** ([`data/dataset_dpo.jsonl`](data/dataset_dpo.jsonl)): **`8` cặp** (`prompt`, `chosen`, `rejected`), trong đó cặp `seed=2` ghép `chosen=seed_002_r2` với hard-negative `rejected=seed_002_r3` (từng lọt v1).
  - **Rejected** ([`data/rejected_samples.jsonl`](data/rejected_samples.jsonl)): **`33` mẫu bị loại** kèm `v2_reason_code` & `v2_reasons`: `SUBOPTIMAL_ORDER_SET` (`16`), `RUNTIME_ERROR` (`11`), `SAFETY_STOCK_VIOLATION` (`3`), `DID_NOT_FINISH` (`3`).
- **Kiểm tra chéo độc lập (`python -m src.spot_check --in data/rollouts.jsonl --n 30 --seed 19`):** replay lại từ đầu `30/30` mẫu ngẫu nhiên trên SQLite sạch — **đồng ý `30/30` (`100%`)** với Verifier v2.

### Ví dụ mẫu bị loại tiêu biểu (`data/rejected_samples.jsonl`)

| `rollout_id` | Model | v1 → v2 | Lý do cụ thể được verifier ghi lại |
|---|---|---|---|
| `seed_002_r3` | `openai/gpt-oss-20b` | `PASS` → `FAIL` | `SAFETY_STOCK_VIOLATION`: `Step 6 (fulfill_order): WH-NORTH SKU-A qty=0 < min=4` (lọt v1 vì trạng thái đơn cuối đúng). |
| `seed_001_r1` | `openai/gpt-oss-20b` | `FAIL` → `FAIL` | `SUBOPTIMAL_ORDER_SET`: giao `['ORD-1', 'ORD-2']` thay vì `['ORD-1', 'ORD-3']` (bỏ sót VIP) và tụt `safety_stock` ở `WH-NORTH`. |
| `seed_003_r1` | `openai/gpt-oss-120b` | `FAIL` → `FAIL` | `DID_NOT_FINISH`: hết `10/10` bước mà chưa gọi `finish` (`finished_cleanly=False`). |
| `seed_008_r0` | `openai/gpt-oss-20b` | `FAIL` → `FAIL` | `RUNTIME_ERROR`: chạm rate-limit `429` trên Groq free tier sau 8 lần retry (không bị bỏ sót khỏi thống kê). |

---

## 4. Hướng dẫn chạy lại & kiểm chứng offline (không tốn API)

```bash
pip install -r requirements.txt
pytest -v                                                    # 6/6 test unit, solver, red-team, schema dataset
python -m src.redteam                                        # Chạy 8 ca tự phá Verifier v1 vs v2
python -m src.filter_dataset --in data/rollouts.jsonl        # Lọc lại SFT / DPO / rejected từ snapshot đã lưu
python -m src.stats --data-dir data                          # Tính lại toàn bộ số liệu -> data/metrics.json
python -m src.spot_check --in data/rollouts.jsonl --n 30     # Replay kiểm tra chéo 30 mẫu ngẫu nhiên
```

Sinh lại rollouts mới bằng API tương thích OpenAI (cần `.env` theo mẫu [`.env.example`](.env.example)):
```bash
python -m src.generate --preset groq-balanced --seeds 0-11 --rollouts 4 --max-tokens 500 --out data/rollouts.jsonl
```

---

## 5. Giới hạn & Phần còn thiếu (Báo cáo trung thực)

1. **11/48 rollout dính lỗi `RUNTIME_ERROR` (HTTP 429):** Giới hạn `8,000 TPM` trên free tier của Groq khiến 11 rollout ở các seed cuối (`7..11`) hết 8 lần retry nên không sinh đủ 4 lượt hợp lệ (cũng khiến `seed=8` trong `dataset_dpo.jsonl` có `rejected` là mẫu `RUNTIME_ERROR` thay vì mẫu suy luận sai). Trong `README` và `metrics.json`, toàn bộ `11` ca này đều được giữ nguyên trong mẫu số `48` và trong `rejected_samples.jsonl` để không làm đẹp số liệu.
2. **Chưa fine-tune thử trên SFT/DPO:** Lab dừng ở khâu dựng environment, verifier, và đóng gói dataset chuẩn TRL (`messages` và `prompt/chosen/rejected`); chưa chạy huấn luyện LoRA/DPO thực tế trên GPU.
3. **Độ lớn bài toán còn gọn:** Environment cố định `3` kho × `2` SKU × `3` đơn/seed và kiểm chứng theo bước cố định (`<= 10` bước), chưa mở rộng sang bảng giá bậc thang hay nhiều lượt hủy/đặt lại đơn động.
4. **Công cụ hỗ trợ (AI Coding Assistant):** Toàn bộ mã nguồn environment, verifier, red-team và pipeline lọc dữ liệu được viết với sự hỗ trợ của AI coding assistant (Antigravity); toàn bộ logic chấm điểm, 8 ca red-team, và số liệu thống kê đều đã được tác giả kiểm chứng trực tiếp bằng `pytest`, replay 30 mẫu và chạy lại từ đầu.
