# FACMPC vs MPC Truyền Thống — Adaptive Cruise Control

Dự án mô phỏng và so sánh hai bộ điều khiển **FACMPC** (Fuzzy Adaptive Cost MPC) và **MPC Truyền Thống** cho bài toán bám xe (Adaptive Cruise Control - ACC), sử dụng dữ liệu quỹ đạo xe thực tế.

---

## Cấu trúc dự án

```
├── scenario_normal.py       # Kịch bản thường (tín hiệu liên tục)
├── scenario_sensor_fault.py # Kịch bản mất tín hiệu cảm biến
├── lead_vehicle.txt         # File dữ liệu xe trước (do người dùng cung cấp)
└── README.md
```

---

## Yêu cầu môi trường

```bash
pip install numpy pandas scikit-fuzzy cvxpy matplotlib
```

| Thư viện | Vai trò |
|---|---|
| `numpy` | Tính toán ma trận, mảng số |
| `pandas` | Đọc dữ liệu từ file `.txt` |
| `scikit-fuzzy` | Xây dựng hệ thống logic mờ |
| `cvxpy` + `osqp` | Giải bài toán tối ưu MPC |
| `matplotlib` | Vẽ biểu đồ so sánh |

---

## Dữ liệu đầu vào

File `lead_vehicle.txt` là dữ liệu quỹ đạo xe thực tế (NGSIM hoặc tương tự), định dạng phân cách bằng khoảng trắng. Chương trình đọc 3 cột:

- **Cột 3** (index 3): Thời gian (milliseconds)
- **Cột 11** (index 11): Vận tốc xe trước `v_lead` (feet/s)
- **Cột 12** (index 12): Gia tốc xe trước `a_lead` (feet/s²)

Cập nhật đường dẫn file trong mã nguồn trước khi chạy:

```python
FILE_PATH = r"đường\dẫn\tới\lead_vehicle.txt"
```

---

## Mô tả các file

---

### `scenario_normal.py` — Kịch bản thường

**Mục đích:** Mô phỏng và so sánh FACMPC với MPC Truyền Thống trong điều kiện vận hành bình thường — tín hiệu cảm biến liên tục, không có nhiễu loạn đặc biệt.

**Tham số chính:**

| Tham số | Giá trị | Ý nghĩa |
|---|---|---|
| `Ts` | 0.1 s | Chu kỳ lấy mẫu |
| `t_gap` | 1.0 s | Thời gian giãn cách mục tiêu |
| `N_horizon` | 10 bước | Độ dài chân trời dự báo MPC |
| `tau` | 1.0 s | Hằng số thời gian động cơ |

**Luồng xử lý:**
1. Đọc dữ liệu xe trước từ file `.txt`
2. Khởi tạo hệ thống logic mờ (3 hệ: System 1&3 dải hẹp, System 2 dải rộng)
3. Thiết lập bài toán tối ưu CVXPY (3 trạng thái: Δd, Δv, a)
4. Chạy vòng lặp mô phỏng song song FACMPC và MPC Truyền thống
5. Vẽ 6 biểu đồ: khoảng cách, vận tốc, trọng số fuzzy, gia tốc, nhiên liệu, thời gian tính
6. In bảng so sánh metrics

**Đầu ra:**
- 6 biểu đồ so sánh trực quan
- Bảng metrics: MAE/RMSE khoảng cách, MAE/RMSE vận tốc, jerk, nhiên liệu, thời gian thực thi

---

### `scenario_sensor_fault.py` — Kịch bản mất tín hiệu

**Mục đích:** Đánh giá khả năng phản ứng của FACMPC và MPC Truyền Thống khi cảm biến xe trước bị mất tín hiệu trong một khoảng thời gian nhất định.

**Tham số chính:**

| Tham số | Giá trị | Ý nghĩa |
|---|---|---|
| `Ts` | 0.1 s | Chu kỳ lấy mẫu |
| `t_gap` | 1.0 s | Thời gian giãn cách mục tiêu |
| `N_horizon` | 10 bước | Độ dài chân trời dự báo |
| `tau` | 0.5 s | Hằng số thời gian động cơ (nhanh hơn kịch bản thường) |
| `fault_start_time` | 20.0 s | Thời điểm bắt đầu mất tín hiệu |
| `fault_duration` | 7.0 s | Thời gian mất tín hiệu |

**Chiến lược xử lý mất tín hiệu:**

Khi `fault_start_time ≤ t < fault_end_time`, cả hai bộ điều khiển chuyển sang chế độ an toàn — bỏ qua MPC và thực hiện phanh điều chỉnh để giảm vận tốc về 0:

```
u = max(-30.0, -v_ego / Ts)
```

Khi tín hiệu phục hồi (`t ≥ fault_end_time`), MPC tự tiếp quản lại bình thường.

**Đầu ra:**
- 6 biểu đồ (giống kịch bản thường) với **vùng tô xám** và **đường đỏ** đánh dấu khoảng mất tín hiệu
- Bảng metrics đánh giá toàn bộ hành trình bao gồm cả giai đoạn fault

---

## Kiến trúc bộ điều khiển FACMPC

```
          ┌─────────────┐     trọng số (α1, α2, β)     ┌─────────┐
Δd, Δv ──►│ Fuzzy Logic  ├─────────────────────────────►│   MPC   ├──► u*
  a   ──►│ (3 hệ thống) │                               │ (CVXPY) │
          └─────────────┘                               └─────────┘
```

- **α₁** (an toàn): trọng số sai lệch khoảng cách Δd
- **α₂** (bám tốc): trọng số sai lệch vận tốc Δv  
- **β** (êm ái): trọng số tín hiệu điều khiển u

Các trọng số thay đổi liên tục theo tình huống giao thông, khác với MPC Truyền Thống có trọng số cố định `α1 = α2 = β = 1.0`.

---

## Chạy chương trình

```bash
# Kịch bản thường
python scenario_normal.py

# Kịch bản mất tín hiệu
python scenario_sensor_fault.py
```

---

## Kết quả đánh giá

Hai file xuất ra bảng so sánh 4 nhóm chỉ số:

| Nhóm | Chỉ số |
|---|---|
| An toàn (Δd) | Mean, MAE, RMSE khoảng cách lệch |
| Bám tốc (Δv) | Mean, MAE, RMSE vận tốc lệch |
| Êm ái & Nhiên liệu | Variance gia tốc, Mean/RMSE Jerk, Fuel Proxy |
| Thời gian thực thi | Mean, Std, Min, Max, Tổng (ms/step), Overhead FACMPC |
