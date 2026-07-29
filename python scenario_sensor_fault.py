import numpy as np
import pandas as pd
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import cvxpy as cp
import matplotlib.pyplot as plt
import os
import time

# ==========================================
# 0. HÀM ĐỌC DỮ LIỆU TỪ FILE TXT
# ==========================================
def load_lead_vehicle_data(filepath, Ts):
    print(f"Đang tải dữ liệu từ: {filepath}")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Không tìm thấy file tại {filepath}")

    try:
        df = pd.read_csv(filepath, sep=r'\s+', header=None, usecols=[3, 11, 12])
        raw_time_ms = df.iloc[:, 0].values
        v_lead      = df.iloc[:, 1].values  # feet/s
        a_lead      = df.iloc[:, 2].values  # feet/s^2
        time_arr = (raw_time_ms - raw_time_ms[0]) / 1000.0
        sim_steps = len(time_arr)
        print(f"-> Tải thành công! Dữ liệu kéo dài {time_arr[-1]:.1f} giây ({sim_steps} bước).")
        return time_arr, v_lead, a_lead, sim_steps
    except Exception as e:
        raise ValueError(f"Lỗi khi đọc file: {e}")

# ==========================================
# 1. THIẾT LẬP HỆ THỐNG LOGIC MỜ (FUZZY) - FEET
# ==========================================
def setup_fuzzy_systems():
    # ==========================================
    # SYSTEM 1 & 3 (TINH CHỈNH DẢI HẸP - FEET)
    # ==========================================
    dd1 = ctrl.Antecedent(np.arange(0, 3.5, 0.1), 'delta_d')
    dv1 = ctrl.Antecedent(np.arange(-3.5, 3.5, 0.1), 'delta_v')
    a1  = ctrl.Antecedent(np.arange(-10, 7, 0.1), 'a')

    alpha1 = ctrl.Consequent(np.arange(0, 1.01, 0.01), 'alpha1')
    beta   = ctrl.Consequent(np.arange(0, 1.01, 0.01), 'beta')

    # ===== Membership delta_d =====
    dd1['L'] = fuzz.trapmf(dd1.universe, [0, 0, 0, 1.64])
    dd1['M'] = fuzz.trimf(dd1.universe, [0.98, 1.64, 2.30])
    dd1['H'] = fuzz.trapmf(dd1.universe, [1.64, 3.28, 3.28, 3.28])

    # ===== Membership delta_v =====
    dv1['N'] = fuzz.trapmf(dv1.universe, [-3.28, -3.28, -3.28, 0])
    dv1['Z'] = fuzz.trimf(dv1.universe, [-1.31, 0, 1.31])
    dv1['P'] = fuzz.trapmf(dv1.universe, [0, 3.28, 3.28, 3.28])

    # ===== Membership acceleration =====
    a1['N'] = fuzz.trapmf(a1.universe, [-9.84, -9.84, -9.84, 0])
    a1['Z'] = fuzz.trimf(a1.universe, [-3.28, 0, 3.28])
    a1['P'] = fuzz.trapmf(a1.universe, [0, 6.56, 6.56, 6.56])

    # ===== Trọng số đầu ra =====
    alpha1['L'] = fuzz.trapmf(alpha1.universe, [0, 0, 0, 0.6])
    alpha1['M'] = fuzz.trimf(alpha1.universe, [0.15, 0.5, 0.85])
    alpha1['H'] = fuzz.trapmf(alpha1.universe, [0.4, 1, 1, 1])

    beta['L'] = fuzz.trapmf(beta.universe, [0, 0, 0, 0.6])
    beta['M'] = fuzz.trimf(beta.universe, [0.15, 0.5, 0.85])
    beta['H'] = fuzz.trapmf(beta.universe, [0.4, 1, 1, 1])

    # ==========================================
    # SYSTEM 2 (BÁM ĐUỔI DẢI RỘNG - FEET)
    # ==========================================
    dd2 = ctrl.Antecedent(np.arange(0, 660, 1), 'delta_d')
    dv2 = ctrl.Antecedent(np.arange(-66, 17, 0.5), 'delta_v')
    a2  = ctrl.Antecedent(np.arange(-10, 7, 0.1), 'a')

    alpha2 = ctrl.Consequent(np.arange(0, 1.01, 0.01), 'alpha2')

    # ===== Membership dd2 =====
    dd2['L'] = fuzz.trapmf(dd2.universe, [0, 0, 0, 262.5])
    dd2['M'] = fuzz.trimf(dd2.universe, [131.2, 328.1, 524.9])
    dd2['H'] = fuzz.trapmf(dd2.universe, [393.7, 656.2, 656.2, 656.2])

    # ===== Membership dv2 =====
    dv2['N'] = fuzz.trapmf(dv2.universe, [-65.62, -65.62, -65.62, -4.92])
    dv2['Z'] = fuzz.trimf(dv2.universe, [-6.56, 0, 6.56])
    dv2['P'] = fuzz.trapmf(dv2.universe, [-3.28, 16.40, 16.40, 16.40])

    # ===== Membership a2 =====
    a2['N'] = fuzz.trapmf(a2.universe, [-9.84, -9.84, -9.84, 0])
    a2['Z'] = fuzz.trimf(a2.universe, [-3.28, 0, 3.28])
    a2['P'] = fuzz.trapmf(a2.universe, [0, 6.56, 6.56, 6.56])

    # ===== alpha2 output =====
    alpha2['L'] = fuzz.trapmf(alpha2.universe, [0, 0, 0, 0.6])
    alpha2['M'] = fuzz.trimf(alpha2.universe, [0.15, 0.5, 0.85])
    alpha2['H'] = fuzz.trapmf(alpha2.universe, [0.4, 1, 1, 1])

    # ==============================
    # RULE BASE (Dựa theo Table 1)
    # ==============================
    dd_labels = ['L']*9 + ['M']*9 + ['H']*9
    dv_labels = (['Z']*3 + ['P']*3 + ['N']*3) * 3
    a_labels  = (['Z', 'P', 'N']) * 9

    a1_labels = ['H']*18 + ['L','M','L','L','M','L','L','M','L']
    a2_labels = ['M','M','M','M','H','M','H','H','H',
                 'M','M','M','L','M','L','H','H','H',
                 'M','M','L','L','L','L','M','M','M']
    b_labels  = ['M','H','L','M','H','M','H','H','M',
                 'M','M','L','M','H','L','H','H','M',
                 'M','M','L','L','M','L','M','H','L']

    rules13, rules2 = [], []
    for i in range(27):
        rules13.append(ctrl.Rule(
            dd1[dd_labels[i]] & dv1[dv_labels[i]] & a1[a_labels[i]],
            [alpha1[a1_labels[i]], beta[b_labels[i]]]
        ))
        rules2.append(ctrl.Rule(
            dd2[dd_labels[i]] & dv2[dv_labels[i]] & a2[a_labels[i]],
            alpha2[a2_labels[i]]
        ))

    sys13 = ctrl.ControlSystem(rules13)
    sys2  = ctrl.ControlSystem(rules2)

    return ctrl.ControlSystemSimulation(sys13), ctrl.ControlSystemSimulation(sys2)

# ==========================================
# 2. THIẾT LẬP MÔ HÌNH TOÁN HỌC & TỐI ƯU HÓA CVXPY
#    (Mô hình 3 trạng thái từ code 2 với time constant τ)
# ==========================================
Ts        = 0.1
t_gap     = 1.0
N_horizon = 10
tau       = 0.5

coeff_a = 1.0 - Ts / tau
coeff_u = Ts / tau

# Ma trận hệ thống mở rộng (3 trạng thái: delta_d, delta_v, a_real)
A_ext = np.array([
    [1.0, Ts, -t_gap * Ts],
    [0.0, 1.0,        -Ts],
    [0.0, 0.0,    coeff_a]
])
B_ext = np.array([[0.0], [0.0], [coeff_u]])
W_ext = np.array([[0.0], [Ts],  [0.0]])

# CVXPY parameters & variables
x_init_param = cp.Parameter(3)
w_pred_param = cp.Parameter(N_horizon)
alpha1_param = cp.Parameter(nonneg=True)
alpha2_param = cp.Parameter(nonneg=True)
beta_param   = cp.Parameter(nonneg=True)

x = cp.Variable((3, N_horizon + 1))
u = cp.Variable((1, N_horizon))

cost = 0
constraints = [x[:, 0] == x_init_param]
for k in range(N_horizon):
    cost += (alpha1_param * cp.square(x[0, k])
           + alpha2_param * cp.square(x[1, k])
           + beta_param   * cp.square(u[0, k]))
    constraints += [x[:, k+1] == A_ext @ x[:, k] + B_ext @ u[:, k]
                                + W_ext @ cp.reshape(w_pred_param[k], (1,))]
    constraints += [u[0, k] >= -30.0]
    constraints += [u[0, k] <=  20.0]
    constraints += [x[0, k+1] >= 0.0]

prob = cp.Problem(cp.Minimize(cost), constraints)

# ==========================================
# TRỌNG SỐ CHO MPC TRUYỀN THỐNG (BẰNG NHAU)
# ==========================================
TRAD_ALPHA1 = 1.0
TRAD_ALPHA2 = 1.0
TRAD_BETA   = 1.0

# ==========================================
# 3. KỊCH BẢN MẤT TÍN HIỆU (SCENARIO BETA – FACMPC)
#    Logic giữ nguyên từ code 1:
#      - Khi mất tín hiệu: phanh vừa đủ để v_ego -> 0, bỏ qua MPC
#      - Khi phục hồi: MPC tự tiếp quản
#    Áp dụng cho CẢ HAI luồng (FACMPC và MPC Truyền thống)
# ==========================================
fault_start_time = 20.0
fault_duration   = 7.0
fault_end_time   = fault_start_time + fault_duration

# ==========================================
# 4. ĐỌC DỮ LIỆU
# ==========================================
FILE_PATH = r"C:\Users\Admin\Desktop\trajectories-0750am-0805am.txt\lead_vehicle.txt"

time_arr, v_lead, a_lead, sim_steps = load_lead_vehicle_data(FILE_PATH, Ts)

# Xác định chỉ số bước tương ứng với khoảng mất tín hiệu
fault_start_k = np.searchsorted(time_arr, fault_start_time)
fault_end_k   = np.searchsorted(time_arr, fault_end_time)
v_last_known  = v_lead[fault_start_k - 1]
print(f"[Scenario Beta] Sensor fault t={fault_start_time:.0f}–{fault_end_time:.0f}s "
      f"| v_last_known={v_last_known:.2f} ft/s")

# ==========================================
# 5. KHỞI TẠO BIẾN MÔ PHỎNG
# ==========================================

# --- FACMPC ---
v_ego_fac    = np.zeros(sim_steps)
a_real_fac   = np.zeros(sim_steps)
u_cmd_fac    = np.zeros(sim_steps)
d_actual_fac = np.zeros(sim_steps)
d_safe_fac   = np.zeros(sim_steps)
hist_delta_d_fac = np.zeros(sim_steps)
hist_delta_v_fac = np.zeros(sim_steps)
fuel_proxy_fac   = 0.0
fuel_hist_fac    = np.zeros(sim_steps)
hist_a1   = np.zeros(sim_steps)
hist_a2   = np.zeros(sim_steps)
hist_beta = np.zeros(sim_steps)

# --- MPC Truyền thống ---
v_ego_trad    = np.zeros(sim_steps)
a_real_trad   = np.zeros(sim_steps)
u_cmd_trad    = np.zeros(sim_steps)
d_actual_trad = np.zeros(sim_steps)
d_safe_trad   = np.zeros(sim_steps)
hist_delta_d_trad = np.zeros(sim_steps)
hist_delta_v_trad = np.zeros(sim_steps)
fuel_proxy_trad   = 0.0
fuel_hist_trad    = np.zeros(sim_steps)

# --- Thời gian thực thi ---
time_fac  = np.zeros(sim_steps)
time_trad = np.zeros(sim_steps)

# --- Điều kiện ban đầu ---
v_ego_fac[0]    = v_ego_trad[0]    = v_lead[0]
d_safe_fac[0]   = d_safe_trad[0]   = 6.0 + v_lead[0] * t_gap
d_actual_fac[0] = d_actual_trad[0] = d_safe_fac[0]

fuzzy13, fuzzy2 = setup_fuzzy_systems()

print("Đang chạy mô phỏng so sánh FACMPC và MPC Truyền thống (Scenario Beta)...")
sim_start_time = time.time()

# ==========================================
# 6. VÒNG LẶP MÔ PHỎNG CHÍNH
# ==========================================
for k in range(sim_steps - 1):

    # Chuẩn bị chuỗi dự báo gia tốc xe trước
    w_pred_arr = a_lead[k : k + N_horizon]
    if len(w_pred_arr) < N_horizon:
        w_pred_arr = np.pad(w_pred_arr, (0, N_horizon - len(w_pred_arr)), 'edge')
    w_pred_param.value = w_pred_arr

    # Kiểm tra có đang trong vùng mất tín hiệu không
    in_fault = (fault_start_k <= k < fault_end_k)

    # ==========================================
    # LUỒNG 1: FACMPC
    # ==========================================
    _t0_fac = time.perf_counter()

    d_safe_fac[k]  = 6.0 + v_ego_fac[k] * t_gap
    delta_d_fac    = d_actual_fac[k] - d_safe_fac[k]
    delta_v_fac    = v_lead[k] - v_ego_fac[k]
    hist_delta_d_fac[k] = delta_d_fac
    hist_delta_v_fac[k] = delta_v_fac

    if in_fault:
        # ---- Xử lý mất tín hiệu (giữ nguyên logic code 1): phanh vừa đủ để dừng ----
        if v_ego_fac[k] > 0:
            opt_u_fac = max(-30.0, -v_ego_fac[k] / Ts)
        else:
            opt_u_fac = 0.0
        u_cmd_fac[k]    = opt_u_fac
        # Không cập nhật a_real qua mô hình tau — gán thẳng lệnh điều khiển
        a_real_fac[k+1] = opt_u_fac
        # Cập nhật trạng thái theo mô hình 3 trạng thái (dùng a_lead = 0 vì mất tín hiệu)
        x_curr = np.array([delta_d_fac, delta_v_fac, a_real_fac[k]])
        x_next = A_ext @ x_curr + B_ext.flatten() * opt_u_fac + W_ext.flatten() * 0.0
        delta_d_next_fac = x_next[0]
        delta_v_next_fac = x_next[1]
        # Không dùng trọng số fuzzy trong bước này — giữ lại giá trị trước
        hist_a1[k]   = hist_a1[k-1] if k > 0 else 0.5
        hist_a2[k]   = hist_a2[k-1] if k > 0 else 0.5
        hist_beta[k] = hist_beta[k-1] if k > 0 else 0.5
    else:
        # ---- Hoạt động bình thường: tính fuzzy weights rồi giải MPC ----
        fuzzy13.input['delta_d'] = np.clip(delta_d_fac,   0.0,   3.28)
        fuzzy13.input['delta_v'] = np.clip(delta_v_fac,  -3.28,  3.28)
        fuzzy13.input['a']       = np.clip(a_real_fac[k], -9.84, 6.56)
        fuzzy13.compute()

        fuzzy2.input['delta_d']  = np.clip(delta_d_fac,   0.0,  656.0)
        fuzzy2.input['delta_v']  = np.clip(delta_v_fac,  -65.62, 16.4)
        fuzzy2.input['a']        = np.clip(a_real_fac[k], -9.84, 6.56)
        fuzzy2.compute()

        hist_a1[k]   = fuzzy13.output['alpha1']
        hist_beta[k] = fuzzy13.output['beta']
        hist_a2[k]   = fuzzy2.output['alpha2']

        x_init_param.value = np.array([delta_d_fac, delta_v_fac, a_real_fac[k]])
        alpha1_param.value = float(hist_a1[k])
        alpha2_param.value = float(hist_a2[k])
        beta_param.value   = float(hist_beta[k])

        try:
            prob.solve(solver=cp.OSQP, warm_start=True)
            opt_u_fac = (float(u[0, 0].value)
                         if prob.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]
                         else -9.84)
        except:
            opt_u_fac = -9.84

        u_cmd_fac[k]    = opt_u_fac
        a_real_fac[k+1] = coeff_a * a_real_fac[k] + coeff_u * opt_u_fac
        delta_d_next_fac = delta_d_fac + Ts * delta_v_fac - t_gap * Ts * a_real_fac[k]
        delta_v_next_fac = delta_v_fac - Ts * a_real_fac[k] + Ts * a_lead[k]

    v_ego_fac[k+1]    = max(0.0, v_lead[k+1] - delta_v_next_fac)
    d_safe_fac[k+1]   = 6.0 + v_ego_fac[k+1] * t_gap
    d_actual_fac[k+1] = delta_d_next_fac + d_safe_fac[k+1]

    if a_real_fac[k] > 0:
        fuel_proxy_fac += a_real_fac[k] * Ts
    fuel_hist_fac[k+1] = fuel_proxy_fac

    time_fac[k] = time.perf_counter() - _t0_fac

    # ==========================================
    # LUỒNG 2: MPC TRUYỀN THỐNG
    # ==========================================
    _t0_trad = time.perf_counter()

    d_safe_trad[k]  = 6.0 + v_ego_trad[k] * t_gap
    delta_d_trad    = d_actual_trad[k] - d_safe_trad[k]
    delta_v_trad    = v_lead[k] - v_ego_trad[k]
    hist_delta_d_trad[k] = delta_d_trad
    hist_delta_v_trad[k] = delta_v_trad

    if in_fault:
        # ---- Xử lý mất tín hiệu (cùng logic với FACMPC): phanh vừa đủ để dừng ----
        if v_ego_trad[k] > 0:
            opt_u_trad = max(-30.0, -v_ego_trad[k] / Ts)
        else:
            opt_u_trad = 0.0
        u_cmd_trad[k]    = opt_u_trad
        a_real_trad[k+1] = opt_u_trad
        x_curr_t = np.array([delta_d_trad, delta_v_trad, a_real_trad[k]])
        x_next_t = A_ext @ x_curr_t + B_ext.flatten() * opt_u_trad + W_ext.flatten() * 0.0
        delta_d_next_trad = x_next_t[0]
        delta_v_next_trad = x_next_t[1]
    else:
        # ---- Hoạt động bình thường: trọng số cố định ----
        x_init_param.value = np.array([delta_d_trad, delta_v_trad, a_real_trad[k]])
        alpha1_param.value = TRAD_ALPHA1
        alpha2_param.value = TRAD_ALPHA2
        beta_param.value   = TRAD_BETA

        try:
            prob.solve(solver=cp.OSQP, warm_start=True)
            opt_u_trad = (float(u[0, 0].value)
                          if prob.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]
                          else -9.84)
        except:
            opt_u_trad = -9.84

        u_cmd_trad[k]    = opt_u_trad
        a_real_trad[k+1] = coeff_a * a_real_trad[k] + coeff_u * opt_u_trad
        delta_d_next_trad = delta_d_trad + Ts * delta_v_trad - t_gap * Ts * a_real_trad[k]
        delta_v_next_trad = delta_v_trad - Ts * a_real_trad[k] + Ts * a_lead[k]

    v_ego_trad[k+1]    = max(0.0, v_lead[k+1] - delta_v_next_trad)
    d_safe_trad[k+1]   = 6.0 + v_ego_trad[k+1] * t_gap
    d_actual_trad[k+1] = delta_d_next_trad + d_safe_trad[k+1]

    if a_real_trad[k] > 0:
        fuel_proxy_trad += a_real_trad[k] * Ts
    fuel_hist_trad[k+1] = fuel_proxy_trad

    time_trad[k] = time.perf_counter() - _t0_trad

    if (k % max(1, sim_steps // 10) == 0) and k > 0:
        print(f"Tiến độ: {int(k / sim_steps * 100)}%")

print(f"Mô phỏng hoàn tất sau {time.time() - sim_start_time:.2f} giây! Đang vẽ biểu đồ...")

# Điền giá trị bước cuối
hist_delta_d_fac[-1]  = d_actual_fac[-1]  - (6.0 + v_ego_fac[-1]  * t_gap)
hist_delta_v_fac[-1]  = v_lead[-1] - v_ego_fac[-1]
hist_delta_d_trad[-1] = d_actual_trad[-1] - (6.0 + v_ego_trad[-1] * t_gap)
hist_delta_v_trad[-1] = v_lead[-1] - v_ego_trad[-1]

# ==========================================
# 7. VẼ BIỂU ĐỒ SO SÁNH (6 SUBPLOT)
# ==========================================
plt.figure(figsize=(15, 22))
plt.style.use('bmh')

# 1. Khoảng cách
plt.subplot(6, 1, 1)
plt.plot(time_arr, d_safe_fac, label=r'Khoảng cách an toàn ($d_{safe}$)',
         color='crimson', linestyle='--', linewidth=1.5)
plt.plot(time_arr, d_actual_fac,  label='FACMPC – Khoảng cách thực',
         color='dodgerblue', linewidth=2)
plt.plot(time_arr, d_actual_trad, label='MPC Truyền thống – Khoảng cách thực',
         color='darkorange', linewidth=2, linestyle='-.')
plt.ylabel('Khoảng cách [ft]')
plt.title(f'Scenario Beta: Mất tín hiệu t={fault_start_time:.0f}–{fault_end_time:.0f}s  |  '
          f'So sánh FACMPC vs MPC Truyền thống (τ={tau}s)')
plt.legend(loc='upper right')

# 2. Vận tốc
plt.subplot(6, 1, 2)
plt.plot(time_arr, v_lead,      label='Vận tốc xe trước',
         color='black', linestyle=':')
plt.plot(time_arr, v_ego_fac,   label='FACMPC – Vận tốc Ego',
         color='green', linewidth=2)
plt.plot(time_arr, v_ego_trad,  label='MPC Truyền thống – Vận tốc Ego',
         color='darkorange', linewidth=2, linestyle='-.')
plt.ylabel('Vận tốc [ft/s]')
plt.legend(loc='upper right')

# 3. Trọng số Fuzzy
ax1 = plt.subplot(6, 1, 3)
ax1.plot(time_arr[:-1], hist_a1[:-1],   label=r'FACMPC $\alpha_1$ (an toàn)',  color='red')
ax1.plot(time_arr[:-1], hist_beta[:-1], label=r'FACMPC $\beta$ (êm ái)',       color='purple')
ax1.axhline(1.0, color='black', linestyle='--', label='Trọng số MPC Truyền thống (=1.0)')
ax1.set_ylabel(r'Trọng số ($\alpha_1$, $\beta$)')
ax1.legend(loc='upper left')

ax2 = ax1.twinx()
ax2.plot(time_arr[:-1], hist_a2[:-1], label=r'FACMPC $\alpha_2$ (bám tốc)', color='blue')
ax2.set_ylabel(r'Trọng số $\alpha_2$', color='blue')
ax2.legend(loc='upper right')

# 4. Gia tốc
plt.subplot(6, 1, 4)
plt.plot(time_arr[:-1], a_lead[:-1], label='Gia tốc xe trước',
         color='grey', linestyle=':', alpha=0.6)
plt.plot(time_arr, a_real_fac,  label='FACMPC – Gia tốc thực',
         color='dodgerblue', linewidth=2)
plt.plot(time_arr, a_real_trad, label='MPC Truyền thống – Gia tốc thực',
         color='darkorange', linewidth=2, linestyle='-.')
plt.axhline(0, color='k', linewidth=0.5)
plt.ylabel('Gia tốc [ft/s²]')
plt.ylim([-35.0, 25.0])
plt.legend(loc='upper right')

# 5. Tiêu thụ nhiên liệu
plt.subplot(6, 1, 5)
plt.plot(time_arr, fuel_hist_fac,  label='FACMPC – Nhiên liệu tích lũy',
         color='green', linewidth=2)
plt.plot(time_arr, fuel_hist_trad, label='MPC Truyền thống – Nhiên liệu',
         color='darkorange', linewidth=2, linestyle='-.')
plt.ylabel('Chỉ số nhiên liệu')
plt.legend(loc='upper left')

# 6. Thời gian thực thi
ax_time = plt.subplot(6, 1, 6)
time_fac_ms  = time_fac[:-1]  * 1000.0
time_trad_ms = time_trad[:-1] * 1000.0

ax_time.plot(time_arr[:-1], time_fac_ms,
             label=f'FACMPC  (TB: {time_fac_ms.mean():.2f} ms)',
             color='dodgerblue', linewidth=1.2, alpha=0.8)
ax_time.plot(time_arr[:-1], time_trad_ms,
             label=f'MPC Truyền thống  (TB: {time_trad_ms.mean():.2f} ms)',
             color='darkorange', linewidth=1.2, alpha=0.8, linestyle='-.')

window = min(50, len(time_fac_ms) // 10)
if window > 1:
    ma_fac  = np.convolve(time_fac_ms,  np.ones(window)/window, mode='valid')
    ma_trad = np.convolve(time_trad_ms, np.ones(window)/window, mode='valid')
    t_ma    = time_arr[window//2 : window//2 + len(ma_fac)]
    ax_time.plot(t_ma, ma_fac,  color='blue', linewidth=2.0, linestyle='--', label='FACMPC (MA)')
    ax_time.plot(t_ma, ma_trad, color='red',  linewidth=2.0, linestyle='--', label='MPC Trad (MA)')

ax_time.set_ylabel('Thời gian / bước [ms]')
ax_time.set_xlabel('Thời gian mô phỏng (giây)')
ax_time.set_title('Thời gian thực thi mỗi bước tính toán')
ax_time.legend(loc='upper right')
ax_time.set_ylim(bottom=0)

plt.tight_layout()

# Vùng tô xám + đường đỏ cho khoảng mất tín hiệu (áp dụng toàn bộ subplot)
for ax in plt.gcf().get_axes():
    ax.axvspan(fault_start_time, fault_end_time, alpha=0.12, color='gray')
    ax.axvline(fault_start_time, color='red', linestyle=':', linewidth=1.2)
    ax.axvline(fault_end_time,   color='red', linestyle=':', linewidth=1.2)

plt.show()

# ==========================================
# 8. BẢNG SO SÁNH CHỈ SỐ ĐÁNH GIÁ (METRICS)
# ==========================================
def calculate_metrics(hist_delta_d, hist_delta_v, a_real, fuel):
    return {
        'mean_dd':   np.mean(hist_delta_d),
        'mae_dd':    np.mean(np.abs(hist_delta_d)),
        'rmse_dd':   np.sqrt(np.mean(hist_delta_d**2)),
        'mean_dv':   np.mean(hist_delta_v),
        'mae_dv':    np.mean(np.abs(hist_delta_v)),
        'rmse_dv':   np.sqrt(np.mean(hist_delta_v**2)),
        'var_acc':   np.var(a_real),
        'mean_jerk': np.mean(np.abs(np.diff(a_real) / Ts)),
        'rmse_jerk': np.sqrt(np.mean((np.diff(a_real) / Ts)**2)),
        'fuel':      fuel[-1]
    }

m_fac  = calculate_metrics(hist_delta_d_fac,  hist_delta_v_fac,  a_real_fac,  fuel_hist_fac)
m_trad = calculate_metrics(hist_delta_d_trad, hist_delta_v_trad, a_real_trad, fuel_hist_trad)

t_f = time_fac[:-1]  * 1000.0  # ms
t_t = time_trad[:-1] * 1000.0  # ms

print("\n" + "="*62)
print(f"{'BẢNG SO SÁNH – Scenario Beta (Sensor Fault)':^62}")
print("="*62)
print(f"{'Chỉ số (Metric)':<26} | {'FACMPC':<13} | {'MPC Truyền thống'}")
print("-" * 62)

print("1. An toàn (Safety – Δd)")
print(f"  {'Mean (ft)':<24} | {m_fac['mean_dd']:<13.4f} | {m_trad['mean_dd']:.4f}")
print(f"  {'MAE (ft)':<24} | {m_fac['mae_dd']:<13.4f} | {m_trad['mae_dd']:.4f}")
print(f"  {'RMSE (ft)':<24} | {m_fac['rmse_dd']:<13.4f} | {m_trad['rmse_dd']:.4f}")
print("-" * 62)

print("2. Bám Tốc Độ (Tracking – Δv)")
print(f"  {'Mean (ft/s)':<24} | {m_fac['mean_dv']:<13.4f} | {m_trad['mean_dv']:.4f}")
print(f"  {'MAE (ft/s)':<24} | {m_fac['mae_dv']:<13.4f} | {m_trad['mae_dv']:.4f}")
print(f"  {'RMSE (ft/s)':<24} | {m_fac['rmse_dv']:<13.4f} | {m_trad['rmse_dv']:.4f}")
print("-" * 62)

print("3. Êm ái & Nhiên liệu")
print(f"  {'Variance Acc (ft²/s⁴)':<24} | {m_fac['var_acc']:<13.4f} | {m_trad['var_acc']:.4f}")
print(f"  {'Mean |Jerk| (ft/s³)':<24} | {m_fac['mean_jerk']:<13.4f} | {m_trad['mean_jerk']:.4f}")
print(f"  {'RMSE Jerk (ft/s³)':<24} | {m_fac['rmse_jerk']:<13.4f} | {m_trad['rmse_jerk']:.4f}")
print(f"  {'Fuel Proxy':<24} | {m_fac['fuel']:<13.4f} | {m_trad['fuel']:.4f}")
print("-" * 62)

print("4. Thời gian thực thi")
print(f"  {'Mean (ms/step)':<24} | {t_f.mean():<13.3f} | {t_t.mean():.3f}")
print(f"  {'Std  (ms/step)':<24} | {t_f.std():<13.3f} | {t_t.std():.3f}")
print(f"  {'Min  (ms/step)':<24} | {t_f.min():<13.3f} | {t_t.min():.3f}")
print(f"  {'Max  (ms/step)':<24} | {t_f.max():<13.3f} | {t_t.max():.3f}")
print(f"  {'Tổng (giây)':<24} | {t_f.sum()/1000:<13.3f} | {t_t.sum()/1000:.3f}")
overhead = ((t_f.mean() - t_t.mean()) / t_t.mean() * 100) if t_t.mean() > 0 else 0
print(f"  {'Overhead FACMPC (%)':<24} | {overhead:<13.1f} | {'(chuẩn)'}")
print("=" * 62)