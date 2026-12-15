import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor


m = 2.5          # Mass (kg)
g = 9.81         # Gravity (m/s^2)
L = 0.25         # Arm length (m)
Ixx, Iyy, Izz = 0.022, 0.022, 0.040  # Moments of inertia (kg*m^2)
k_t = 1.5e-5     # Thrust coefficient
k_d = 2.5e-7     # Drag/yaw torque coefficient
dt = 0.01        # Time step (100 Hz)
T_total = 12.0   # Total simulation time (s)
steps = int(T_total / dt)

def quad_dynamics(state, motor_rpms, health_factors):
    """6-DOF simplified attitude + altitude dynamics"""
    z, vz, phi, theta, psi, p, q, r = state
    T = k_t * (motor_rpms ** 2) * health_factors

    F_total = np.sum(T)
    tau_phi = L * (T[1] - T[3])          # Roll torque
    tau_theta = L * (T[2] - T[0])        # Pitch torque
    tau_psi = (k_d / k_t) * (T[0] - T[1] + T[2] - T[3]) # Yaw torque

    
    az = (F_total * np.cos(phi) * np.cos(theta)) / m - g
    dp = (tau_phi + (Iyy - Izz) * q * r) / Ixx
    dq = (tau_theta + (Izz - Ixx) * p * r) / Iyy
    dr = (tau_psi + (Ixx - Iyy) * p * q) / Izz

   
    vz_new = vz + az * dt
    z_new = max(0.0, z + vz_new * dt)
    p_new, q_new, r_new = p + dp * dt, q + dq * dt, r + dr * dt
    phi_new = phi + p_new * dt
    theta_new = theta + q_new * dt
    psi_new = psi + r_new * dt
    return np.array([z_new, vz_new, phi_new, theta_new, psi_new, p_new, q_new, r_new])

def pid_controller(state, target_z, health_est):
    z, vz, phi, theta, psi, p, q, r = state
    thrust_req = m * (g + 4.0 * (target_z - z) - 2.5 * vz)
    u_phi = 0.8 * (0.0 - phi) - 0.15 * p
    u_theta = 0.8 * (0.0 - theta) - 0.15 * q
    u_psi = 0.4 * (0.0 - psi) - 0.1 * r

    
    T_base = thrust_req / 4.0
    T_des = np.array([T_base - u_theta + u_psi,T_base + u_phi - u_psi,T_base + u_theta + u_psi,T_base - u_phi - u_psi ])
   
    T_comp = np.clip(T_des / np.clip(health_est, 0.4, 1.0), 0.1, 15.0)
    return np.sqrt(T_comp / k_t)

X_train, y_train = [], []
for _ in range(400):
    h_sim = np.ones(4)
    fault_idx = np.random.randint(0, 4)
    h_sim[fault_idx] = np.random.uniform(0.5, 1.0)
    s_real = np.array([5.0, 0, 0, 0, 0, 0, 0, 0])
    s_twin = s_real.copy()
    rpms = pid_controller(s_real, 5.0, np.ones(4))
    s_real = quad_dynamics(s_real, rpms, h_sim)
    s_twin = quad_dynamics(s_twin, rpms, np.ones(4))
    residual = (s_real - s_twin)[[1, 5, 6, 7]] 
    X_train.append(residual)
    y_train.append(h_sim)

ai_estimator = MLPRegressor(hidden_layer_sizes=(32, 32), max_iter=500, random_state=42)
ai_estimator.fit(X_train, y_train)

def run_sim(use_ai=True):
    s_real = np.array([5.0, 0, 0, 0, 0, 0, 0, 0])
    s_twin = s_real.copy()
    history = []
    health_est = np.ones(4)
    target_z = 5.0

    for step in range(steps):
        t = step * dt
        true_health = np.array([1.0, 1.0, 0.60, 1.0]) if t >= 5.0 else np.ones(4)

        rpms = pid_controller(s_real, target_z, health_est if use_ai else np.ones(4))
        s_real_next = quad_dynamics(s_real, rpms, true_health)
        s_twin_next = quad_dynamics(s_real, rpms, np.ones(4))

        residual = (s_real_next - s_twin_next)[[1, 5, 6, 7]]
        if use_ai and t >= 5.0:
            pred = ai_estimator.predict([residual])[0]
            health_est = 0.85 * health_est + 0.15 * np.clip(pred, 0.5, 1.0)
            if np.min(health_est) < 0.85:
                target_z = max(0.0, target_z - 0.8 * dt) 

        s_real = s_real_next
        history.append([t, s_real[0], np.degrees(s_real[2]), np.degrees(s_real[3]), np.linalg.norm(residual)])
    return np.array(history)

hist_no_ai = run_sim(use_ai=False)
hist_ai = run_sim(use_ai=True)


fig, axs = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
axs[0].plot(hist_no_ai[:, 0], hist_no_ai[:, 2], 'r--', label='Roll without AI (Unstable)')
axs[0].plot(hist_ai[:, 0], hist_ai[:, 2], 'b-', label='Roll with Digital Twin + AI')
axs[0].axvline(5.0, color='k', linestyle=':', label='Motor 3 Fault (40% Loss)')
axs[0].set_ylabel('Roll Angle (deg)')
axs[0].legend(); axs[0].grid(True)

axs[1].plot(hist_ai[:, 0], hist_ai[:, 4], 'g-', label='Digital Twin State Residual Norm')
axs[1].axvline(5.0, color='k', linestyle=':')
axs[1].set_ylabel('Twin Residual')
axs[1].legend(); axs[1].grid(True)

axs[2].plot(hist_no_ai[:, 0], hist_no_ai[:, 1], 'r--', label='Altitude without AI (Crash)')
axs[2].plot(hist_ai[:, 0], hist_ai[:, 1], 'b-', label='Controlled Emergency Landing (AI)')
axs[2].axvline(5.0, color='k', linestyle=':')
axs[2].set_ylabel('Altitude (m)'); axs[2].set_xlabel('Time (s)')
axs[2].legend(); axs[2].grid(True)

plt.tight_layout()
plt.savefig('isl_digital_twin_results.png', dpi=300)
plt.show()
