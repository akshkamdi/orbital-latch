# Milestone 2 — Closed-Loop Architecture, Actuator Lag & Tumbling Port

## 1. Thruster Valve Lag (`guidance/actuator.py`)

Real reaction control thrusters do not produce commanded acceleration instantaneously. Valve opening, manifold fill, and chamber pressure buildup introduce a first-order lag with time constant $\tau$ (typically 20–50 ms):

$$
\tau \dot{\mathbf{a}}(t) + \mathbf{a}(t) = \mathbf{a}_{\text{cmd}}(t)
$$

Because guidance commands are held constant over each 100 Hz physics step $\Delta t = 0.01\text{ s}$ (Zero-Order Hold), we can integrate this linear ODE **exactly**:

$$
\boxed{\mathbf{a}_{k+1} = \alpha\,\mathbf{a}_k + (1 - \alpha)\,\mathbf{a}_{\text{cmd},k}, \qquad \alpha = e^{-\Delta t / \tau}}
$$

Using the exact discrete exponential avoids Euler stability limits when $\tau$ is small ($\tau \approx \Delta t$). After the lag, we enforce the structural/propulsion acceleration limit $\|\mathbf{a}\| \le a_{\max}$ (and convert to thrust $\mathbf{T} = m\,\mathbf{a}$ for the spacecraft truth plant).

---

## 2. Tumbling Target & Docking Port Kinematics (`physics/target_motion.py`)

In our 3-DOF simulation, the target's center of mass follows its ECI orbit (optionally perturbed by a small unknown residual acceleration $\mathbf{a}_T$ in LVLH — e.g. differential drag or unmodeled thruster leak).

The docking port is offset from the target CoM by $\mathbf{p}_{\text{body}}$ and rotates at constant angular velocity $\boldsymbol{\omega}_T$ in LVLH. Using **Rodrigues' rotation formula** for angle $\theta = \|\boldsymbol{\omega}_T\| t$ about unit axis $\hat{\mathbf{u}} = \boldsymbol{\omega}_T / \|\boldsymbol{\omega}_T\|$:

$$
\mathbf{p}_{\text{port}}(t) = \mathbf{p}_{\text{body}}\cos\theta + (\hat{\mathbf{u}}\times\mathbf{p}_{\text{body}})\sin\theta + \hat{\mathbf{u}}(\hat{\mathbf{u}}\cdot\mathbf{p}_{\text{body}})(1-\cos\theta)
$$

Its velocity in LVLH is simply:

$$
\boxed{\mathbf{v}_{\text{port}}(t) = \boldsymbol{\omega}_T \times \mathbf{p}_{\text{port}}(t)}
$$

For soft docking, the chaser must drive $\boldsymbol{\rho} \to \mathbf{p}_{\text{port}}(t)$ and $\dot{\boldsymbol{\rho}} \to \mathbf{v}_{\text{port}}(t)$.

---

## 3. Multi-Rate Integer Tick Scheduling (`sensors/scheduler.py`)

Flight software never checks `t % dt_sensor == 0` with floats, because `0.05 * 3 = 0.15000000000000002` misses ticks. Instead, we run an integer master tick $k = 0, 1, 2, \dots$ at $100\text{ Hz}$ ($\Delta t = 0.01\text{ s}$):
- Every tick ($k$): truth RK4 step, actuator update, EKF predict.
- Every $N_s = 5$ ticks ($20\text{ Hz}$): LIDAR measurement + $\chi^2$ gate + EKF update.
- Every $N_g$ ticks (e.g. $N_g = 1$ or $5$): guidance law recomputation (ZOH in between).
