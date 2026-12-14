# Milestone 6 — Guidance & Control Laws (LQR, Sliding Mode, Glide-Slope)

All three guidance laws operate on the EKF state estimate $\hat{\mathbf{x}} = [\hat{\boldsymbol{\rho}}, \hat{\dot{\boldsymbol{\rho}}}, \hat{\mathbf{a}}_T]^T$ and track the (possibly moving) docking port $(\mathbf{p}_{\text{port}}, \mathbf{v}_{\text{port}})$ with errors:

$$
\mathbf{e}_p = \hat{\boldsymbol{\rho}} - \mathbf{p}_{\text{port}}, \qquad
\mathbf{e}_v = \hat{\dot{\boldsymbol{\rho}}} - \mathbf{v}_{\text{port}}
$$

---

## 1. Discrete Linear Quadratic Regulator (`guidance/lqr.py`)

We discretize the 6-state CW model $(A, B)$ at the guidance period $\Delta t_g$ and minimize:

$$
J = \sum_{k=0}^{\infty} \left(\mathbf{e}_k^T Q \mathbf{e}_k + \mathbf{u}_k^T R \mathbf{u}_k\right)
$$

Solving the Discrete Algebraic Riccati Equation (DARE) gives the optimal gain $K = (R + B_d^T P B_d)^{-1} B_d^T P A_d$. Weights are chosen via **Bryson's Rule**: $Q_{ii} = 1/e_{i,\max}^2$, $R_{jj} = 1/u_{j,\max}^2$. We add feedforward $+\hat{\mathbf{a}}_T$ and CW port-equilibrium compensation so there is zero steady-state offset.

---

## 2. Sliding Mode Control with Boundary Layer (`guidance/sliding_mode.py`)

Define the sliding manifold:

$$
\mathbf{s} = \mathbf{e}_v + \Lambda \mathbf{e}_p, \qquad \Lambda = \lambda I_3 \succ 0
$$

Using Lyapunov function $V = \frac{1}{2}\mathbf{s}^T\mathbf{s}$, $\dot{V} = \mathbf{s}^T\dot{\mathbf{s}} < 0$ is guaranteed by cancelling the nominal CW + $\hat{\mathbf{a}}_T$ dynamics and adding a reaching term $-K_s \tanh(\mathbf{s} / \Phi_{\text{bl}})$. The smooth $\tanh$ boundary layer $\Phi_{\text{bl}}$ eliminates high-frequency thruster chattering while maintaining strong disturbance rejection.

---

## 3. Hablani Glide-Slope + Terminal PD (`guidance/glideslope.py`)

In spacecraft proximity operations, approach speed must shrink linearly with range to prevent overshoot and protect optical sensors:

$$
\mathbf{v}_{\text{des}} = -\left(a_{\text{gs}} r + v_{\text{min}}\right)\frac{\mathbf{e}_p}{r} + \mathbf{v}_{\text{port}}, \qquad r = \|\mathbf{e}_p\|
$$

Outside the terminal zone ($r > r_{\text{term}}$), the controller tracks $\mathbf{v}_{\text{des}}$ with CW + $\hat{\mathbf{a}}_T$ feedforward. Inside $r_{\text{term}}$, it transitions to a precision PD + feedforward law for soft capture.
