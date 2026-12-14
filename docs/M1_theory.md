# Milestone 1 — Orbital Relative Dynamics & RK4: First Principles

Read this before opening the code. Each section maps to a file in `rpo/physics/`.
Try to re-derive every boxed result on paper yourself — that is the real deliverable of this week.

---

## 1. The truth model: two-body motion with thrust and mass loss  → `orbital_dynamics.py`

### 1.1 Newton + gravity
A spacecraft of mass $m$ at ECI position $\mathbf r$ feels Earth's gravity (point mass) and its own thrust $\mathbf T$:

$$
\boxed{\ddot{\mathbf r} = -\frac{\mu}{r^3}\mathbf r + \frac{\mathbf T}{m}}\qquad \mu = GM_\oplus = 3.986004418\times10^{14}\ \text{m}^3/\text{s}^2
$$

As a first-order system (what every integrator needs): $\mathbf x = [\mathbf r,\mathbf v, m]^T \in \mathbb R^7$,
$\dot{\mathbf r} = \mathbf v$, $\dot{\mathbf v} = \text{(above)}$, $\dot m = \text{(below)}$.

### 1.2 Mass flow and the rocket equation
Thrust is momentum flux of exhaust: $T = \dot m_{\text{out}}\, v_e$, with effective exhaust velocity $v_e = I_{sp}\,g_0$. Hence

$$
\boxed{\dot m = -\frac{\|\mathbf T\|}{I_{sp}\,g_0}}
$$

In free space ($\mu=0$) with constant thrust along one axis: $\dot v = T/m = -v_e\,\dot m/m$. Integrate:

$$
\Delta v = v_e \ln\frac{m_0}{m_f}\quad\text{(Tsiolkovsky)}
$$

This is an **exact oracle**: our integrator must reproduce it to ~1e-8. (`test_m1_mass.py`)

### 1.3 Conserved quantities (our integrator's lie detector)
For unthrusted two-body motion:
- Specific energy $\varepsilon = \tfrac12 v^2 - \mu/r$ is constant (gravity is conservative).
- Specific angular momentum $\mathbf h = \mathbf r\times\mathbf v$ is constant (gravity is central → no torque).

### 1.4 The J2 perturbation (optional truth term)
Earth is oblate. The leading correction to the potential is

$$
U = \frac{\mu}{r}\Big[1 - J_2\Big(\frac{R_\oplus}{r}\Big)^2 \tfrac12(3\sin^2\phi - 1)\Big],\qquad \sin\phi = z/r
$$

Taking $\mathbf a = \nabla U$ gives (do this gradient yourself — it's good practice):

$$
\mathbf a_{J2} = -\frac{3}{2}\frac{J_2\mu R_\oplus^2}{r^5}
\begin{bmatrix} x(1-5z^2/r^2)\\ y(1-5z^2/r^2)\\ z(3-5z^2/r^2)\end{bmatrix}
$$

Physics consequences we **test**: J2 is still conservative ⇒ $\tfrac12v^2 - U$ conserved. It is axisymmetric about $\hat z$ ⇒ $h_z$ conserved, but it is **not** central ⇒ $\|\mathbf h\|$'s direction precesses (nodal regression). If your J2 code conserves energy and $h_z$ but not $\mathbf h$, it's right.

---

## 2. The LVLH (Hill / RSW) frame  → `frames.py`

### 2.1 Axes (centered on the target)
$$
\hat R = \frac{\mathbf r_t}{r_t},\qquad \hat H = \frac{\mathbf r_t\times\mathbf v_t}{\|\mathbf r_t\times\mathbf v_t\|},\qquad \hat S = \hat H\times\hat R
$$
x = radial out (R-bar), y = along-track (V-bar), z = orbit normal (H-bar). DCM ECI→LVLH: $C = [\hat R\ \hat S\ \hat H]^T$ (rows).

### 2.2 The frame rotates — transport theorem
The frame turns once per orbit about $\hat H$ with $\boldsymbol\omega = \mathbf h/r_t^2$ (true for any orbit; $=n\hat H$ for circular).
For any vector $\mathbf q$: $\left.\frac{d\mathbf q}{dt}\right|_{I} = \left.\frac{d\mathbf q}{dt}\right|_{L} + \boldsymbol\omega\times\mathbf q$. With $\mathbf q = \mathbf r_c - \mathbf r_t$:

$$
\boxed{\boldsymbol\rho = C(\mathbf r_c-\mathbf r_t),\qquad \dot{\boldsymbol\rho} = C\big[(\mathbf v_c - \mathbf v_t) - \boldsymbol\omega\times(\mathbf r_c - \mathbf r_t)\big]}
$$

**Sanity case** (`test_m1_frames.py`): a chaser on the *same* circular orbit but a few degrees ahead sits still in LVLH. Without the $\boldsymbol\omega\times$ term you'd compute $\|\dot{\boldsymbol\rho}\| = n\rho$ — about 1 m/s at 1 km, a huge "phantom" velocity.

---

## 3. Clohessy–Wiltshire equations from first principles  → `cw_dynamics.py`

### 3.1 Exact relative equation in the rotating frame
Differentiate twice using the transport theorem:

$$
\left.\ddot{\boldsymbol\rho}\right|_I = \ddot{\boldsymbol\rho} + 2\boldsymbol\omega\times\dot{\boldsymbol\rho} + \dot{\boldsymbol\omega}\times\boldsymbol\rho + \boldsymbol\omega\times(\boldsymbol\omega\times\boldsymbol\rho)
$$
(relative accel + Coriolis + Euler + centrifugal). The inertial relative acceleration is just the gravity difference plus thrust:
$\left.\ddot{\boldsymbol\rho}\right|_I = \mathbf g(\mathbf r_t+\boldsymbol\rho) - \mathbf g(\mathbf r_t) + \mathbf a$.

### 3.2 Linearize gravity (the only approximation #1)
Taylor-expand $\mathbf g(\mathbf r) = -\mu\mathbf r/r^3$ about $\mathbf r_t$: $\mathbf g(\mathbf r_t+\boldsymbol\rho) \approx \mathbf g(\mathbf r_t) + G\boldsymbol\rho$ with the **gravity-gradient tensor**

$$
G = \frac{\partial\mathbf g}{\partial\mathbf r} = \frac{\mu}{r_t^3}\left(3\hat R\hat R^T - I\right)\ \xrightarrow{\text{in LVLH}}\ n^2\,\text{diag}(2,-1,-1)
$$
(Derive it: $\partial(r^{-3}\mathbf r)/\partial\mathbf r = r^{-3}I - 3r^{-5}\mathbf r\mathbf r^T$.) The dropped term is $\mathcal O(\mu\rho^2/r^4)$, i.e. relative size $\rho/r_t$ — tiny at 100 m ($1.5\times10^{-5}$), noticeable at 50 km.

### 3.3 Circular target (approximation #2)
$\boldsymbol\omega = [0,0,n]^T$, $\dot{\boldsymbol\omega} = 0$, $\mu/r_t^3 = n^2$. Work out the cross products:
$\boldsymbol\omega\times\dot{\boldsymbol\rho} = n[-\dot y,\ \dot x,\ 0]^T$, $\ \boldsymbol\omega\times(\boldsymbol\omega\times\boldsymbol\rho) = -n^2[x,\ y,\ 0]^T$.
Solve for $\ddot{\boldsymbol\rho}$:

$$
\boxed{\begin{aligned}
\ddot x &= 3n^2x + 2n\dot y + a_x\\
\ddot y &= -2n\dot x + a_y\\
\ddot z &= -n^2z + a_z
\end{aligned}}
$$

Interpretation: $3n^2x$ = $2n^2x$ (gravity gradient) + $n^2x$ (centrifugal) → radial instability. $\pm2n$ terms = Coriolis → radial and along-track are **coupled**. $-n^2z$ → out-of-plane is a pure oscillator, decoupled.

State space $\mathbf s=[\boldsymbol\rho,\dot{\boldsymbol\rho}]$: $\dot{\mathbf s} = A\mathbf s + B\mathbf a$,
$$A=\begin{bmatrix}0&I\\ \text{diag}(3n^2,0,-n^2) & \begin{smallmatrix}0&2n&0\\-2n&0&0\\0&0&0\end{smallmatrix}\end{bmatrix},\quad B=\begin{bmatrix}0\\I\end{bmatrix}$$

### 3.4 Analytic solution — the State Transition Matrix
Because CW is linear and time-invariant, $\mathbf s(t) = \Phi(t)\mathbf s_0$ with $\Phi(t)=e^{At}$. Solving the ODEs (Laplace or undetermined coefficients; $s=\sin nt$, $c=\cos nt$):

$$
\begin{aligned}
x &= (4-3c)x_0 + \tfrac{s}{n}\dot x_0 + \tfrac{2}{n}(1-c)\dot y_0\\
y &= 6(s-nt)x_0 + y_0 - \tfrac{2}{n}(1-c)\dot x_0 + \tfrac{1}{n}(4s-3nt)\dot y_0\\
z &= c\,z_0 + \tfrac{s}{n}\dot z_0
\end{aligned}
$$
(velocities = time derivatives). Properties we test: $\Phi(0)=I$, $\Phi(t_1+t_2)=\Phi(t_2)\Phi(t_1)$.

### 3.5 Three motions every RPO engineer knows by heart
| Initial condition | Motion | Why |
|---|---|---|
| $x_0$, $\dot y_0 = -\tfrac32 n x_0$ | constant $x$, drift $\dot y = -\tfrac32 n x_0$ | a lower/higher **circular** orbit: higher ⇒ slower ⇒ falls **behind** |
| $x_0$, $\dot y_0 = -2nx_0$ | closed 2:1 ellipse, zero drift | kills the secular term $(6x_0 + 4\dot y_0/n)t$ — "safety ellipse" |
| $x_0$, $\dot y_0 = 0$ | cycloid, drift $-6nx_0$ on average | naive "match velocity" is wrong in a rotating frame |

Counter-intuitive lesson: to go **forward** (+y) you thrust **backward** first — you drop to a lower, faster orbit.

---

## 4. Runge–Kutta 4  → `integrators.py`

### 4.1 Algorithm
$$
\begin{aligned}
k_1&=f(t,x), & k_2&=f(t+\tfrac h2,\,x+\tfrac h2k_1),\\
k_3&=f(t+\tfrac h2,\,x+\tfrac h2k_2), & k_4&=f(t+h,\,x+hk_3),
\end{aligned}\qquad
x_{k+1}=x_k+\tfrac h6(k_1+2k_2+2k_3+k_4)
$$

### 4.2 Why "4th order"
Expand the true solution $x(t+h) = x + hf + \tfrac{h^2}{2}\dot f + \tfrac{h^3}{6}\ddot f + \tfrac{h^4}{24}f^{(3)} + \mathcal O(h^5)$. The weights $(1,2,2,1)/6$ and stage points $(0,\tfrac12,\tfrac12,1)$ are chosen so RK4's expansion matches through $h^4$ (for scalar linear $f=\lambda x$ you can check: RK4 gives exactly $1+z+z^2/2+z^3/6+z^4/24$, $z=\lambda h$ — the Taylor series of $e^{z}$ truncated).
- Local (one-step) error $\mathcal O(h^5)$; after $N=T/h$ steps, global error $\mathcal O(h^4)$.
- **Testable prediction:** halve $h$ ⇒ error ÷ 16. On a log–log plot of error vs $h$, slope = 4.

### 4.3 Two subtleties that bite real flight software
1. **Zero-order hold on control.** The thrust $u$ is held constant across all four stages. If a thruster switches *inside* a step, $f$ is discontinuous there, the Taylor argument breaks and accuracy drops to 1st order. Rule: change controls only at step boundaries (our scheduler will enforce this in M2).
2. **RK4 is not symplectic.** It doesn't preserve phase-space volume, so orbital energy drifts slowly and *secularly* (not randomly). We don't test "energy = constant"; we test "drift below 1e-9 over 10 orbits at our step size".

### 4.4 Step size sanity
For LEO, $n\approx1.13\times10^{-3}$ rad/s. Error per step scales like $(nh)^5$. At $h=0.01$ s, $(nh)^5 \sim 10^{-25}$ — far below double precision ($\sim10^{-16}$). So at 100 Hz the truth plant is **round-off limited**, not truncation limited; we choose 100 Hz for the controller/actuator dynamics, not for orbital accuracy.

---

## 5. Check questions (answer before Milestone 2)
1. Why is the radial coefficient $3n^2$ and not $2n^2$?
2. A chaser 1 km *below* the target (x₀ = −1000 m) in a circular orbit: which way does it drift, and how fast (m/s)?
3. If you forget the $\boldsymbol\omega\times\boldsymbol\rho$ term in the frame transform, what velocity error would you see for a chaser 500 m ahead on V-bar?
4. Why does RK4 at dt = 0.01 s conserve energy *worse* per orbit than you'd predict from $(nh)^4$? (Hint: count the floating-point operations.)
5. With J2 on, which component of $\mathbf h$ stays constant and why?
