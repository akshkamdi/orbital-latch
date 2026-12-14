# Milestones 4 & 5 — 9-State EKF, Joseph Form, Van Loan & Chi-Square Gating

## 1. 9-State Continuous-Time Process Model (`navigation/ekf.py`)

State vector $\hat{\mathbf{x}} = [\boldsymbol{\rho},\; \dot{\boldsymbol{\rho}},\; \mathbf{a}_T]^T \in \mathbb{R}^9$:
- $\dot{\boldsymbol{\rho}} = \mathbf{v}$
- $\ddot{\boldsymbol{\rho}} = A_{21}^{\text{CW}}\boldsymbol{\rho} + A_{22}^{\text{CW}}\dot{\boldsymbol{\rho}} + \mathbf{a}_{\text{chaser}} - \mathbf{a}_T$ (note the **minus** sign on $\mathbf{a}_T$ because $\boldsymbol{\rho} = \mathbf{r}_c - \mathbf{r}_t$)
- **Singer / Gauss-Markov target acceleration model:**
  $$\dot{\mathbf{a}}_T = -\frac{1}{\tau}\mathbf{a}_T + \mathbf{w}_a, \qquad E[\mathbf{w}_a(t)\mathbf{w}_a^T(t')] = \frac{2\sigma_a^2}{\tau} I_3\,\delta(t - t')$$

Thus the $9\times 9$ continuous dynamics matrix $\mathbf{F}$ and input matrix $\mathbf{B}_9$ are:

$$
\mathbf{F} = \begin{bmatrix}
\mathbf{0}_3 & I_3 & \mathbf{0}_3 \\
A_{21}^{\text{CW}} & A_{22}^{\text{CW}} & -I_3 \\
\mathbf{0}_3 & \mathbf{0}_3 & -\frac{1}{\tau}I_3
\end{bmatrix}, \qquad
\mathbf{B}_9 = \begin{bmatrix} \mathbf{0}_3 \\ I_3 \\ \mathbf{0}_3 \end{bmatrix}
$$

## 2. Van Loan Discretization ($\mathbf{F}, \mathbf{Q}_c \to \mathbf{\Phi}_d, \mathbf{Q}_d$)

Instead of rough Euler approximations ($\mathbf{Q}_d \approx \mathbf{Q}_c \Delta t$), we form the $18\times 18$ block matrix:

$$
\mathcal{M} = \begin{bmatrix} -\mathbf{F} & \mathbf{Q}_c \\ \mathbf{0}_9 & \mathbf{F}^T \end{bmatrix} \Delta t, \qquad
e^{\mathcal{M}} = \begin{bmatrix} \star & \mathbf{\Phi}_d^{-1}\mathbf{Q}_d \\ \mathbf{0}_9 & \mathbf{\Phi}_d^T \end{bmatrix}
$$

So $\mathbf{\Phi}_d = (e^{\mathcal{M}}_{22})^T$ and $\mathbf{Q}_d = \mathbf{\Phi}_d (e^{\mathcal{M}}_{12})$ (symmetrized). Similarly, the discrete input matrix is $\mathbf{B}_d = \left(\int_0^{\Delta t} e^{\mathbf{F} s}\,ds\right)\mathbf{B}_9$.

## 3. Joseph-Form Covariance Update

The textbook update $\mathbf{P} = (I - \mathbf{K}\mathbf{H})\mathbf{P}^-$ can lose symmetry or positive-definiteness due to floating-point cancellation. The **Joseph form**:

$$
\boxed{\mathbf{P} = (I - \mathbf{K}\mathbf{H})\mathbf{P}^-(I - \mathbf{K}\mathbf{H})^T + \mathbf{K}\mathbf{R}\mathbf{K}^T}
$$

is a sum of two congruence-transformed PSD matrices, guaranteeing $\mathbf{P} = \mathbf{P}^T \succ 0$ across $10^5+$ steps (critical for embedded C++ / single-precision flight software).

## 4. Mahalanobis $\chi^2$ Outlier Gating & Consistency (`navigation/gating.py`)

Given innovation $\mathbf{y}_k = \mathbf{z}_k - h(\hat{\mathbf{x}}_k^-)$ (with azimuth wrapped to $(-\pi, \pi]$) and innovation covariance $\mathbf{S}_k = \mathbf{H}_k \mathbf{P}_k^- \mathbf{H}_k^T + \mathbf{R}_k$:

$$
d_k^2 = \mathbf{y}_k^T \mathbf{S}_k^{-1} \mathbf{y}_k \sim \chi^2(3)
$$

- **Gating:** Reject $\mathbf{z}_k$ if $d_k^2 > \gamma$ (e.g. $\gamma = 14.156$ for $99.73\%$ confidence with 3 DOF).
- **Filter consistency:**
  - **NIS** (Normalized Innovation Squared) $= d_k^2$ should average $\approx 3$.
  - **NEES** (Normalized Estimation Error Squared) $= (\mathbf{x}_k - \hat{\mathbf{x}}_k)^T \mathbf{P}_k^{-1} (\mathbf{x}_k - \hat{\mathbf{x}}_k)$ should average $\approx 9$.
