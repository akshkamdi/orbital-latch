# Milestone 3 — Spherical LIDAR Sensor & Analytical Measurement Jacobian

## 1. Line-of-Sight Measurement Model (`sensors/lidar.py`)

The LIDAR is mounted on the **chaser** and observes the **target**. Since our state position $\boldsymbol{\rho} = [x, y, z]^T$ is the chaser's position relative to the target in LVLH, the line-of-sight vector from chaser to target is:

$$
\boldsymbol{\ell} = -\boldsymbol{\rho} = \begin{bmatrix} \ell_x \\ \ell_y \\ \ell_z \end{bmatrix} = \begin{bmatrix} -x \\ -y \\ -z \end{bmatrix}
$$

The sensor measures range, azimuth, and elevation $\mathbf{z} = h(\boldsymbol{\rho}) = [r,\; \theta_{\text{az}},\; \phi_{\text{el}}]^T$:

$$
r = \sqrt{\ell_x^2 + \ell_y^2 + \ell_z^2}, \qquad
\theta_{\text{az}} = \operatorname{atan2}(\ell_y, \ell_x), \qquad
\phi_{\text{el}} = \operatorname{atan2}(\ell_z, r_{xy}), \qquad
r_{xy} = \sqrt{\ell_x^2 + \ell_y^2}
$$

### Range-Dependent Noise & Glint
- **Range std:** $\sigma_r(r) = \sigma_{r0} + k_r r$ (fixed electronics jitter + scale-factor error).
- **Angular std (glint):** $\sigma_\theta(r) = \sqrt{\sigma_{\theta 0}^2 + (\sigma_{\text{glint}} / r)^2}$. At long range, angular noise is dominated by detector pixel resolution $\sigma_{\theta 0}$; at close range ($r < 10\text{ m}$), target surface glint / finite target geometry causes lateral jitter $\sigma_{\text{glint}}/r$ to grow.
- **Solar-Glare Dropouts:** Simulated with Bernoulli (or burst) probability $p_{\text{drop}}$, returning `None` (no measurement update on that tick; the EKF coasts on its dynamics prediction).
- **Outliers / Glint Spikes:** Simulated with probability $p_{\text{out}}$, adding a large bias that Milestone 5's Mahalanobis $\chi^2$ gate must reject.

---

## 2. Analytical Measurement Jacobian $\mathbf{H}_k$ (`navigation/jacobians.py`)

Using the chain rule $\frac{\partial h}{\partial \boldsymbol{\rho}} = \frac{\partial h}{\partial \boldsymbol{\ell}} \frac{\partial \boldsymbol{\ell}}{\partial \boldsymbol{\rho}} = -\frac{\partial h}{\partial \boldsymbol{\ell}}$:

1. **Range row:**
   $$\frac{\partial r}{\partial \boldsymbol{\rho}} = \left[\frac{x}{r},\; \frac{y}{r},\; \frac{z}{r}\right]$$

2. **Azimuth row** (using $\frac{d}{du}\arctan(u) = \frac{1}{1+u^2}$):
   $$\frac{\partial \theta_{\text{az}}}{\partial \boldsymbol{\rho}} = \left[-\frac{y}{r_{xy}^2},\; \frac{x}{r_{xy}^2},\; 0\right]$$

3. **Elevation row** (using $\phi_{\text{el}} = \arctan(\ell_z / r_{xy})$):
   $$\frac{\partial \phi_{\text{el}}}{\partial \boldsymbol{\rho}} = \left[\frac{x z}{r^2 r_{xy}},\; \frac{y z}{r^2 r_{xy}},\; -\frac{r_{xy}}{r^2}\right]$$

The full $3 \times 9$ Jacobian for state $\hat{\mathbf{x}} = [\boldsymbol{\rho}, \dot{\boldsymbol{\rho}}, \mathbf{a}_T]^T$ is:

$$
\boxed{\mathbf{H}_k = \begin{bmatrix} \frac{\partial h}{\partial \boldsymbol{\rho}} & \mathbf{0}_{3\times 3} & \mathbf{0}_{3\times 3} \end{bmatrix}}
$$

**Singularity guard:** when $r_{xy} \to 0$ (target directly above/below along $\pm z$), we clamp $r_{xy} \ge \epsilon$ so the Jacobian never produces `NaN` or `Inf`.
