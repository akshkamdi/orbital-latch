# Orbital Latch

**Orbital Latch** is a closed-loop spacecraft rendezvous and docking simulator. It models an autonomous **SpaceX Crew Dragon** chaser approaching and latching onto the **International Space Station (ISS)** International Docking Adapter (IDA-2) in Low Earth Orbit (~400 km).

---

## Aim of the Project

Most hobby orbital sims either fake the trajectory with splines or skip the navigation/actuator reality. The aim of **Orbital Latch** is to build a physically honest, end-to-end **Guidance, Navigation, and Control (GNC)** testbed from the ground up:

1. **Real Orbital & Rigid-Body Physics:** Nonlinear two-body + $J_2$ gravity (RK4), Tsiolkovsky propellant burn, coupled 6-DOF quaternion attitude dynamics, gravity-gradient torque, and Center-of-Mass (CoM) offset parasitic torques.
2. **Realistic Hardware & Sensors:** 400 Hz **PWPF** discrete thruster modulation (20 ms Minimum Impulse Bit + 15 ms valve lag), 100 Hz **Strapdown IMU** (ARW/VRW + Gauss-Markov bias drift), and multi-sensor handover (**Far GPS** → **Mid LIDAR** → **Close VBS**, gated by a 30° sensor FoV and sun-glare blackouts).
3. **Flight-Software Parity:** A zero-heap **C++17 / Eigen** port (`-DEIGEN_NO_MALLOC`) running the 15-state **MEKF**, quaternion PD + Reaction Wheel controller, and PWPF modulator in a live **Processor-in-the-Loop (PIL)** loop.
4. **3D Visualizer:** A Three.js WebGL dashboard (`http://127.0.0.1:8050/`) driven directly by the physics quaternion and discrete thruster valve states.

---

## How Well Does It Actually Work?

Every metric below was measured directly from the test and validation suites:

- **Automated Tests (`pytest`):** `19 / 19` passing (`0` skipped), covering orbital energy conservation, 15-state MEKF bias convergence, 30° FoV-dropout recovery, 45° slew convergence, hard collision/latch gates, and live C++ PIL parity.
- **6-DOF Monte Carlo (100 dispersed cases, LQR + MEKF15 + PWPF):**
  - **Docking Success:** `100 / 100` (`100.0%`), `0` collisions, `0` hard contacts
  - **Terminal Accuracy:** `50% CEP = 2.42 cm`, `95% containment = 4.09 cm` (inside the 5.0 cm IDA latch ring)
  - **Mean Fuel ($\Delta v$):** `3.100 m/s` | **Mean Attitude Error:** `1.542°`
- **3-Way Guidance Benchmark (30 cases each):**
  - **LQR:** `100.0%` (`CEP50 = 2.66 cm`)
  - **Sliding Mode (SMC):** `100.0%` (`CEP50 = 0.37 cm`)
  - **Hablani Glide-Slope:** `100.0%` (`CEP50 = 1.25 cm`)
- **15-State MEKF Consistency:** `95.4%` of accepted innovations fall inside 95% $\chi^2$ bounds (`Mean NIS = 2.949` for 3-DOF, `5.994` for 6-DOF), rejecting `46` injected outliers while converging gyro bias error (`146.6 → 8.5 µrad/s`) and accel bias error (`0.869 → 0.057 mm/s²`).
- **C++17 Zero-Heap PIL Performance (`27,890` cycles):**
  - Bit-exact match against Python (`max_rho_err = 4.44e-16`, `max_q_err = 2.22e-16`)
  - **Flight Cycle Time:** `26.60 µs` mean (`2.30 ms` worst-case vs. `10.0 ms` 100 Hz deadline), `1.42×` faster wall-clock than pure Python.

---

## Known Cons & Limitations (Honest Assessment)

1. **Slow First Web Load:** Because the simulator integrates 400 Hz PWPF thruster sub-steps and 6-DOF attitude in Python, the first uncached `POST /api/simulate` request from the browser takes **~30 seconds** (subsequent requests hit `_SIM_CACHE` in `~0.04 s`).
2. **Rigid-Body Assumption:** Crew Dragon and the ISS are modeled as rigid bodies—there is no propellant slosh, no flexible solar-array structural modes, and no close-range RCS exhaust plume impingement on the ISS.
3. **Prescribed Target Motion:** The ISS docking port uses a prescribed kinematic tumble (`TargetMotionModel`) rather than full coupled 6-DOF target rigid-body dynamics.
4. **Simplified Environment:** Orbital perturbations include two-body + $J_2$ oblateness, but omit atmospheric drag (relevant at 400 km over multi-orbit spans) and solar radiation pressure.
5. **Desktop IPC Only:** The C++17 PIL server (`cpp/build/pil_server.exe`) runs over local binary stdin/stdout pipes on Windows/Linux; it has not yet been flashed onto physical embedded hardware (STM32/ESP32 over UART).

---

## Project Structure

```text
rpo/                 # Core Python GNC & physics package
  config.py          # Mission, vehicle, sensor, PWPF, MEKF & attitude settings
  physics.py         # RK4 orbital + 6-DOF rigid-body dynamics & LVLH transforms
  actuators.py       # 400 Hz 3-axis PWPF modulator, 20 ms MIB & 15 ms valve lag
  attitude.py        # Scalar-first quaternions, RW controller & momentum dumping
  imu.py             # 100 Hz strapdown gyro + accelerometer (ARW/VRW + bias)
  sensors.py         # 30° FoV lock, sun-glare blackout & GPS/LIDAR/VBS handover
  navigation.py      # 9-state EKF & 15-state error-state MEKF
  guidance.py        # LQR, Sliding Mode (SMC) & Hablani Glide-Slope autopilots
  sim.py             # Closed-loop engine, collision/latch gates & PIL runner
  pil_bridge.py      # Binary IPC bridge to C++17 pil_server
  api.py             # Local web server & JSON API (127.0.0.1:8050)
cpp/                 # Zero-heap C++17 / Eigen flight port & PIL server
frontend/            # Three.js 3D visualizer + COAS & telemetry HUD
scripts/             # Golden-vector generator & Monte Carlo validation suite
tests/               # 19-test pytest verification suite
docs/assets/         # Validation plots (CEP, MEKF NIS, PIL latency)
```

---

## Quick Start

```powershell
# 1. Run all 19 Python tests
.\.venv\Scripts\python.exe -m pytest tests/test_rpo.py -v -p no:cacheprovider

# 2. Build & run C++17 zero-heap golden-vector tests
g++ -std=c++17 -O2 -Wall -Wextra -DEIGEN_NO_MALLOC -Icpp/include -Icpp/third_party cpp/test/test_pil_golden_v2.cpp -o cpp/build/test_pil_golden_v2.exe
.\cpp\build\test_pil_golden_v2.exe cpp/test/golden_vectors_v2

# 3. Launch the 3D WebGL visualizer (http://127.0.0.1:8050/)
.\.venv\Scripts\python.exe -m rpo.api
```
