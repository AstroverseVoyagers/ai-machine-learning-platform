# Humanoid AI Robot Project Guidelines

## Python Environment
- Always execute Python, pip, pytest, and 3D simulation scripts using the direct `.venv` executable path—never rely on global Python or `source activate` (subshells do not persist state).
  - **Windows (PowerShell / CMD):** `.venv\Scripts\python.exe` and `.venv\Scripts\pip.exe`
  - **macOS / Linux:** `.venv/bin/python` and `.venv/bin/pip`
- Target Python version: **Python 3.10 or 3.11** (for MuJoCo / Gymnasium / Box2D wheel compatibility).
- Install packages strictly into `.venv` via `requirements.txt`:
  - Windows: `.venv\Scripts\python.exe -m pip install -r requirements.txt`
  - macOS / Linux: `.venv/bin/python -m pip install -r requirements.txt`

## Existing Robot & 3D Workspace
- **Custom 3D model files (`.urdf`, `.xml`/MJCF, `.usd`, `.sdf`, `.stl`/`.obj`):** None present yet in this workspace. Do not invent or overwrite robot model files.
- **3D simulation engine:** MuJoCo via `gymnasium[mujoco]` (currently using `Humanoid-v5` as the trainable 3D physics proxy for the target **Humanoid-82** blueprint: 82 joints, 78 electric actuators, 60 rigid structural links). Optional Box2D support for `LunarLander-v3` and `BipedalWalker-v3`.
- **Main Python entry-point scripts:**
  - `real_world_env.py` — Sim-to-Real Gymnasium/MuJoCo wrapper (`SimToRealHumanoidEnv`: domain randomization, sensor noise, action latency, push disturbances, torque smoothness & energy penalties, 3-stage curriculum) and `train_sim2real(...)` runner.
  - `train_humanoid_80dof.py` — Background PPO trainer exporting `training_progress.json` every checkpoint for `humanoid.html`.
  - `train_background.py` — General background RL trainer (`LunarLander-v3`, `BipedalWalker-v3`, `Humanoid-v5`, optional `myoLegWalk-v0`).
- **Web & Notebook files:**
  - `index.html` / `rl_sandbox.html` — Interactive browser RL Sandbox (6 crafts, 5 worlds, reward shaping & hover hack demo).
  - `humanoid.html` — Humanoid-82 detailed interactive blueprint & live training progress dashboard (reads `training_progress.json`).
  - `lunar_lander_reward_shaping.ipynb` — Phone-friendly Colab guide (`LunarLander-v3` → custom crafts & MuJoCo robots).
  - `train_humanoid.yml` — GitHub Actions workflow template (`.github/workflows/train_humanoid.yml`) for automated scheduled training.
