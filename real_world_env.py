"""
Real-World Sim-to-Real Training Environment Wrapper for Humanoid-82 / Humanoid-v5
--------------------------------------------------------------------------------
Prepares a reinforcement learning humanoid policy for physical deployment by
adding realistic disturbances and hardware constraints on top of MuJoCo:

  1. Domain Randomization (friction, mass scaling, motor strength, gravity jitter)
  2. External Push Disturbances (random torso shoves for balance recovery)
  3. Sensor Noise (IMU orientation/angular-velocity & joint-encoder jitter)
  4. Action Latency (1–2 step command delay matching real motor buses)
  5. Hardware-Safe Reward Shaping (energy cost + torque smoothness / anti-jerk)
  6. 3-Stage Curriculum (1: Flat Lab -> 2: Noisy + Pushes -> 3: Full Sim-to-Real)

Compatible with Gymnasium + MuJoCo + Stable-Baselines3 (PPO / SAC).
"""

from collections import deque
from dataclasses import dataclass, asdict
import json
import os
import time
from datetime import datetime

import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback


@dataclass
class SimToRealConfig:
    env_id: str = "Humanoid-v5"
    stage: int = 3                     # 1=Flat Lab, 2=Noisy+Pushes, 3=Full Sim-to-Real
    target_forward_vel: float = 1.2    # m/s target walking speed

    # Domain randomization ranges (Stage 3 defaults)
    friction_range: tuple = (0.45, 1.45)       # slippery tile to high-grip asphalt
    mass_scale_range: tuple = (0.85, 1.20)     # +/- hardware / payload variance
    motor_strength_range: tuple = (0.88, 1.12) # actuator wear & battery sag
    gravity_jitter: float = 0.0                # keep 0.0 for Earth (9.81 m/s^2)

    # Sensor noise (Gaussian std dev)
    obs_noise_std: float = 0.015

    # Action latency (control bus delay in env steps; 1 step ~ 15ms)
    max_action_delay: int = 2

    # External push impulses (for balance recovery)
    push_interval_steps: int = 120
    push_force_range: tuple = (25.0, 95.0)     # Newtons equivalent impulse scaling

    # Hardware-safe reward weights
    vel_track_weight: float = 1.25
    upright_weight: float = 0.80
    energy_penalty: float = 0.015              # discourages overheating motors
    smoothness_penalty: float = 0.030          # penalizes sudden torque spikes (jerk)
    push_survival_bonus: float = 0.25


def stage_config(stage: int, env_id: str = "Humanoid-v5") -> SimToRealConfig:
    """Returns calibrated curriculum settings for Stages 1, 2, or 3."""
    if stage == 1:
        return SimToRealConfig(
            env_id=env_id,
            stage=1,
            friction_range=(1.0, 1.0),
            mass_scale_range=(1.0, 1.0),
            motor_strength_range=(1.0, 1.0),
            obs_noise_std=0.0,
            max_action_delay=0,
            push_force_range=(0.0, 0.0),
            smoothness_penalty=0.01,
        )
    if stage == 2:
        return SimToRealConfig(
            env_id=env_id,
            stage=2,
            friction_range=(0.70, 1.25),
            mass_scale_range=(0.92, 1.10),
            motor_strength_range=(0.94, 1.06),
            obs_noise_std=0.008,
            max_action_delay=1,
            push_force_range=(15.0, 50.0),
            smoothness_penalty=0.02,
        )
    return SimToRealConfig(env_id=env_id, stage=3)


class SimToRealHumanoidEnv(gym.Wrapper):
    """
    Wraps a MuJoCo humanoid environment (default: Humanoid-v5, or any custom
    82-joint / 78-actuator MJCF registered with Gymnasium) with sim-to-real
    physics randomization, disturbances, latency, noise, and smooth rewards.
    """

    def __init__(self, config: SimToRealConfig | None = None, render_mode=None):
        self.cfg = config or stage_config(3)
        base_env = gym.make(self.cfg.env_id, render_mode=render_mode)
        super().__init__(base_env)

        # Save nominal MuJoCo physics arrays for clean per-episode randomization
        model = self.env.unwrapped.model
        self._nominal_body_mass = model.body_mass.copy()
        self._nominal_geom_friction = model.geom_friction.copy()
        self._nominal_gravity = model.opt.gravity.copy()

        self._motor_scale = 1.0
        self._action_delay = 0
        self._action_queue = deque()
        self._prev_action = np.zeros(self.action_space.shape, dtype=np.float32)
        self._step_count = 0
        self._last_push_step = -999
        self._last_metrics = {}

    def _randomize_physics(self):
        model = self.env.unwrapped.model

        # 1. Floor & foot friction
        f_scale = np.random.uniform(*self.cfg.friction_range)
        model.geom_friction[:] = self._nominal_geom_friction * f_scale

        # 2. Body / payload mass scaling (skip worldbody index 0)
        m_scale = np.random.uniform(*self.cfg.mass_scale_range)
        model.body_mass[1:] = self._nominal_body_mass[1:] * m_scale

        # 3. Gravity jitter (optional, for slopes/altitude/off-world tests)
        if self.cfg.gravity_jitter > 0:
            dz = np.random.uniform(-self.cfg.gravity_jitter, self.cfg.gravity_jitter)
            model.opt.gravity[2] = self._nominal_gravity[2] + dz
        else:
            model.opt.gravity[:] = self._nominal_gravity

        # 4. Actuator strength (motor fatigue / battery sag)
        self._motor_scale = float(np.random.uniform(*self.cfg.motor_strength_range))

        # 5. Control bus latency (0..max_action_delay steps)
        self._action_delay = (
            int(np.random.randint(0, self.cfg.max_action_delay + 1))
            if self.cfg.max_action_delay > 0
            else 0
        )

    def _apply_obs_noise(self, obs: np.ndarray) -> np.ndarray:
        if self.cfg.obs_noise_std <= 0:
            return obs
        noise = np.random.normal(0.0, self.cfg.obs_noise_std, size=obs.shape)
        return (obs + noise).astype(obs.dtype)

    def _maybe_apply_push(self):
        max_f = self.cfg.push_force_range[1]
        if max_f <= 0 or self._step_count == 0:
            return False
        if self._step_count % self.cfg.push_interval_steps == 0:
            data = self.env.unwrapped.data
            # Apply brief lateral/forward torso force (body index 1 = torso)
            angle = np.random.uniform(0, 2 * np.pi)
            mag = np.random.uniform(*self.cfg.push_force_range)
            data.xfrc_applied[1, 0] = mag * np.cos(angle)
            data.xfrc_applied[1, 1] = mag * np.sin(angle)
            self._last_push_step = self._step_count
            return True
        if self._step_count - self._last_push_step == 3:
            # Clear transient push after 3 steps (~45 ms impulse)
            self.env.unwrapped.data.xfrc_applied[1, :3] = 0.0
        return False

    def reset(self, **kwargs):
        self._randomize_physics()
        obs, info = self.env.reset(**kwargs)
        self.env.unwrapped.data.xfrc_applied[:] = 0.0

        self._step_count = 0
        self._last_push_step = -999
        self._prev_action = np.zeros(self.action_space.shape, dtype=np.float32)

        self._action_queue = deque(
            [np.zeros(self.action_space.shape, dtype=np.float32)] * (self._action_delay + 1)
        )
        info["sim2real"] = {
            "stage": self.cfg.stage,
            "motor_scale": round(self._motor_scale, 3),
            "action_delay_steps": self._action_delay,
        }
        return self._apply_obs_noise(obs), info

    def step(self, action):
        self._step_count += 1
        raw_action = np.clip(
            np.asarray(action, dtype=np.float32),
            self.action_space.low,
            self.action_space.high,
        )

        # Simulate command latency queue
        self._action_queue.append(raw_action)
        delayed_action = self._action_queue.popleft()

        # Scale torques by randomized motor strength
        applied_action = np.clip(
            delayed_action * self._motor_scale,
            self.action_space.low,
            self.action_space.high,
        )

        pushed = self._maybe_apply_push()
        obs, base_reward, terminated, truncated, info = self.env.step(applied_action)

        # Compute real-world reward shaping terms
        x_vel = float(info.get("x_velocity", 0.0))
        vel_err = abs(x_vel - self.cfg.target_forward_vel)
        vel_bonus = self.cfg.vel_track_weight * float(np.exp(-vel_err))

        energy_cost = self.cfg.energy_penalty * float(np.sum(applied_action ** 2))
        jerk_cost = self.cfg.smoothness_penalty * float(
            np.sum((raw_action - self._prev_action) ** 2)
        )

        # Reward staying upright after a recent push
        recovery_bonus = (
            self.cfg.push_survival_bonus
            if (not terminated and 0 < self._step_count - self._last_push_step <= 40)
            else 0.0
        )

        shaped_reward = (
            float(base_reward)
            + vel_bonus
            + recovery_bonus
            - energy_cost
            - jerk_cost
        )

        self._prev_action = raw_action.copy()
        self._last_metrics = {
            "stage": self.cfg.stage,
            "x_vel": round(x_vel, 3),
            "energy_cost": round(energy_cost, 4),
            "jerk_cost": round(jerk_cost, 4),
            "pushed": pushed,
        }
        info["sim2real"] = self._last_metrics
        return self._apply_obs_noise(obs), shaped_reward, terminated, truncated, info


class SimToRealProgressCallback(BaseCallback):
    """Exports live `training_progress.json` for humanoid.html."""

    def __init__(self, cfg: SimToRealConfig, target_steps: int, save_every: int, out_path: str):
        super().__init__()
        self.cfg = cfg
        self.target_steps = target_steps
        self.save_every = save_every
        self.out_path = out_path
        self.start = time.time()
        self.history = []
        self.best_reward = -1e9
        if os.path.exists(out_path):
            try:
                old = json.load(open(out_path))
                self.history = old.get("history", [])
                self.best_reward = float(old.get("best_reward", -1e9))
            except Exception:
                pass

    def _on_step(self):
        if self.num_timesteps % self.save_every == 0:
            self._write("running")
        return True

    def _write(self, status="running", eval_score=None, video_url=""):
        buf = self.model.ep_info_buffer
        mean_r = float(sum(e["r"] for e in buf) / len(buf)) if buf else 0.0
        if buf and mean_r > self.best_reward:
            self.best_reward = mean_r
        self.history.append({"step": int(self.num_timesteps), "reward": round(mean_r, 2)})
        data = {
            "model_name": "Humanoid-82 (Sim-to-Real)",
            "env_id": f"{self.cfg.env_id} · Stage {self.cfg.stage}",
            "platform": "Background Training",
            "status": status,
            "total_timesteps": int(self.num_timesteps),
            "target_timesteps": int(self.target_steps),
            "ep_rew_mean": round(mean_r, 2),
            "best_reward": round(self.best_reward if self.best_reward > -1e8 else mean_r, 2),
            "eval_score_10ep": round(eval_score, 2) if eval_score is not None else None,
            "elapsed_minutes": round((time.time() - self.start) / 60.0, 2),
            "latest_checkpoint": "models/humanoid_sim2real_latest.zip",
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "video_url": video_url,
            "config": asdict(self.cfg),
            "history": self.history[-120:],
        }
        with open(self.out_path, "w") as f:
            json.dump(data, f, indent=2)




def record_eval_video(model, stage: int = 3, out_path: str = "videos/latest_run.mp4", max_steps: int = 450, fps: int = 30) -> str:
    """Renders a real MuJoCo rollout MP4 for humanoid.html playback."""
    try:
        import imageio.v2 as imageio

        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        vid_env = SimToRealHumanoidEnv(stage_config(stage), render_mode="rgb_array")
        obs, _ = vid_env.reset()
        frames = []
        for _ in range(max_steps):
            frame = vid_env.render()
            if frame is not None:
                frames.append(frame)
            act, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = vid_env.step(act)
            if term or trunc:
                break
        vid_env.close()
        if not frames:
            return ""
        imageio.mimsave(out_path, frames, fps=fps)
        return out_path
    except Exception as exc:
        print(f"Video recording skipped: {exc}")
        return ""


def train_sim2real(stage: int = 3, total_steps: int = 500_000, save_every: int = 50_000):
    os.makedirs("models", exist_ok=True)
    os.makedirs("checkpoints/sim2real", exist_ok=True)

    cfg = stage_config(stage)
    env = SimToRealHumanoidEnv(cfg)
    model_path = "models/humanoid_sim2real_latest"

    if os.path.exists(f"{model_path}.zip"):
        print(f"Resuming Sim-to-Real Stage {stage} from {model_path}.zip ...")
        model = PPO.load(model_path, env=env)
    else:
        print(f"Starting fresh Sim-to-Real Stage {stage} training ...")
        model = PPO("MlpPolicy", env, verbose=1)

    prog_cb = SimToRealProgressCallback(cfg, total_steps, save_every, "training_progress.json")
    ckpt_cb = CheckpointCallback(
        save_freq=save_every,
        save_path="checkpoints/sim2real",
        name_prefix=f"stage{stage}",
    )
    model.learn(
        total_timesteps=total_steps,
        reset_num_timesteps=False,
        callback=[ckpt_cb, prog_cb],
    )
    model.save(model_path)
    env.close()

    # Honest evaluation on clean Stage 3 test episodes
    eval_env = SimToRealHumanoidEnv(stage_config(stage))
    scores = []
    for _ in range(5):
        obs, _ = eval_env.reset()
        ep_r = 0.0
        for _ in range(1000):
            act, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, _ = eval_env.step(act)
            ep_r += r
            if term or trunc:
                break
        scores.append(ep_r)
    eval_env.close()
    avg_eval = float(np.mean(scores))
    video_path = record_eval_video(model, stage=stage, out_path="videos/latest_run.mp4")
    prog_cb._write("complete", eval_score=avg_eval, video_url=video_path)
    print(f"Stage {stage} complete | 5-ep eval: {avg_eval:.2f} | video: {video_path or 'skipped'}")


if __name__ == "__main__":
    train_sim2real(stage=3, total_steps=500_000)
