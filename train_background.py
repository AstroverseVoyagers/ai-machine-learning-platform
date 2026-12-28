"""
Background RL Trainer with Auto-Checkpointing & Video Recording
Supports: LunarLander-v3, BipedalWalker-v3, Humanoid-v5, MyoSuite envs (e.g. myoLegWalk-v0)
Press Ctrl+C anytime — progress is saved automatically and resumes next run.
"""

import glob
import os
import sys
import time
import logging
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

# =========================
# 1. CHANGE THESE SETTINGS
# =========================
ENV_ID = "Humanoid-v5"        # Options: "LunarLander-v3", "BipedalWalker-v3", "Humanoid-v5", "myoLegWalk-v0"
TOTAL_STEPS = 2_000_000       # How many steps to run this session (resumes automatically!)
CHECKPOINT_EVERY = 50_000     # Save backup every N steps
RUN_NAME = ENV_ID.lower().replace("-", "_")

# Optional: switch to a custom reward mode for LunarLander-v3 ("none", "time_fee", "hover_hack", "fixed")
LUNAR_REWARD_MODE = "none"

MODEL_PATH = f"models/{RUN_NAME}_latest"
LOG_FILE = f"logs/{RUN_NAME}.log"
CKPT_DIR = f"checkpoints/{RUN_NAME}"
VIDEO_DIR = f"videos/{RUN_NAME}"

os.makedirs("models", exist_ok=True)
os.makedirs("logs", exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(VIDEO_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


class LunarRewardWrapper(gym.Wrapper):
    def __init__(self, env, mode="fixed"):
        super().__init__(env)
        self.mode = mode
        self.prev_dist = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.prev_dist = (obs[0] ** 2 + obs[1] ** 2) ** 0.5
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        x, y, vx, vy, angle = obs[0], obs[1], obs[2], obs[3], obs[4]
        if self.mode == "time_fee":
            reward -= 0.05
        elif self.mode == "hover_hack":
            if abs(angle) < 0.25 and abs(vx) < 0.30 and abs(vy) < 0.30:
                reward += 1.0
        elif self.mode == "fixed":
            dist = (x ** 2 + y ** 2) ** 0.5
            reward += (self.prev_dist - dist) * 10.0 - 0.05
            self.prev_dist = dist
        return obs, reward, terminated, truncated, info


def make_env(render_mode=None):
    env = gym.make(ENV_ID, render_mode=render_mode)
    if ENV_ID == "LunarLander-v3" and LUNAR_REWARD_MODE != "none":
        env = LunarRewardWrapper(env, mode=LUNAR_REWARD_MODE)
    return env


def record_clip(model, tag="latest"):
    try:
        env = RecordVideo(
            make_env(render_mode="rgb_array"),
            video_folder=VIDEO_DIR,
            name_prefix=f"{RUN_NAME}_{tag}",
        )
        obs, _ = env.reset()
        total_r = 0.0
        for _ in range(1000):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_r += reward
            if terminated or truncated:
                break
        env.close()
        clips = sorted(glob.glob(f"{VIDEO_DIR}/{RUN_NAME}_{tag}*.mp4"))
        log.info(f"Recorded clip: {clips[-1] if clips else 'none'} | Episode score: {total_r:.1f}")
    except Exception as e:
        log.warning(f"Video recording skipped: {e}")


def main():
    # Optional import so myosuite envs register automatically when installed
    if ENV_ID.startswith("myo"):
        import myosuite  # noqa: F401

    env = make_env()
    if os.path.exists(f"{MODEL_PATH}.zip"):
        log.info(f"Resuming training from {MODEL_PATH}.zip ...")
        model = PPO.load(MODEL_PATH, env=env)
    else:
        log.info(f"Starting fresh PPO training on {ENV_ID} ...")
        model = PPO("MlpPolicy", env, verbose=1)

    ckpt_cb = CheckpointCallback(
        save_freq=CHECKPOINT_EVERY,
        save_path=CKPT_DIR,
        name_prefix=RUN_NAME,
    )

    start = time.time()
    try:
        model.learn(
            total_timesteps=TOTAL_STEPS,
            reset_num_timesteps=False,
            callback=ckpt_cb,
        )
    except KeyboardInterrupt:
        log.info("Interrupted by user — saving checkpoint safely before exit...")
    finally:
        model.save(MODEL_PATH)
        elapsed_min = (time.time() - start) / 60.0
        log.info(f"Saved {MODEL_PATH}.zip (elapsed: {elapsed_min:.1f} min)")
        env.close()

    record_clip(model, tag=f"t{int(time.time())}")


if __name__ == "__main__":
    main()
