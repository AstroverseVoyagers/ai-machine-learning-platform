"""
Humanoid-82 Background Trainer + Live JSON Progress Reporter
Spec target: 82 articulated joints · 78 electric actuators · 60 rigid structural links
Writes `training_progress.json` every checkpoint so `humanoid.html` displays live progress.

Note: Uses Gymnasium's Humanoid-v5 by default as the trainable 3D physics proxy;
replace ENV_ID / MJCF_PATH with your custom 82-joint MuJoCo XML when ready.
"""

import json
import os
import time
import glob
from datetime import datetime
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

ENV_ID = "Humanoid-v5"            # Swap to custom MuJoCo env or "myoLegWalk-v0"
PLATFORM = "Kaggle GPU T4 x2"     # Label shown on humanoid.html
TOTAL_STEPS = 1_000_000
SAVE_EVERY = 50_000
MODEL_PATH = "models/humanoid82_latest"
PROGRESS_JSON = "training_progress.json"
CKPT_DIR = "checkpoints/humanoid82"
VIDEO_DIR = "videos/humanoid82"

os.makedirs("models", exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(VIDEO_DIR, exist_ok=True)


def load_existing_history():
    if os.path.exists(PROGRESS_JSON):
        try:
            with open(PROGRESS_JSON, "r") as f:
                data = json.load(f)
                return data.get("history", []), float(data.get("best_reward", -1e9))
        except Exception:
            pass
    return [], -1e9


class ProgressJsonCallback(BaseCallback):
    """Exports live `training_progress.json` compatible with humanoid.html."""

    def __init__(self, target_steps, save_every, start_time):
        super().__init__()
        self.target_steps = target_steps
        self.save_every = save_every
        self.start_time = start_time
        self.history, self.best_reward = load_existing_history()

    def _on_step(self) -> bool:
        if self.num_timesteps % self.save_every == 0:
            self._write("running")
        return True

    def _write(self, status="running", eval_score=None):
        ep_buf = self.model.ep_info_buffer
        mean_rew = float(sum(e["r"] for e in ep_buf) / len(ep_buf)) if ep_buf else 0.0
        if mean_rew > self.best_reward and ep_buf:
            self.best_reward = mean_rew

        self.history.append({"step": int(self.num_timesteps), "reward": round(mean_rew, 2)})
        if len(self.history) > 120:
            self.history = self.history[-120:]

        ckpts = sorted(glob.glob(f"{CKPT_DIR}/*.zip"))
        latest_ckpt = ckpts[-1] if ckpts else f"{MODEL_PATH}.zip"
        payload = {
            "model_name": "Humanoid-82",
            "env_id": ENV_ID,
            "platform": PLATFORM,
            "status": status,
            "total_timesteps": int(self.num_timesteps),
            "target_timesteps": int(self.target_steps),
            "ep_rew_mean": round(mean_rew, 2),
            "best_reward": round(self.best_reward if self.best_reward > -1e8 else mean_rew, 2),
            "eval_score_10ep": round(eval_score, 2) if eval_score is not None else None,
            "elapsed_minutes": round((time.time() - self.start_time) / 60.0, 2),
            "latest_checkpoint": latest_ckpt,
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "video_url": "",
            "history": self.history,
        }
        with open(PROGRESS_JSON, "w") as f:
            json.dump(payload, f, indent=2)


def evaluate_model(model, n_episodes=5):
    env = gym.make(ENV_ID)
    scores = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        ep_r = 0.0
        for _ in range(1000):
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, _ = env.step(action)
            ep_r += r
            if term or trunc:
                break
        scores.append(ep_r)
    env.close()
    return sum(scores) / len(scores)


def main():
    if ENV_ID.startswith("myo"):
        import myosuite  # noqa: F401

    env = gym.make(ENV_ID)
    if os.path.exists(f"{MODEL_PATH}.zip"):
        print(f"Resuming from {MODEL_PATH}.zip ...")
        model = PPO.load(MODEL_PATH, env=env)
    else:
        print(f"Starting fresh PPO training on {ENV_ID} ...")
        model = PPO("MlpPolicy", env, verbose=1)

    start = time.time()
    progress_cb = ProgressJsonCallback(TOTAL_STEPS, SAVE_EVERY, start)
    ckpt_cb = CheckpointCallback(save_freq=SAVE_EVERY, save_path=CKPT_DIR, name_prefix="humanoid82")

    try:
        model.learn(
            total_timesteps=TOTAL_STEPS,
            reset_num_timesteps=False,
            callback=[ckpt_cb, progress_cb],
        )
    except KeyboardInterrupt:
        print("Paused safely — saving checkpoint & progress JSON...")
    finally:
        model.save(MODEL_PATH)
        env.close()

    eval_avg = evaluate_model(model, n_episodes=5)
    progress_cb._write(status="complete", eval_score=eval_avg)

    # Record a final clip
    rec = RecordVideo(gym.make(ENV_ID, render_mode="rgb_array"), VIDEO_DIR, name_prefix="humanoid82")
    obs, _ = rec.reset()
    for _ in range(1000):
        act, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, _ = rec.step(act)
        if term or trunc:
            break
    rec.close()
    print(f"Done! Upload {PROGRESS_JSON} to your GitHub repo to update humanoid.html.")


if __name__ == "__main__":
    main()
