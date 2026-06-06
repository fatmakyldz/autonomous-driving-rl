"""Utilities for reward logging, plot generation, and video/gif recording."""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio
from PIL import Image, ImageDraw
from typing import List
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnv


class RewardLoggerCallback(BaseCallback):
    """Records mean episode rewards during training."""

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.episode_rewards: List[float] = []
        self._current_rewards: np.ndarray = np.array([])

    def _on_training_start(self) -> None:
        self._current_rewards = np.zeros(self.training_env.num_envs)

    def _on_step(self) -> bool:
        self._current_rewards += self.locals["rewards"]
        for i, done in enumerate(self.locals["dones"]):
            if done:
                self.episode_rewards.append(float(self._current_rewards[i]))
                self._current_rewards[i] = 0.0
        return True


def save_reward_plot(rewards: List[float], path: str, window: int = 20) -> None:
    """Plot raw and smoothed episode rewards, saving to *path*."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    episodes = np.arange(1, len(rewards) + 1)
    smoothed = _moving_average(rewards, window)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(episodes, rewards, alpha=0.3, color="#4c72b0", label="Episode reward")
    ax.plot(
        episodes[window - 1:],
        smoothed,
        color="#dd8452",
        linewidth=2,
        label=f"Moving avg (w={window})",
    )
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title("Training Reward Curve — Highway-v0 PPO Agent")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[utils] Reward plot saved → {path}")


def _moving_average(data: List[float], window: int) -> np.ndarray:
    kernel = np.ones(window) / window
    return np.convolve(data, kernel, mode="valid")


def record_agent_frames(
    model: PPO,
    env: VecEnv,
    n_steps: int = 300,
    deterministic: bool = True,
) -> List[np.ndarray]:
    """Run the model for *n_steps* and collect rendered RGB frames."""
    frames: List[np.ndarray] = []
    obs = env.reset()
    for _ in range(n_steps):
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, _, dones, _ = env.step(action)
        frame = env.render()
        if frame is not None:
            frames.append(frame)
        if dones[0]:
            obs = env.reset()
    return frames


def _stamp_label(frame: np.ndarray, text: str) -> np.ndarray:  # noqa: E501
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    banner_h = 26
    draw.rectangle([0, 0, img.width, banner_h], fill=(20, 20, 20))
    draw.text((10, 5), text, fill=(255, 255, 255))
    return np.array(img)


def save_evolution_gif(
    frame_groups: List[List[np.ndarray]],
    path: str,
    fps: int = 15,
    n_frames_per_stage: int = 120,
) -> None:
    """Render three training stages sequentially with a labelled banner each."""
    os.makedirs(os.path.dirname(path), exist_ok=True)

    labels = [
        "Stage 1 — Untrained Agent",
        "Stage 2 — Half-Trained Agent",
        "Stage 3 — Fully Trained Agent",
    ]
    blank = np.zeros_like(frame_groups[0][0])
    separator = [blank] * (fps // 2)

    all_frames: List[np.ndarray] = []
    for i, (group, label) in enumerate(zip(frame_groups, labels)):
        stage_frames = [_stamp_label(f, label) for f in group[:n_frames_per_stage]]
        all_frames.extend(stage_frames)
        if i < len(frame_groups) - 1:
            all_frames.extend(separator)

    imageio.mimsave(path, all_frames, fps=fps, loop=0)
    print(f"[utils] Evolution GIF saved → {path}")


def record_single_episode(
    model: PPO,
    env: VecEnv,
    deterministic: bool = True,
) -> List[np.ndarray]:
    """Run one complete episode and return its rendered frames."""
    frames: List[np.ndarray] = []
    obs = env.reset()
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, _, dones, _ = env.step(action)
        frame = env.render()
        if frame is not None:
            frames.append(frame)
        done = bool(dones[0])
    return frames


def save_video(frames: List[np.ndarray], path: str, fps: int = 30) -> None:
    """Write a list of RGB frames to an MP4 video file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    writer = imageio.get_writer(path, fps=fps)
    for frame in frames:
        writer.append_data(frame)
    writer.close()
    print(f"[utils] Video saved → {path}")
