"""Evaluate a saved PPO checkpoint and optionally record a video."""

import argparse
import os
import gymnasium as gym
import highway_env  # noqa: F401
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv

from config import CONFIG, ProjectConfig
from model import load_checkpoint
from utils import save_video


def make_eval_env(cfg: ProjectConfig, render_mode: str = "rgb_array") -> DummyVecEnv:
    env_cfg = {
        "observation": {
            "type": cfg.env.observation_type,
            "vehicles_count": 10,
            "features": ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"],
            "features_range": {
                "x": [-100, 100],
                "y": [-100, 100],
                "vx": [-30, 30],
                "vy": [-30, 30],
            },
            "absolute": False,
            "order": "sorted",
            "normalize": True,
        },
        "action": {"type": cfg.env.action_type},
        "lanes_count": cfg.env.lanes_count,
        "vehicles_count": cfg.env.vehicles_count,
        "duration": cfg.env.duration,
        "simulation_frequency": cfg.env.simulation_frequency,
        "policy_frequency": cfg.env.policy_frequency,
        "collision_reward": cfg.env.collision_reward,
        "right_lane_reward": cfg.env.right_lane_reward,
        "high_speed_reward": cfg.env.high_speed_reward,
        "lane_change_reward": cfg.env.lane_change_reward,
        "reward_speed_range": cfg.env.reward_speed_range,
        "normalize_reward": cfg.env.normalize_reward,
        "offroad_terminal": cfg.env.offroad_terminal,
        "render_agent": True,
        "initial_lane_id": cfg.env.initial_lane_id,
        "screen_width": cfg.env.screen_width,
        "screen_height": cfg.env.screen_height,
        "centering_position": cfg.env.centering_position,
        "show_trajectories": cfg.env.show_trajectories,
    }

    def _init():
        return gym.make(cfg.env.env_id, render_mode=render_mode, config=env_cfg)

    return DummyVecEnv([_init])


def evaluate(
    checkpoint_path: str, n_episodes: int, record: bool, output_path: str
) -> None:
    cfg = CONFIG
    env = make_eval_env(cfg)
    model = load_checkpoint(checkpoint_path, env)

    all_rewards = []
    frames = []

    for ep in range(n_episodes):
        obs = env.reset()
        episode_reward = 0.0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=cfg.eval.deterministic)
            obs, reward, dones, _ = env.step(action)
            episode_reward += float(reward[0])
            if record:
                frame = env.render()
                if frame is not None:
                    frames.append(frame)
            done = bool(dones[0])
        all_rewards.append(episode_reward)
        print(f"  Episode {ep + 1:>3}/{n_episodes}  reward={episode_reward:.2f}")

    env.close()

    mean_r = np.mean(all_rewards)
    std_r = np.std(all_rewards)
    print(f"\nResults over {n_episodes} episodes: mean={mean_r:.2f}  std={std_r:.2f}")

    if record and frames:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        save_video(frames, output_path, fps=cfg.eval.fps)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained highway PPO agent."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/checkpoint_final",
        help="Path to the .zip checkpoint (omit extension).",
    )
    parser.add_argument("--episodes", type=int, default=CONFIG.eval.n_episodes)
    parser.add_argument("--record", action="store_true", help="Record a video.")
    parser.add_argument(
        "--output",
        type=str,
        default="videos/eval_run.mp4",
        help="Output video path (used when --record is set).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(args.checkpoint, args.episodes, args.record, args.output)
