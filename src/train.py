"""Training script: trains PPO on highway-v0 and saves three checkpoints."""

import os
import gymnasium as gym
import highway_env  # noqa: F401 — registers highway-v0
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, DummyVecEnv
from stable_baselines3.common.env_util import make_vec_env

from config import CONFIG, ProjectConfig
from model import build_model, save_checkpoint
from utils import (
    RewardLoggerCallback,
    save_reward_plot,
    record_agent_frames,
    record_single_episode,
    save_evolution_gif,
    save_video,
)


def make_env_kwargs(cfg: ProjectConfig) -> dict:
    return {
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
        "initial_spacing": 2,
        "simulation_frequency": cfg.env.simulation_frequency,
        "policy_frequency": cfg.env.policy_frequency,
        "collision_reward": cfg.env.collision_reward,
        "right_lane_reward": cfg.env.right_lane_reward,
        "high_speed_reward": cfg.env.high_speed_reward,
        "lane_change_reward": cfg.env.lane_change_reward,
        "reward_speed_range": cfg.env.reward_speed_range,
        "normalize_reward": cfg.env.normalize_reward,
        "offroad_terminal": cfg.env.offroad_terminal,
        "render_agent": False,
        "initial_lane_id": cfg.env.initial_lane_id,
        "screen_width": cfg.env.screen_width,
        "screen_height": cfg.env.screen_height,
        "centering_position": cfg.env.centering_position,
        "show_trajectories": cfg.env.show_trajectories,
    }


def make_training_env(cfg: ProjectConfig) -> VecMonitor:
    env_kwargs = make_env_kwargs(cfg)
    env = make_vec_env(
        cfg.env.env_id,
        n_envs=cfg.env.n_envs,
        env_kwargs={"config": env_kwargs},
        vec_env_cls=SubprocVecEnv,
    )
    return VecMonitor(env)


def make_single_env(cfg: ProjectConfig, render_mode: str = "rgb_array") -> DummyVecEnv:
    env_kwargs = make_env_kwargs(cfg)
    env_kwargs["render_agent"] = True

    def _init():
        return gym.make(cfg.env.env_id, render_mode=render_mode, config=env_kwargs)

    return DummyVecEnv([_init])


def main() -> None:
    cfg = CONFIG
    os.makedirs(cfg.train.checkpoint_dir, exist_ok=True)
    os.makedirs(cfg.train.log_dir, exist_ok=True)
    os.makedirs(cfg.assets_dir, exist_ok=True)

    train_env = make_training_env(cfg)
    model = build_model(
        train_env, cfg.ppo, cfg.train, tensorboard_log=cfg.train.log_dir
    )

    reward_cb = RewardLoggerCallback()

    # --- Stage 0: untrained (random) agent ---
    render_env = make_single_env(cfg)
    render_env.reset()
    stage0_frames = record_agent_frames(
        model, render_env, n_steps=200, deterministic=True
    )
    save_checkpoint(model, "checkpoint_untrained", cfg.train.checkpoint_dir)
    render_env.close()

    # --- Stage 1: half-trained ---
    half_steps = cfg.train.total_timesteps // 2
    model.learn(
        total_timesteps=half_steps,
        callback=reward_cb,
        reset_num_timesteps=True,
        progress_bar=True,
    )
    render_env = make_single_env(cfg)
    render_env.reset()
    stage1_frames = record_agent_frames(
        model, render_env, n_steps=200, deterministic=True
    )
    save_checkpoint(model, "checkpoint_half", cfg.train.checkpoint_dir)
    render_env.close()

    # --- Stage 2: fully trained ---
    model.learn(
        total_timesteps=half_steps,
        callback=reward_cb,
        reset_num_timesteps=False,
        progress_bar=True,
    )
    render_env = make_single_env(cfg)
    render_env.reset()
    stage2_frames = record_agent_frames(
        model, render_env, n_steps=200, deterministic=True
    )
    save_checkpoint(model, "checkpoint_final", cfg.train.checkpoint_dir)
    render_env.close()

    train_env.close()

    save_reward_plot(reward_cb.episode_rewards, cfg.reward_plot_path)

    if stage0_frames and stage1_frames and stage2_frames:
        save_evolution_gif(
            [stage0_frames, stage1_frames, stage2_frames],
            cfg.evolution_gif_path,
        )
    else:
        print("[train] Warning: stage frame buffer empty — skipping GIF.")

    video_env = make_single_env(cfg)
    video_frames = record_single_episode(model, video_env, deterministic=True)
    video_env.close()
    os.makedirs(cfg.eval.video_dir, exist_ok=True)
    video_path = os.path.join(cfg.eval.video_dir, "final_agent.mp4")
    save_video(video_frames, video_path, fps=cfg.eval.fps)

    print("[train] Training complete.")


if __name__ == "__main__":
    main()
