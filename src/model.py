"""Model creation and checkpoint management for the PPO driving agent."""

import os
from typing import Optional
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv

from config import PPOConfig, TrainConfig


def build_model(
    env: VecEnv,
    ppo_cfg: PPOConfig,
    train_cfg: TrainConfig,
    tensorboard_log: Optional[str] = None,
) -> PPO:
    """Instantiate a fresh PPO model with the given configuration."""
    return PPO(
        policy=ppo_cfg.policy,
        env=env,
        learning_rate=ppo_cfg.learning_rate,
        n_steps=ppo_cfg.n_steps,
        batch_size=ppo_cfg.batch_size,
        n_epochs=ppo_cfg.n_epochs,
        gamma=ppo_cfg.gamma,
        gae_lambda=ppo_cfg.gae_lambda,
        clip_range=ppo_cfg.clip_range,
        clip_range_vf=ppo_cfg.clip_range_vf,
        ent_coef=ppo_cfg.ent_coef,
        vf_coef=ppo_cfg.vf_coef,
        max_grad_norm=ppo_cfg.max_grad_norm,
        use_sde=ppo_cfg.use_sde,
        verbose=train_cfg.verbose,
        seed=train_cfg.seed,
        tensorboard_log=tensorboard_log,
    )


def save_checkpoint(model: PPO, tag: str, checkpoint_dir: str) -> str:
    """Save model weights to *checkpoint_dir*/<tag>.zip and return the path."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, tag)
    model.save(path)
    print(f"[model] Checkpoint saved → {path}.zip")
    return path


def load_checkpoint(path: str, env: VecEnv) -> PPO:
    """Load a PPO checkpoint from *path* (.zip extension is optional)."""
    model = PPO.load(path, env=env)
    print(f"[model] Checkpoint loaded ← {path}")
    return model
