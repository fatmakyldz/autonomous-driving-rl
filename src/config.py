"""Central configuration for all hyperparameters and environment settings."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class EnvConfig:
    env_id: str = "highway-v0"
    n_envs: int = 4
    observation_type: str = "Kinematics"
    action_type: str = "DiscreteMetaAction"
    vehicles_count: int = 15
    lanes_count: int = 4
    simulation_frequency: int = 15
    policy_frequency: int = 5
    duration: int = 40
    collision_reward: float = -5.0
    right_lane_reward: float = 0.0
    high_speed_reward: float = 0.4
    lane_change_reward: float = -0.15
    reward_speed_range: list = field(default_factory=lambda: [20, 30])
    normalize_reward: bool = True
    offroad_terminal: bool = True
    initial_lane_id: int = 1
    screen_width: int = 1200
    screen_height: int = 300
    centering_position: list = field(default_factory=lambda: [0.3, 0.5])
    show_trajectories: bool = False


@dataclass
class PPOConfig:
    learning_rate: float = 3e-4
    n_steps: int = 512
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    clip_range_vf: Optional[float] = None
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    use_sde: bool = False
    policy: str = "MlpPolicy"


@dataclass
class TrainConfig:
    total_timesteps: int = 200_000
    checkpoint_dir: str = str(_ROOT / "checkpoints")
    log_dir: str = str(_ROOT / "logs")
    seed: int = 42
    verbose: int = 1
    eval_freq: int = 5_000
    n_eval_episodes: int = 5
    save_freq: int = 10_000


@dataclass
class EvalConfig:
    n_episodes: int = 10
    render: bool = True
    deterministic: bool = True
    video_dir: str = str(_ROOT / "videos")
    fps: int = 30


@dataclass
class ProjectConfig:
    env: EnvConfig = field(default_factory=EnvConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    assets_dir: str = str(_ROOT / "assets")
    reward_plot_path: str = str(_ROOT / "assets" / "reward_plot.png")
    evolution_gif_path: str = str(_ROOT / "assets" / "evolution.gif")


CONFIG = ProjectConfig()
