# Autonomous Driving with Reinforcement Learning

**Student:** Fatma Akyıldız
**Student ID:** 2104197
**Email:** fatma.akyildiz@bahcesehir.edu.tr
**Course:** CMPE4501 — Introduction to Artificial Intelligence and Expert Systems
**Track:** Option A — Autonomous Driving with Highway-Env

---

## Agent Evolution

![Evolution GIF](assets/evolution.gif)

*Three stages shown sequentially — each labelled in the video: untrained (random) → half-trained → fully trained.*

---

## Project Overview

This project trains an autonomous highway driving agent using **Proximal Policy Optimization (PPO)** within the [highway-env](https://github.com/Farama-Foundation/HighwayEnv) simulation. The agent learns to navigate a multi-lane highway populated with other vehicles, optimizing for high speed, safe following distance, and lane discipline — all without any handcrafted rules.

---

## Environment

The simulation uses the `highway-v0` environment from the `highway-env` library. The agent observes a kinematics feature matrix of nearby vehicles and selects from five discrete meta-actions.

### Observation Space

The observation is a **7 × 10** normalized kinematic matrix (up to 10 surrounding vehicles, each described by 7 features):

| Feature | Description |
|---------|-------------|
| `presence` | Binary flag — vehicle exists in this slot |
| `x`, `y` | Longitudinal and lateral position (relative, normalized) |
| `vx`, `vy` | Longitudinal and lateral velocity (relative, normalized) |
| `cos_h`, `sin_h` | Heading direction encoded as unit-circle components |

Features are sorted by proximity, so the closest vehicles always occupy the first rows. Normalization maps each feature to `[-1, 1]`.

### Action Space

Five discrete **meta-actions**:

| Index | Action |
|-------|--------|
| 0 | `LANE_LEFT` — move to the left lane |
| 1 | `IDLE` — maintain speed |
| 2 | `LANE_RIGHT` — move to the right lane |
| 3 | `FASTER` — increase target speed |
| 4 | `SLOWER` — decrease target speed |

Each meta-action persists for `policy_frequency = 5` simulation ticks, decoupling planning from low-level control.

---

## Reward Function

The reward at each timestep combines three behavioural components:

$$
r(s, a) = w_v \cdot r_{\text{speed}}(s) + w_c \cdot r_{\text{collision}}(s) + w_{\Delta} \cdot r_{\text{change}}(a)
$$

### Component Definitions

**Speed reward** — encourages the agent to maintain a speed within the desired range $[v_{\min}, v_{\max}]$:

$$
r_{\text{speed}}(s) = \frac{v - v_{\min}}{v_{\max} - v_{\min}} \in [0, 1], \quad v_{\min}=20,\ v_{\max}=30 \ \text{m/s}
$$

**Collision penalty** — a large negative sparse signal on impact:

$$
r_{\text{collision}}(s) = \begin{cases} -1 & \text{if collision} \\ 0 & \text{otherwise} \end{cases}
$$

**Lane-change penalty** — a moderate cost per lateral action to discourage unnecessary weaving while still allowing the agent to manoeuvre around slower vehicles:

$$
r_{\text{change}}(a) = \begin{cases} -0.15 & \text{if } a \in \{\text{LANE\_LEFT}, \text{LANE\_RIGHT}\} \\ 0 & \text{otherwise} \end{cases}
$$

### Final Weights

| Component | Weight |
|-----------|--------|
| $w_v$ (speed) | 0.4 |
| $w_c$ (collision) | −5.0 |
| $w_\Delta$ (lane change) | −0.15 |

The lane-change coefficient was tuned iteratively. A value of −0.05 produced excessive weaving; −0.30 caused the agent to become trapped behind slower vehicles. The chosen value of −0.15 strikes a balance between lane stability and the ability to overtake. The reward is then normalized to `[-1, 1]` by `highway-env`'s built-in normalizer, stabilizing gradient magnitudes throughout training.

---

## Algorithm: Why PPO?

Proximal Policy Optimization was chosen for the following reasons:

**1. On-policy stability.** Highway driving requires the agent to balance multiple soft objectives simultaneously. On-policy methods like PPO observe the direct consequences of the current policy, making the credit assignment cleaner than off-policy alternatives such as DQN when rewards involve both sparse collisions and dense speed signals.

**2. Clipped surrogate objective.** The core PPO loss:

$$
\mathcal{L}^{\text{CLIP}}(\theta) = \mathbb{E}_t \left[ \min \left( r_t(\theta) \hat{A}_t,\ \text{clip}(r_t(\theta),\ 1-\varepsilon,\ 1+\varepsilon) \hat{A}_t \right) \right]
$$

where $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}$ is the probability ratio and $\hat{A}_t$ is the GAE advantage estimate. The clip prevents catastrophically large policy updates, which is critical in environments where a single collision terminates the episode.

**3. Sample efficiency with parallel environments.** PPO collects `n_steps × n_envs` transitions per update. Running 4 parallel sub-processes yields 2048 transitions per rollout, dramatically reducing wall-clock training time compared to single-environment actors used by SAC or TD3.

**4. Entropy regularization.** The `ent_coef = 0.01` term encourages exploration even late in training, preventing the policy from prematurely collapsing to conservative `IDLE`-dominant strategies.

**5. Discrete action support.** The meta-action space is inherently discrete. PPO operates on categorical distributions natively, whereas actor-critic algorithms designed for continuous control (SAC, DDPG) require non-trivial modifications.

---

## Neural Network Architecture

The PPO agent uses Stable-Baselines3's `MlpPolicy`, which constructs a fully-connected actor-critic network from the flattened observation vector.

| Component | Detail |
|-----------|--------|
| Input size | 70 (7 features × 10 vehicles, flattened) |
| Hidden layers | 2 × 64 neurons |
| Activation | tanh |
| Policy head | Linear → 5 logits → Categorical distribution |
| Value head | Linear → 1 scalar (state value) |
| Shared backbone | Yes — both heads share the same two hidden layers |

The tanh activation was kept at its SB3 default because it bounds activations symmetrically, which complements the `[-1, 1]`-normalized observation space. A separate value head enables the critic to learn state values independently of the action distribution.

---

## Hyperparameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `total_timesteps` | 200,000 | Sufficient for convergence on a 4-lane highway task |
| `n_envs` | 4 | Parallel environments; maximizes CPU usage |
| `learning_rate` | 3 × 10⁻⁴ | Adam default; stable for MLP policies |
| `n_steps` | 512 | Rollout length per environment before each update |
| `batch_size` | 64 | Mini-batch size for stochastic gradient updates |
| `n_epochs` | 10 | Number of passes over each rollout buffer |
| `gamma` | 0.99 | High discount — incentivises long-horizon safe driving |
| `gae_lambda` | 0.95 | GAE bias-variance trade-off |
| `clip_range` | 0.2 | Standard PPO clipping coefficient |
| `ent_coef` | 0.01 | Entropy bonus to sustain exploration |
| `vf_coef` | 0.5 | Value function loss weight in combined objective |
| `max_grad_norm` | 0.5 | Gradient clipping to prevent exploding gradients |

---

## Reward Graph

![Reward Plot](assets/reward_plot.png)

---

## Training Analysis

Training progresses through three observable phases:

**Exploration phase (0 – ~40k steps).** The policy behaves near-randomly. Episode rewards are low and highly variable, dominated by frequent collision penalties. The agent has not yet learned to avoid other vehicles or maintain speed.

**Policy consolidation (40k – ~120k steps).** Collision frequency drops sharply as the agent learns the basic rule: do not drive into other vehicles. The smoothed reward curve rises steeply. Lane-change frequency decreases as the agent discovers that `IDLE` and `FASTER` produce positive rewards without the weaving penalty.

**Fine-tuning phase (120k – 200k steps).** The agent learns lane-keeping discipline, holding its lane and sustaining near-optimal speed while executing targeted lane changes only when traffic requires it. Episode rewards plateau, with variance narrowing — evidence of a stable, near-deterministic policy.

The asymptote is not due to environment difficulty ceiling but reflects the stochastic traffic initialisation: dense, randomly spawned vehicles create scenarios where any policy occasionally collides.

---

## Challenges

**Partial observability.** The agent observes only the 10 nearest vehicles. Vehicles entering the observation window late leave insufficient reaction time; this manifests as occasional collisions even in the final policy.

**Reward sparsity and scaling.** The collision penalty (`-5.0`) vastly outweighs the speed reward (`+0.4`). Without normalization, the value function fits primarily to the collision signal and the policy becomes overly conservative. `normalize_reward=True` and careful weight selection were essential to balancing exploration against safety. The lane-change coefficient required iterative tuning: too small (`-0.05`) caused erratic weaving; too large (`-0.30`) trapped the agent behind slower vehicles. The final value of `-0.15` was selected empirically.

**Parallel environment stability.** `SubprocVecEnv` with `highway-env` requires the environment configuration to be passed at reset rather than at construction, necessitating the `e.configure(cfg)` → `e.reset()` idiom inside each worker initializer.

**GIF rendering without a display.** Headless servers lack an X11 display. Setting `render_mode="rgb_array"` and using `matplotlib.use("Agg")` before any pyplot import are both necessary for off-screen rendering and plot generation to succeed.

---

## Project Structure

```
autonomous-driving-rl/
├── README.md
├── requirements.txt
├── src/
│   ├── config.py       # All hyperparameters and environment settings
│   ├── model.py        # Model construction and checkpoint I/O
│   ├── train.py        # Training loop; saves three checkpoints
│   ├── evaluate.py     # Loads a checkpoint; renders/records the agent
│   └── utils.py        # Reward logging, plot generation, GIF/video recording
├── assets/
│   ├── reward_plot.png # Generated by train.py
│   └── evolution.gif   # Generated by train.py
└── videos/             # Evaluation recordings (generated by evaluate.py --record)
```

## Running the Project

```bash
# Install dependencies
pip install -r requirements.txt

# Train (saves checkpoints + assets)
cd src
python train.py

# Evaluate the final checkpoint
python evaluate.py --checkpoint ../checkpoints/checkpoint_final --episodes 5

# Evaluate and record video
python evaluate.py --checkpoint ../checkpoints/checkpoint_final --record --output ../videos/final_run.mp4
```

---

## References

1. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal Policy Optimization Algorithms*. arXiv:1707.06347.
2. Leurent, E. (2018). *An Environment for Autonomous Driving Decision-Making*. GitHub: Farama-Foundation/HighwayEnv.
3. Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., & Dormann, N. (2021). *Stable-Baselines3: Reliable Reinforcement Learning Implementations*. JMLR, 22(268), 1–8.
4. Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2016). *High-Dimensional Continuous Control Using Generalized Advantage Estimation*. ICLR 2016.
