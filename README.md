# Training a Walker for Sample-Efficient Locomotion using TD3
  

---

## Abstract

This project trains a bipedal walker agent in a continuous control environment using the **Twin Delayed Deep Deterministic Policy Gradient (TD3)** algorithm. The agent is evaluated in both **standard (easy)** and **hardcore environments** derived from the Gymnasium BipedalWalker task.

A final model was selected based on **sample efficiency (AUC = 175.09)**, **stable convergence (std = 0.56)**, and strong exploration performance, rather than peak episodic reward alone. The study demonstrates the trade-off between stability, exploration, and maximum performance in reinforcement learning.

---

## Environment

The agent is trained in the `rldurham/Walker` environment (based on `BipedalWalker-v3`):

### Action Space
- Continuous control: `a ∈ [-1, 1]^4`
- Controls four leg joints

### Observations
- State vector `s ∈ R^ns`

### Reward Structure
The reward consists of:
- Forward locomotion reward
- Alive bonus
- Energy penalty (action magnitude)
- Fall penalty (modified to **-2.0** for stability)

Final reward:
```math
r = r_forward + r_alive - r_energy
````

If episode terminates due to fall:

```text
r = -2.0
```

---

## Algorithm: TD3 (Twin Delayed Deep Deterministic Policy Gradient)

TD3 is an off-policy actor-critic algorithm designed for continuous control tasks.

### Key Components

* Actor network: π(s) → action
* Two critic networks: Q₁(s,a), Q₂(s,a)
* Target networks with Polyak averaging

---

## Key Improvements & Modifications

### 1. Reward Shaping

* Reduced fall penalty to -2.0 for better exploration

### 2. Exploration Strategy

* Ornstein-Uhlenbeck noise with decay
* Forward action bias to encourage locomotion

### 3. Replay Buffer

* Standard experience replay used
* Prioritized Experience Replay tested but not adopted

### 4. Training Stability Enhancements

* Done-flag adjustment for terminal transitions
* Multiple critic updates per step
* Reward clipping for stability

---

## TD3 Update Equations

### Critic Target:

```math
y_i = r_i + \gamma (1 - d_i) \min(Q_1'(s', a'), Q_2'(s', a'))
```

### Actor Objective:

```math
L(\theta) = -\mathbb{E}[Q_1(s, \pi_\theta(s))]
```

### Soft Update:

```math
\theta' \leftarrow \tau \theta + (1 - \tau)\theta'
```

---

## Training Setup

### Normal Environment

| Hyperparameter  | Value  |
| --------------- | ------ |
| Actor LR        | 3e-4   |
| Critic LR       | 5e-4   |
| Discount γ      | 0.97   |
| Soft update τ   | 0.005  |
| Batch size      | 128    |
| Policy delay    | 2      |
| OU noise σ      | 0.5    |
| Start timesteps | 10,000 |

### Hardcore Environment

| Hyperparameter | Value |
| -------------- | ----- |
| Actor LR       | 3e-4  |
| Critic LR      | 5e-4  |
| Discount γ     | 0.96  |
| OU noise σ     | 0.4   |
| Batch size     | 128   |

---

## Results

### Selected Best Model (Solution 3)

| Metric                 | Value  |
| ---------------------- | ------ |
| Exploration Efficiency | -56.03 |
| Stability (std)        | 0.56   |
| Peak Score             | 243.82 |
| AUC                    | 175.09 |

### Hardcore Environment

| Metric     | Value                                      |
| ---------- | ------------------------------------------ |
| Peak Score | 232.48                                     |
| Stability  | 108.62 (higher variance due to difficulty) |

---

## Key Insight

* High peak reward ≠ best model
* Final selection prioritized:

  * Stable convergence
  * Sample efficiency
  * Consistent performance

This reflects the **exploration–exploitation trade-off** in reinforcement learning.

---

## Limitations

* Trade-off between:

  * fast learning
  * stable convergence
  * peak performance

* PER (Prioritized Experience Replay) did not improve results significantly

* Hardcore environment introduces high variance and instability

---

## Future Work

* Full integration of Prioritized Experience Replay (PER)
* Improved exploration scheduling
* Curriculum learning for hardcore environment
* Better reward shaping strategies

---

## References

* Fujimoto et al., 2018 (TD3)
* Sutton & Barto, 2018 (Reinforcement Learning)
* Schaul et al., 2016 (Prioritized Experience Replay)
* Gymnasium BipedalWalker Environment

---

## Tools Used

* Python
* PyTorch
* Gymnasium
* TD3 implementation (custom)

```

