
# Technical Model Description

## 1. State & Action Spaces
- **State**: normalized vector [WNS, TNS, power, congestion, last_action...]
- **Action** (continuous): Δknobs for `[place_density, buffer_factor, size_up_ratio]` ∈ [-1, 1].

## 2. Reward
Weighted sum of *normalized improvements* in WNS (maximize), TNS (maximize), and reductions in power and congestion. Penalties discourage unrealistic jumps and instability.

## 3. Dynamics
The simulator models cross-coupling:
- Increasing **place_density** usually helps congestion but can hurt WNS.
- Increasing **buffer_factor** may improve WNS/TNS while increasing power.
- Increasing **size_up_ratio** usually improves timing but increases power & congestion.

## 4. Algorithm
PPO with Generalized Advantage Estimation (GAE), clipped policy loss, value loss, and entropy regularization.

## 5. Evaluation
- Learning curves (reward vs. episodes)
- Pareto scatter of (Power, WNS, Congestion)
- Policy ablation with frozen knobs
