
# Reinforcement Learning-Based Optimization for Multi-Objective Physical Design

This repository implements a **Proximal Policy Optimization (PPO)** agent that learns to tune **physical design (PD)** knobs to jointly optimize **timing, power, and congestion**. The environment simulates a PD loop with realistic interactions between **placement density, buffering, and cell sizing**. You can extend the environment to call commercial tools (e.g., Fusion Compiler) via the provided `utils/eda_interface.py` stubs.

> This package is self-contained and runnable without proprietary EDA tools. It produces synthetic PD metrics for research prototyping.

## Quickstart

```bash
pip install -r requirements.txt
python scripts/run_experiment.py --visualize
```

## Repo Structure

```
rl-physical-design/
├── agents/                 # PPO agent and models
├── env/                    # PD environment (simulated)
├── utils/                  # EDA tool interface & logging helpers
├── configs/config.yaml     # Hyperparameters and objective weights
├── scripts/run_experiment.py
├── train_rl_agent.py
├── evaluate_designs.py
├── main.py
└── results/ and data/      # Outputs and (optional) inputs
```

## Extend to Real Flows

- Implement `utils/eda_interface.py:run_pd_iteration()` to invoke your tool chain (TCL or Python APIs).
- Map the environment's **actions** onto your flow's parameters (e.g., `place_density`, `ctsr_buf_factor`, `size_up_ratio`).
- Parse timing/power/congestion reports back into the environment **state**.

## Citation

If you use this repository in academic work:

```
@article{zhang2025rlpd,
  title={Reinforcement Learning-Based Optimization for Multi-Objective Physical Design},
  author={Zhang, Haijian},
  year={2025},
  journal={arXiv preprint arXiv:2501.xxxxx}
}
```
