
from __future__ import annotations
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import yaml
from dataclasses import dataclass, asdict
from typing import Dict, Tuple
from utils.eda_interface import PDState, run_pd_iteration

@dataclass
class Norms:
    WNS: float
    TNS: float
    power_mw: float
    congestion_pct: float

class PhysicalDesignEnv(gym.Env):
    """Simulated environment for multi-objective PD optimization.
    Observation: normalized metrics + last action (3 dims) => 7-dim.
    Action: 3-dim continuous in [-1, 1].
    """
    metadata = {"render_modes": []}

    def __init__(self, config_path: str = "configs/config.yaml"):
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
        self.max_steps = cfg["env"]["max_steps"]
        self.noise_scale = cfg["env"]["noise_scale"]
        self.weights = cfg["env"]["objective_weights"]
        nm = cfg["env"]["normalization"]
        self.norms = Norms(**nm)

        init = cfg["env"]["initial_metrics"]
        self.init_state = PDState(**init)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(7,), dtype=np.float32)

        self.state = None
        self.last_action = np.zeros(3, dtype=np.float32)
        self.steps = 0

    def reset(self, *, seed: int | None = None, options: Dict | None = None):
        super().reset(seed=seed)
        self.state = PDState(**asdict(self.init_state))
        self.last_action = np.zeros(3, dtype=np.float32)
        self.steps = 0
        return self._obs(), {}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        prev = self.state
        self.state = run_pd_iteration(prev, action, self.noise_scale)
        self.steps += 1
        reward = self._reward(prev, self.state, action)
        terminated = False
        truncated = self.steps >= self.max_steps
        self.last_action = np.array(action, dtype=np.float32)
        info = {"raw_state": asdict(self.state)}
        return self._obs(), reward, terminated, truncated, info

    def _obs(self) -> np.ndarray:
        s = self.state
        obs = np.array([
            s.WNS / self.norms.WNS,
            s.TNS / self.norms.TNS,
            s.power_mw / self.norms.power_mw,
            s.congestion_pct / self.norms.congestion_pct,
            *self.last_action
        ], dtype=np.float32)
        return obs

    def _reward(self, prev: PDState, cur: PDState, action: np.ndarray) -> float:
        # Improvement terms (WNS/TNS less negative => increase value)
        d_wns = (prev.WNS - cur.WNS) / self.norms.WNS   # positive if WNS improved
        d_tns = (prev.TNS - cur.TNS) / self.norms.TNS
        d_pow = (prev.power_mw - cur.power_mw) / self.norms.power_mw
        d_cg  = (prev.congestion_pct - cur.congestion_pct) / self.norms.congestion_pct

        reward = (
            self.weights["WNS"] * d_wns +
            self.weights["TNS"] * d_tns +
            self.weights["power_mw"] * d_pow +
            self.weights["congestion_pct"] * d_cg
        )
        # regularize action magnitude to avoid instability
        reward -= 0.01 * float(np.linalg.norm(action, ord=2))
        return float(reward)
