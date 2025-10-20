
"""EDA interface stub.

Replace `run_pd_iteration` with a real call to your PD flow
(e.g., Synopsys Fusion Compiler via TCL). The stub returns
synthetic metrics mimicking realistic PD behavior.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass

@dataclass
class PDState:
    WNS: float
    TNS: float
    power_mw: float
    congestion_pct: float

def run_pd_iteration(state: PDState, action: np.ndarray, noise_scale: float = 0.02) -> PDState:
    """Simulate a PD iteration given the current state and continuous actions.

    action: np.array of shape (3,) with deltas for
      - place_density
      - buffer_factor
      - size_up_ratio

    Returns the next PDState with small stochasticity.
    """
    a = np.clip(action, -1.0, 1.0)
    # Heuristic response model
    d_density, d_buffer, d_size = a

    # Timing improvements from buffering and sizing (diminishing returns)
    dWNS = 0.08 * d_buffer + 0.10 * d_size - 0.05 * d_density
    dTNS = 30.0 * d_buffer + 40.0 * d_size - 15.0 * d_density

    # Power increases with buffering and sizing; slight decrease with lower density
    dpow = 8.0 * max(0.0, d_buffer) + 10.0 * max(0.0, d_size) - 1.5 * d_density

    # Congestion usually improves with lower density, worsens with sizing
    dcong = -1.2 * d_density + 0.6 * max(0.0, d_size) + 0.2 * d_buffer

    # Stochasticity
    rng = np.random.default_rng()
    nWNS = dWNS + rng.normal(0, noise_scale)
    nTNS = dTNS + rng.normal(0, noise_scale*30)
    npow = dpow + rng.normal(0, noise_scale*8)
    ncong = dcong + rng.normal(0, noise_scale*2)

    return PDState(
        WNS = state.WNS - nWNS,         # more positive WNS is better, subtract negative improvements
        TNS = state.TNS - nTNS,         # less negative TNS is better
        power_mw = max(1e-3, state.power_mw + npow),
        congestion_pct = max(0.0, state.congestion_pct + ncong),
    )
