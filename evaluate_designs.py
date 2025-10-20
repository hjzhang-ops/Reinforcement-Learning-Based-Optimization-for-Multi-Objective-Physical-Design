
import yaml
import numpy as np
from env.physical_env import PhysicalDesignEnv

def evaluate_agent(config_path: str = "configs/config.yaml", episodes: int = 5):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    env = PhysicalDesignEnv(config_path)
    returns = []
    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        ret = 0.0
        steps = 0
        while not done:
            action = np.tanh(np.random.randn(env.action_space.shape[0]))
            obs, r, terminated, truncated, info = env.step(action)
            ret += r
            steps += 1
            done = truncated
        returns.append(ret)
    print(f"[Eval] Mean return over {episodes} episodes: {np.mean(returns):.3f}")
    return returns
