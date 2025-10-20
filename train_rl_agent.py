
import yaml
import numpy as np
import torch
from env.physical_env import PhysicalDesignEnv
from agents.ppo_agent import PPOAgent, PPOConfig
from collections import deque
from tqdm import trange

def discount_cumsum(x, discount):
    y = np.zeros_like(x, dtype=np.float32)
    run = 0.0
    for t in reversed(range(len(x))):
        run = x[t] + discount * run
        y[t] = run
    return y

def train_agent(config_path: str = "configs/config.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    np.random.seed(cfg.get("seed", 42))
    torch.manual_seed(cfg.get("seed", 42))

    env = PhysicalDesignEnv(config_path)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    acfg = cfg["agent"]
    agent = PPOAgent(PPOConfig(
        obs_dim=obs_dim,
        act_dim=act_dim,
        gamma=acfg["gamma"],
        lam=acfg["lam"],
        clip_ratio=acfg["clip_ratio"],
        pi_lr=float(acfg["pi_lr"]),
        vf_lr=float(acfg["vf_lr"]),
        train_iters=acfg["train_iters"],
        steps_per_iter=acfg["steps_per_iter"],
        minibatch_size=acfg["minibatch_size"],
        target_kl=acfg["target_kl"],
        value_coef=acfg["value_coef"],
        entropy_coef=acfg["entropy_coef"],
    ))

    metrics = {"episode": [], "reward": []}
    ep_counter = 0

    for it in trange(agent.cfg.train_iters, desc="Training"):
        obs_buf, act_buf, rew_buf, val_buf, logp_buf = [], [], [], [], []
        obs, _ = env.reset()
        vals = []
        for step in range(agent.cfg.steps_per_iter):
            action, logp = agent.act(obs)
            next_obs, r, terminated, truncated, info = env.step(action)
            obs_buf.append(obs); act_buf.append(action); rew_buf.append(r); logp_buf.append(logp)
            obs = next_obs
            if truncated:
                v = 0.0
                ep_return = sum(rew_buf[-env.max_steps:])
                metrics["episode"].append(ep_counter)
                metrics["reward"].append(ep_return)
                ep_counter += 1
                obs, _ = env.reset()
            vals.append(0.0)  # simple baseline; Critic is trained via returns

        # Compute advantage (simple: GAE with V=0 baseline)
        rews = np.array(rew_buf, dtype=np.float32)
        ret = discount_cumsum(rews, agent.cfg.gamma)
        adv = ret.copy()

        buf = {
            "obs": np.array(obs_buf, dtype=np.float32),
            "act": np.array(act_buf, dtype=np.float32),
            "adv": adv,
            "ret": ret,
            "logp": np.array(logp_buf, dtype=np.float32),
        }
        agent.update(buf)

    return metrics
