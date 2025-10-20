
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from dataclasses import dataclass

@dataclass
class PPOConfig:
    obs_dim: int
    act_dim: int
    clip_ratio: float = 0.2
    pi_lr: float = 3e-4
    vf_lr: float = 1e-3
    train_iters: int = 60
    steps_per_iter: int = 2048
    minibatch_size: int = 256
    gamma: float = 0.99
    lam: float = 0.95
    target_kl: float = 0.015
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    device: str = "cpu"

class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, act_dim)
        )
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def forward(self, obs):
        mu = self.net(obs)
        std = torch.exp(self.log_std)
        return mu, std

class Critic(nn.Module):
    def __init__(self, obs_dim):
        super().__init__()
        self.v = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, obs):
        return self.v(obs).squeeze(-1)

class PPOAgent:
    def __init__(self, cfg: PPOConfig):
        self.cfg = cfg
        self.actor = Actor(cfg.obs_dim, cfg.act_dim).to(cfg.device)
        self.critic = Critic(cfg.obs_dim).to(cfg.device)
        self.pi_opt = optim.Adam(self.actor.parameters(), lr=cfg.pi_lr)
        self.vf_opt = optim.Adam(self.critic.parameters(), lr=cfg.vf_lr)

    def act(self, obs):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.cfg.device)
        with torch.no_grad():
            mu, std = self.actor(obs_t)
        dist = torch.distributions.Normal(mu, std)
        a = dist.sample()
        logp = dist.log_prob(a).sum(-1)
        return a.cpu().numpy(), logp.cpu().numpy()

    def evaluate_actions(self, obs, act):
        mu, std = self.actor(obs)
        dist = torch.distributions.Normal(mu, std)
        logp = dist.log_prob(act).sum(-1)
        entropy = dist.entropy().sum(-1)
        v = self.critic(obs)
        return logp, entropy, v

    def update(self, buf):
        obs = torch.as_tensor(buf['obs'], dtype=torch.float32, device=self.cfg.device)
        act = torch.as_tensor(buf['act'], dtype=torch.float32, device=self.cfg.device)
        adv = torch.as_tensor(buf['adv'], dtype=torch.float32, device=self.cfg.device)
        ret = torch.as_tensor(buf['ret'], dtype=torch.float32, device=self.cfg.device)
        logp_old = torch.as_tensor(buf['logp'], dtype=torch.float32, device=self.cfg.device)

        n = obs.shape[0]
        idxs = np.arange(n)
        for _ in range(10):
            np.random.shuffle(idxs)
            for start in range(0, n, self.cfg.minibatch_size):
                end = start + self.cfg.minibatch_size
                mb = idxs[start:end]
                mb_obs, mb_act, mb_adv, mb_ret, mb_logp_old = obs[mb], act[mb], adv[mb], ret[mb], logp_old[mb]

                new_logp, entropy, v = self.evaluate_actions(mb_obs, mb_act)
                ratio = torch.exp(new_logp - mb_logp_old)
                clip_adv = torch.clamp(ratio, 1 - self.cfg.clip_ratio, 1 + self.cfg.clip_ratio) * mb_adv
                pi_loss = -(torch.min(ratio * mb_adv, clip_adv)).mean() - self.cfg.entropy_coef * entropy.mean()

                v_loss = ((v - mb_ret) ** 2).mean() * self.cfg.value_coef

                self.pi_opt.zero_grad(); pi_loss.backward(); self.pi_opt.step()
                self.vf_opt.zero_grad(); v_loss.backward(); self.vf_opt.step()
