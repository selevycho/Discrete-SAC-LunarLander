import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import Tuple, Optional, Iterable

def layer_init(layer: nn.Linear, std: float=np.sqrt(2), bias_const: float=0.0) -> nn.Linear:
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)

    return layer

def update_critics_discrete(
    q1: nn.Module, 
    q1_target: nn.Module, 
    q1_opt: optim.Optimizer,
    q2: nn.Module, 
    q2_target: nn.Module, 
    q2_opt: optim.Optimizer,
    policy: nn.Module, 
    log_alpha: torch.Tensor, 
    gamma: float,
    obs: torch.Tensor, 
    action: torch.Tensor, 
    reward: torch.Tensor, 
    next_obs: torch.Tensor, 
    done: torch.Tensor,
    weights: Optional[torch.Tensor] = None
) -> Tuple[float, float, torch.Tensor]:
    with torch.no_grad():
        next_probs = policy(next_obs)
        next_log_probs = torch.log(next_probs + 1e-8)
        next_q1 = q1_target(next_obs)
        next_q2 = q2_target(next_obs)
        next_q_min = torch.min(next_q1, next_q2)
        
        alpha = log_alpha.exp()
        next_v = (next_probs * (next_q_min - alpha * next_log_probs)).sum(dim=-1, keepdim=True)
        target_q = reward + (1 - done.float()) * gamma * next_v

    action_indexed = action.view(-1, 1).long() 
    current_q1 = q1(obs).gather(1, action_indexed)
    current_q2 = q2(obs).gather(1, action_indexed)

    td_error1 = current_q1 - target_q
    td_error2 = current_q2 - target_q
    combined_errors = (torch.abs(td_error1) + torch.abs(td_error2)) / 2.0

    if weights is None:
        weights = torch.ones_like(combined_errors)

    q1_loss = (weights * F.smooth_l1_loss(current_q1, target_q, reduction="none")).mean()
    q2_loss = (weights * F.smooth_l1_loss(current_q2, target_q, reduction="none")).mean()

    for q, opt, loss in [(q1, q1_opt, q1_loss), (q2, q2_opt, q2_loss)]:
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(q.parameters(), 1.0)
        opt.step()

    return q1_loss.item(), q2_loss.item(), combined_errors.detach()

def update_actor_discrete(
    q1: nn.Module, 
    q2: nn.Module, 
    policy: nn.Module, 
    policy_opt: optim.Optimizer, 
    log_alpha: torch.Tensor, 
    obs: torch.Tensor
) -> Tuple[float, float]:
    probs = policy(obs)
    log_probs = torch.log(probs + 1e-8)
    
    with torch.no_grad():
        q_min = torch.min(q1(obs), q2(obs))
        
    alpha = log_alpha.exp()
    policy_loss = (probs * (alpha * log_probs - q_min)).sum(dim=-1).mean()
    entropy = -(probs * log_probs).sum(dim=-1).mean()

    policy_opt.zero_grad()
    policy_loss.backward()
    nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    policy_opt.step()
    
    return policy_loss.item(), entropy.item()

def update_temperature_discrete(
    policy: nn.Module, 
    log_alpha: torch.Tensor, 
    target_entropy: float, 
    alpha_opt: optim.Optimizer, 
    obs: torch.Tensor
) -> float: 
    with torch.no_grad():
        probs = policy(obs)
        log_probs = torch.log(probs + 1e-8)
        entropy = -(probs * log_probs).sum(dim=-1)

    alpha_loss = -(log_alpha.exp() * (entropy - target_entropy).detach()).mean()
    alpha_opt.zero_grad()
    alpha_loss.backward()
    alpha_opt.step()
    
    return alpha_loss.item()

def select_action(policy: nn.Module, state: torch.Tensor, deterministic: bool = False) -> int:
    with torch.no_grad():
        if state.dim() == 1: 
            state = state.unsqueeze(0)
            
        probs = policy(state)

        if deterministic:
            return torch.argmax(probs, dim=-1).item()
        
        return torch.distributions.Categorical(probs).sample().item()

def polyak_update(
    params: Iterable[nn.Parameter], 
    target_params: Iterable[nn.Parameter], 
    tau: float
) -> None:
    with torch.no_grad():
        for p, tp in zip(params, target_params):
            tp.data.copy_(tau * p.data + (1 - tau) * tp.data)


class DiscreteCritic(nn.Module):
    def __init__(self, obs_dim: int, num_actions: int):
        super(DiscreteCritic, self).__init__()

        self.fc1 = layer_init(nn.Linear(obs_dim, 256))
        self.fc2 = layer_init(nn.Linear(256, 256))
        self.fc3 = layer_init(nn.Linear(256, num_actions), std=1.0)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))

        return self.fc3(x)

class DiscreteActor(nn.Module):
    def __init__(self, obs_dim: int, num_actions: int):
        super(DiscreteActor, self).__init__()

        self.fc1 = layer_init(nn.Linear(obs_dim, 256))
        self.fc2 = layer_init(nn.Linear(256, 256))
        self.fc3 = layer_init(nn.Linear(256, num_actions), std=0.01)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        logits = self.fc3(x)

        return F.softmax(logits, dim=-1)