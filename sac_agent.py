import numpy as np
import torch
import torch.optim as optim
from collections import namedtuple
import itertools
import time as time_module
from typing import Optional, Dict, List

from discrete_sac import (
    DiscreteCritic,
    DiscreteActor,
    update_critics_discrete,
    update_actor_discrete,
    update_temperature_discrete,
    select_action,
    polyak_update,
)
from replay_buffer import ReplayBuffer

EpisodeStats = namedtuple(
    "Stats", ["episode_lengths", "episode_rewards", "episode_times"]
)

class DiscreteSACAgent:
    def __init__(
        self,
        env,
        gamma: float = 0.99,
        lr: float = 3e-4,
        batch_size: int = 64,
        tau: float = 0.005,
        buffer_size: int = 100_000,
        target_entropy: float = None,
        device: str = "mps" if torch.backends.mps.is_available() else "cpu"
    ):
        self.device = torch.device(device)
        self.env = env
        self.gamma = gamma
        self.batch_size = batch_size
        self.tau = tau

        self.obs_dim = env.observation_space.shape[0]
        self.num_actions = env.action_space.n

        if target_entropy is None:
            self.target_entropy = 0.83 * np.log(self.num_actions)
        else:
            self.target_entropy = target_entropy

        self.buffer = ReplayBuffer(self.obs_dim, buffer_size, self.device)
        self.q1 = DiscreteCritic(self.obs_dim, self.num_actions).to(self.device)
        self.q2 = DiscreteCritic(self.obs_dim, self.num_actions).to(self.device)
        
        self.q1_target = DiscreteCritic(self.obs_dim, self.num_actions).to(self.device)
        self.q2_target = DiscreteCritic(self.obs_dim, self.num_actions).to(self.device)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())


        self.policy = DiscreteActor(self.obs_dim, self.num_actions).to(self.device)
        self.q1_optimizer = optim.Adam(self.q1.parameters(), lr=lr)
        self.q2_optimizer = optim.Adam(self.q2.parameters(), lr=lr)
        self.policy_optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=lr)
        
        self.update_stats_history: List[Dict] = []

    def train(
        self,
        num_episodes: int,
        initial_random_steps: int = 5000,
        verbose: bool = True,
        log_frequency: Optional[int] = 10,
    ) -> EpisodeStats:
        stats = EpisodeStats(
            episode_lengths=np.zeros(num_episodes),
            episode_rewards=np.zeros(num_episodes),
            episode_times=np.zeros(num_episodes),
        )

        total_steps = 0

        for i_episode in range(num_episodes):
            episode_start_time = time_module.time()
            obs, _ = self.env.reset()
            episode_reward = 0
            episode_length = 0

            for t in itertools.count():
                if total_steps < initial_random_steps:
                    action = self.env.action_space.sample()
                else:
                    state_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
                    action = select_action(self.policy, state_tensor, deterministic=False)

                next_obs, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated

                self.buffer.store(
                    torch.as_tensor(obs, dtype=torch.float32, device=self.device),
                    torch.as_tensor(action, dtype=torch.long, device=self.device),
                    torch.as_tensor(reward, dtype=torch.float32, device=self.device),
                    torch.as_tensor(next_obs, dtype=torch.float32, device=self.device),
                    torch.as_tensor(terminated, dtype=torch.bool, device=self.device),
                )

                episode_reward += reward
                episode_length += 1
                total_steps += 1

                if self.buffer.size >= self.batch_size and total_steps >= initial_random_steps:
                    upd_info = self._update_networks()
                    if total_steps % 5 == 0:
                        self.update_stats_history.append(upd_info)

                if done: break
                obs = next_obs

            stats.episode_rewards[i_episode] = episode_reward
            stats.episode_lengths[i_episode] = episode_length
            stats.episode_times[i_episode] = time_module.time() - episode_start_time

            if verbose and (i_episode + 1) % log_frequency == 0:
                avg_reward = np.mean(stats.episode_rewards[max(0, i_episode-9):i_episode+1])
                print(f"Episode {i_episode+1} | Reward: {episode_reward:.1f} | Avg(10): {avg_reward:.1f} | Steps: {total_steps}")

        return stats

    def _update_networks(self) -> Dict:
        obs, action, reward, next_obs, done, indices, weights = self.buffer.sample(self.batch_size)

        q1_loss, q2_loss, td_errors = update_critics_discrete(
            self.q1, self.q1_target, self.q1_optimizer,
            self.q2, self.q2_target, self.q2_optimizer,
            self.policy, self.log_alpha, self.gamma,
            obs, action, reward, next_obs, done,
            weights=weights
        )

        if torch.is_tensor(td_errors):
            safe_errors = td_errors.detach().cpu().numpy()
        else:
            safe_errors = td_errors

        self.buffer.update_priorities(indices, safe_errors)
        actor_loss, entropy = update_actor_discrete(
            self.q1, self.q2, self.policy, self.policy_optimizer, self.log_alpha, obs
        )
        alpha_loss = update_temperature_discrete(
            self.policy, self.log_alpha, self.target_entropy, self.alpha_optimizer, obs
        )

        polyak_update(self.q1.parameters(), self.q1_target.parameters(), self.tau)
        polyak_update(self.q2.parameters(), self.q2_target.parameters(), self.tau)

        return {
            "q_loss": (q1_loss + q2_loss) / 2.0,
            "actor_loss": actor_loss,
            "alpha": self.log_alpha.exp().item(),
            "entropy": entropy,
            "avg_td_error": np.mean(safe_errors),
            "avg_q": 0.0 # Now nottttt
        }

    def save(self, filename):
        checkpoint = {
            'policy_state_dict': self.policy.state_dict(),
            'q1_state_dict': self.q1.state_dict(),
            'q2_state_dict': self.q2.state_dict(),
            'log_alpha': self.log_alpha,
        }
        
        torch.save(checkpoint, filename)
        print(f"Model saved: {filename}")