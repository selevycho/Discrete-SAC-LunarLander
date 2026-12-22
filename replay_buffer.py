import torch
import numpy as np

class ReplayBuffer:
    def __init__(self, state_dim, max_size, device, alpha=0.6):
        self.max_size = max_size
        self.alpha = alpha
        self.device = device
        self.ptr = 0
        self.size = 0

        self.states = torch.zeros((max_size, state_dim), device=device)
        self.actions = torch.zeros((max_size, 1), dtype=torch.long, device=device)
        self.rewards = torch.zeros((max_size, 1), device=device)
        self.next_states = torch.zeros((max_size, state_dim), device=device)
        self.dones = torch.zeros((max_size, 1), device=device)
        
        self.priorities = np.zeros((max_size,), dtype=np.float32)

    def store(self, state, action, reward, next_state, done):
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = done

        self.priorities[self.ptr] = max(self.priorities.max(), 1.0) if self.size > 0 else 1.0
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size, beta=0.4):
        prios = self.priorities[:self.size]
        probs = prios ** self.alpha
        probs /= probs.sum()

        indices = np.random.choice(self.size, batch_size, p=probs)
        
        weights = (self.size * probs[indices]) ** (-beta)
        weights /= weights.max()
        weights = torch.tensor(weights, device=self.device, dtype=torch.float32)

        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices],
            indices,                                
            weights
        )

    def update_priorities(self, indices, errors):
        errors = np.array(errors).flatten()
        for idx, error in zip(indices, errors):
            self.priorities[idx] = abs(error) + 1e-6