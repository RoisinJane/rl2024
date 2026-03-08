import utils.common_utils as cu
import torch
import numpy as np
import torch.nn.functional as F
import copy
from pathlib import Path

from .agent_base import BaseAgent
from .ddpg_utils import (
    Policy,
    Critic,
    ReplayBuffer,
    soft_update_params
)
from .ddpg_agent import DDPGAgent


def to_numpy(tensor):
    """Convert PyTorch tensor to a flattened NumPy array."""
    return tensor.cpu().numpy().flatten()


class DDPGExtension(DDPGAgent):
    """
    Extended DDPG agent with Self Imitation Learning (SIL).
    SIL improves learning by leveraging experiences with positive rewards.
    """

    def __init__(self, config=None):
        super().__init__(config)  # Correctly call parent class constructor
        self.device = self.cfg.device
        self.name = "ddpg_extension"

        # SIL Parameters
        self.sil_alpha = 0.1  # SIL loss scaling factor
        self.sil_reward_threshold = 0.0  # Only positive rewards are considered for SIL

        # Ensure the model directory exists for saving/loading models
        self.model_dir = Path(self.logging_dir) / "model"
        self.model_dir.mkdir(parents=True, exist_ok=True)

        # In-memory logs to store average returns
        self.logs = {'average_return': []}
        print("DDPGExtension initialized with Self Imitation Learning (SIL).")

    def _sil_update(self, batch):
        """Perform Self Imitation Learning (SIL) update for the Q-network."""
        # Mask transitions with positive rewards
        mask = batch.reward.squeeze() > self.sil_reward_threshold
        if mask.sum() == 0:
            return  # No SIL update if there are no positive rewards

        # Filter experiences with positive rewards
        state = batch.state[mask]
        action = batch.action[mask]
        reward = batch.reward[mask]
        next_state = batch.next_state[mask]
        not_done = batch.not_done[mask]

        # Compute target Q-values using the Bellman equation
        with torch.no_grad():
            next_action = self.pi_target(next_state)
            q_target = reward + self.gamma * self.q_target(next_state, next_action) * not_done

        # Compute current Q-values
        q_value = self.q(state, action)

        # SIL loss: minimize the Q-value prediction error
        sil_loss = F.mse_loss(q_value, q_target)

        # Optimize the critic network
        self.q_optim.zero_grad()
        sil_loss.backward()
        self.q_optim.step()

    def train_iteration(self):
        """Train the agent for one iteration and log average reward."""
        reward_sum, timesteps, done = 0, 0, False
        obs, _ = self.env.reset()

        while not done:
            # Choose an action
            if self.buffer_ptr < self.random_transition:
                action = torch.rand(self.action_dim)
            else:
                action, _ = self.get_action(obs)

            # Take the action and observe the next state and reward
            next_obs, reward, done, _, _ = self.env.step(to_numpy(action))

            # Record the transition in the replay buffer
            done_bool = float(done)
            self.record(obs, action, next_obs, reward, done_bool)

            # Update the observation and counters
            obs = next_obs.copy()
            timesteps += 1
            reward_sum += reward

            # Stop the episode if maximum steps are reached
            if timesteps >= self.max_episode_steps:
                done = True

        # Perform SIL update after collecting transitions
        if self.buffer_ptr > self.random_transition:
            batch = self.buffer.sample(self.batch_size, device=self.device)
            self._sil_update(batch)  # Update using SIL

        # Perform standard DDPG update
        self.update()

        # Log average reward
        self.logs['average_return'].append(reward_sum)

        return {
            "episode_length": timesteps,
            "ep_reward": reward_sum
        }

    def update(self):
        """Perform the standard DDPG update for actor and critic networks."""
        if self.buffer_ptr > self.random_transition:
            super().update()  # Call parent class update

    @torch.no_grad()
    def get_action(self, observation, evaluation=False):
        """Select an action using the current policy. Add exploration noise during training."""
        # Add batch dimension if needed
        if observation.ndim == 1:
            observation = observation[None]

        # Convert observation to PyTorch tensor
        observation = torch.from_numpy(observation).float().to(self.device)

        # Predict action using the current policy
        action = self.pi(observation)

        # Add exploration noise during training
        if not evaluation:
            expl_noise = torch.normal(0, 0.1, size=action.shape).to(self.device)
            action += expl_noise

        return action.squeeze(0), {}

    def save_model(self):
        """Save model parameters to file."""
        filepath = self.model_dir / f"model_parameters_{self.seed}.pt"
        torch.save({
            'q': self.q.state_dict(),
            'q_target': self.q_target.state_dict(),
            'pi': self.pi.state_dict(),
            'pi_target': self.pi_target.state_dict()
        }, filepath)
        print(f"Model saved to {filepath}")

    def load_model(self):
        """Load model parameters from file."""
        filepath = self.model_dir / f"model_parameters_{self.seed}.pt"
        if not filepath.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        d = torch.load(filepath)
        self.q.load_state_dict(d['q'])
        self.q_target.load_state_dict(d['q_target'])
        self.pi.load_state_dict(d['pi'])
        self.pi_target.load_state_dict(d['pi_target'])
        print(f"Model loaded from {filepath}")