import torch
import torch.nn as nn
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
import json
import tqdm
import random
import os
import itertools

class CosineActivation(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return torch.cos(x)

class Estimator(object):
    def __init__(self, state_dim=4, action_dim=2, hidden_dim=100, lr=0.0001, activation='cos'):
        if activation == 'cos':
            activation_fn = CosineActivation()
        elif activation == 'sigmoid':
            activation_fn = torch.nn.Sigmoid()
        elif activation == 'tanh':
            activation_fn = torch.nn.Tanh()

        self.criterion = torch.nn.MSELoss()
        
        self.model = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            activation_fn,
            nn.Linear(hidden_dim, action_dim)
        )
        
        self._initialize_weights_and_bias(state_dim, hidden_dim)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def _initialize_weights_and_bias(self, state_dim=4, hidden_dim=100):
        for i in range(state_dim):
            torch.nn.init.normal_(self.model[0].weight[i], mean=0, std=np.sqrt((i+1) * 0.5))
        torch.nn.init.uniform_(self.model[0].bias, a=0, b=2 * np.pi)
        
    def update(self, state, y):
        y_pred = self.model(torch.Tensor(state))
        
        if not isinstance(y, torch.Tensor):
            y = torch.Tensor(y)
            
        loss = self.criterion(y_pred, y)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def predict(self, state):
        with torch.no_grad():
            if self.model is None:
                return np.zeros((2,))
            return self.model(torch.Tensor(state))


def select_action(state, epsilon, model, env):
    if random.random() < epsilon:
        action = env.action_space.sample()
    else:
        q_values = model.predict(state)
        action = torch.argmax(q_values).item()
    return action
            

def q_learning(
    env,
    model,
    episodes,
    decay=False,
    gamma=0.9,
    epsilon=0.1,
    eps_decay=0.99,
):
    total_reward = []
    total_loss = []

    for episode in tqdm.tqdm(range(episodes)):
        state, _ = env.reset()
        done = False
        episode_reward = 0

        while not done:
            action = select_action(state, epsilon, model, env)
            
            step_res = env.step(action)
            next_state, reward, terminated, truncated, _ = step_res
            done = terminated or truncated
            episode_reward += reward

            q_values = model.predict(state)

            if done:
                q_values_target = q_values.clone() 
                q_values_target[action] = reward
                
                loss = model.update(state, q_values_target)
                total_loss.append(loss)
                break
            
            q_values_next = model.predict(next_state)
            
            q_values_target = q_values.clone()
            q_values_target[action] = reward + gamma * torch.max(q_values_next).item()
            
            loss = model.update(state, q_values_target)
            total_loss.append(loss)

            state = next_state

        if decay:
            epsilon = max(epsilon * eps_decay, 0.001)

        total_reward.append(episode_reward)

    return total_reward, total_loss


def moving_average_with_variance(data, window_size=50):
    if len(data) < window_size:
        return [], [], []
    
    indices = np.arange(window_size - 1, len(data))
    means = []
    upper_bounds = []
    lower_bounds = []
    
    for i in range(window_size - 1, len(data)):
        window = data[i - window_size + 1 : i + 1]
        mean_val = np.mean(window)
        std_val = np.std(window)
        means.append(mean_val)
        upper_bounds.append(mean_val + std_val)
        lower_bounds.append(mean_val - std_val)
    
    return indices, means, [lower_bounds, upper_bounds]


if __name__ == '__main__':
    os.makedirs('dumps', exist_ok=True)

    # ---------------------------------------------------------
    # GENERATE 54 EXPERIMENTS DYNAMICALLY
    # ---------------------------------------------------------
    activations = ['cos', 'sigmoid', 'tanh']
    learning_rates = [0.001, 0.0005, 0.0001]
    epsilons = [0.0, 0.1, 0.2]
    decays = [False, True]

    experiments = []
    # itertools.product gives us every possible combination of the lists above
    for count, (act, lr, eps, dec) in enumerate(itertools.product(activations, learning_rates, epsilons, decays), 1):
        experiments.append({
            'name': f'Exp{count:02d}_{act}_lr{lr}_eps{eps}_dec{dec}',
            'activation': act,
            'lr': lr,
            'epsilon': eps,
            'decay': dec,
            'eps_decay': 0.99
        })

    for i, spec in enumerate(experiments):
        print(f"\n--- Running Experiment {i+1}/{len(experiments)}: {spec['name']} ---")
        
        env = gym.make("CartPole-v1", max_episode_steps=100)
        env.reset(seed=42)

        episodes = 1000
        gamma = 1.0
        
        estimator = Estimator(
            state_dim = env.observation_space.shape[0],
            action_dim = env.action_space.n,
            hidden_dim = 100,
            lr = spec['lr'],
            activation=spec['activation']
        )
        
        reward, total_loss = q_learning(
            env,
            estimator,
            episodes,
            gamma = gamma,
            epsilon = spec['epsilon'],
            decay = spec['decay'],
            eps_decay = spec['eps_decay']
        )
        
        env.close()

        # Save the JSON dump with the clean sequential name
        json_path = f'dumps/{spec["name"]}.json'
        
        with open(json_path, 'wt') as f:
            json.dump({
                'reward': reward,
                'total_loss': total_loss,
                'spec': spec
                }, f)
                
        # Generate the plot
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=False)
        plot_title = f"{spec['name']} | Act={spec['activation']}, LR={spec['lr']}, Eps={spec['epsilon']}, Decay={spec['decay']}"
        fig.suptitle(plot_title, fontsize=11)

        x_reward, reward_mean, reward_var = moving_average_with_variance(np.array(reward), window_size=50)
        ax1.plot(x_reward, reward_mean, color='blue', label='Moving Avg (50 episodes)')
        ax1.fill_between(x_reward, reward_var[0], reward_var[1], alpha=0.3, color='blue')
        ax1.set_ylabel('Total Reward')
        ax1.set_title('Moving Average of Total Reward')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        x_loss, loss_mean, loss_var = moving_average_with_variance(np.array(total_loss), window_size=500)
        ax2.plot(x_loss, loss_mean, color='red', label='Moving Avg (500 steps)')
        ax2.fill_between(x_loss, loss_var[0], loss_var[1], alpha=0.3, color='red')
        ax2.set_xlabel('Steps')
        ax2.set_ylabel('Total Loss')
        ax2.set_title('Moving Average of Total Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        
        png_path = f'dumps/{spec["name"]}.png'
        plt.savefig(png_path, dpi=150)
        plt.close() 
        
        print(f"Saved plot to {png_path}")

    print("\nAll 54 experiments finished successfully!")