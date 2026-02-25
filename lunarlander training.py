import gymnasium as gym
import torch
from torch.optim import Adam
from torch import nn
import random
import time
from collections import deque
import numpy as np
import matplotlib.pyplot as plt



class Network(nn.Module):
    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(8, 128)
        self.fc2 = nn.Linear(128, 4)

        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.fc1(x))
        x = self.fc2(x)

        return x


class DataManager:
    """
    This will manage the data.
    Store all the actions in the memory, then pick random ones (batch), then use the magic sauce
    """
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def add(self, state, next_state, reward, done, action):
        self.memory.append(
            (state, next_state, reward, done, action)
        )

    def sample(self, batch_size: int):
        batch = random.sample(self.memory, batch_size)

        state, next_state, reward, done, action = zip(*batch)

        return (
            torch.FloatTensor(np.array(state)),
            torch.FloatTensor(np.array(next_state)),
            torch.FloatTensor(reward),
            torch.FloatTensor(done),
            torch.LongTensor(action)
        )

    def __len__(self):
        return len(self.memory)



def train(episodes,batch_size, gamma, loss_fn, model, LR, epsilon_start, target_model):
    optimizer = Adam(model.parameters(), lr=LR)
    min_mem_len = 10 * batch_size
    epsilon_min = 0.05
    epsilon_decay = 0.995
    epsilon = epsilon_start

    # epsilon meaning % of times it will explore the environment

    env = gym.make('LunarLander-v3')
    data_manager = DataManager(capacity=100000)# 100k

    episode_rewards = []

    for episode in range(episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0

        # 1 episode
        while not done:
            state = torch.tensor(state, dtype=torch.float32) # convert to tensor

            if random.random() > epsilon:
                # USE THE BRAIN
                logits = model.forward(state.unsqueeze(0))
                action = torch.argmax(logits).item()
            else:
                # explore
                action = env.action_space.sample()


            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward

            data_manager.add(
                state=state,
                next_state=next_state,
                reward=reward,
                done=done,
                action=action

            )

            state = next_state

            # magic sauce only if memory length > minium memory length
            if data_manager.__len__() >= min_mem_len:
                batch = data_manager.sample(batch_size)

                states, next_states, rewards, dones, actions = batch
                next_states = torch.tensor(next_states, dtype=torch.float32) # change dtype

                # get future preds
                with torch.no_grad():
                    future_logits = target_model.forward(next_states)
                    future_predicted_reward = torch.max(future_logits, dim=1).values

                # get the target
                targets = rewards + (gamma * future_predicted_reward * (1 - dones))

                # get pred vals
                q_vals = model.forward(states)
                predicted_reward = q_vals.gather(1, actions.unsqueeze(1)).squeeze(1)

                loss = loss_fn(predicted_reward, targets)


                # ---magic sauce---
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

                # update target network
                # update each weight/bias
                # 5%
                tau = 0.005 # how much the target network's weight should adapt to the policy network's weights

                for target_param, model_param in zip(target_model.parameters(), model.parameters()):
                    new_param = (tau * model_param.data) + ((1 - tau) * target_param.data)
                    target_param.data.copy_(new_param)

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        episode_rewards.append(total_reward)

        if (episode + 1) % 10 == 0:
            print(f'Ep: {episode + 1} | Epsilon: {epsilon:.2f} | Reward: {total_reward:.2f}')

    return model.state_dict(), episode_rewards


parameters, rewards = train(
    episodes=10000,
    batch_size=64,
    gamma=0.99,
    loss_fn=nn.MSELoss(),
    model=Network(),
    LR=0.001,
    epsilon_start=1,
    target_model=Network()
)

torch.save(parameters, 'model parameters/LunarLander Parameters main.pth')

# Plotting the learning curve
plt.figure(figsize=(10, 5))
plt.plot(rewards)
plt.title('Lunar Lander Learning Curve')
plt.xlabel('Episode')
plt.ylabel('Rewards')
plt.grid(True)
plt.savefig('learning_curve.png')
print('Learning curve saved as learning_curve.png')

