import gymnasium as gym
import torch
from torch import nn
import time


class QNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 128)
        self.fc2 = nn.Linear(128, 4)

        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.relu(self.fc1(x)))

model = QNet()
model.train()
params = torch.load('model parameters/LunarLander Parameters main.pth', map_location=torch.device('cpu'))
model.load_state_dict(params)

episodes = 10
total_avg_reward = []

env = gym.make('LunarLander-v3', render_mode='human')

for episode in range(episodes):
    state, _ = env.reset()
    done = False
    total_reward = 0

    while not done:
        state = torch.tensor(state, dtype=torch.float32)
        logits = model.forward(state)
        action = torch.argmax(logits).item()


        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        total_reward += reward

        state = next_state

    print(f'Episode: {episode+1}/{episodes}')
    print(f'Total Episode reward: {total_reward}')

    total_avg_reward.append(total_reward)
    time.sleep(0.3)

print(f'Avg reward: {sum(total_avg_reward) / len(total_avg_reward)}')