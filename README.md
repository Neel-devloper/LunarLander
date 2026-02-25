# Lunar Lander Reinforcement Learning (DQN)

This project implements a Deep Q-Network (DQN) to solve the [Gymnasium LunarLander-v3](https://gymnasium.farama.org/environments/box2d/lunar_lander/) environment. It uses PyTorch for building and training the neural network that controls the lander.

## Project Overview

The goal is to train an agent to safely land a lunar module on a landing pad. The agent receives rewards for successful landings and penalties for crashing or wasting fuel.

### Key Components:
- **Neural Network (`QNet` / `Network`)**: A simple 2-layer multi-layer perceptron (MLP) with 128 hidden units.
- **Experience Replay (`DataManager`)**: Stores transitions to break correlation between consecutive steps and stabilize training.
- **DQN Algorithm**: Implements Q-learning with target networks and epsilon-greedy exploration.

## File Structure

- `lunarlander training.py`: Main training script for the DQN agent.
- `preview.py`: Evaluation script to run a trained model and visualize its performance in "human" render mode.
- `*.pth`: Pre-trained model weights (e.g., `LunarLander Parameters main.pth`).

## Installation

To run this project, you need Python 3.8+ and the following dependencies:

```bash
pip install gymnasium[box2d] torch numpy
```

*Note: `gymnasium[box2d]` requires `swig` to be installed on your system for the Box2D engine.*

## Usage

### Training the Agent
To start training a new model, run:
```bash
python "lunarlander training.py"
```
This will train the agent for a set number of episodes and save the model parameters to `LunarLander Parameters main.pth`.

### Testing the Agent
To see the trained agent in action, run:
```bash
python preview.py
```
This script loads the pre-trained weights and renders the lunar lander's flight on your screen.

## Model Architecture
- **Input**: 8-dimensional state vector (position, velocity, angle, angular velocity, and leg contact).
- **Hidden Layer**: 128 units with ReLU activation.
- **Output**: 4-dimensional vector representing discrete actions (do nothing, fire left engine, fire main engine, fire right engine).
