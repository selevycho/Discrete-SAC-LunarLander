# Discrete SAC for LunarLander-v3

A Soft Actor-Critic (SAC) agent for discrete actions that learns to land in the Gymnasium environment [LunarLander-v3](https://gymnasium.farama.org/environments/box2d/lunar_lander/).

**Result:** average reward of about 260. The environment counts as solved at 200.

<img src="results/lunar_lander_mission.gif" width="420">
<img src="results/report_SAC_S55_B512_1770254051.png" width="420">
<img src="results/report_SAC_S55_B512_1770261285.png" width="420">

## About

This was a group project (Group 3) in the Reinforcement Learning Lab course at the University of Freiburg, winter semester 2025/26. The code in this repository is my own implementation, written for that project.

## Method

SAC trains a policy to maximise reward and entropy together, which keeps exploration going. The original algorithm is for continuous actions. The discrete version outputs a probability for every action, so expected values are computed directly over all actions.

Reference: P. Christodoulou, [Soft Actor-Critic for Discrete Action Settings](https://arxiv.org/abs/1910.07207), 2019.

## Usage

```bash
git clone https://github.com/selevycho/Discrete-SAC-LunarLander.git
cd Discrete-SAC-LunarLander
pip install -r requirements.txt
python main.py
```

Run `main.py` first: it trains the agent and saves the model. Then `test_sac_agent.py` evaluates it and `generate_gif.py` renders a landing.

## Project structure

| File | Purpose |
|---|---|
| `main.py` | Entry point for training |
| `sac_agent.py`, `discrete_sac.py` | Agent and actor-critic networks |
| `replay_buffer.py` | Replay buffer |
| `environment.py` | Environment settings |
| `test_sac_agent.py` | Evaluation of the trained agent |
| `plotting_light.py`, `plotting_dark.py` | Training plots, light or dark background |
| `generate_gif.py` | GIF of a landing |
| `results/valid_params.txt` | Parameter sets that work for the given seed |
| `results/` | Saved results |
