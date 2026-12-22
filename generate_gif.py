import torch
import numpy as np
import gymnasium as gym
import imageio
from environment import set_seed, SEED, GRAVITY, ISCONTINUOUS, ENV_NAME
from sac_agent import DiscreteSACAgent

def save_landing_gif(model_path, output_name="lunar_lander_mission.gif"):
    env = gym.make(ENV_NAME, continuous=ISCONTINUOUS, gravity=GRAVITY, render_mode="rgb_array")
    set_seed(env, SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    agent = DiscreteSACAgent(env, device=device)
    
    print(f"Loading model from {model_path}...")
    checkpoint = torch.load(model_path, map_location=device)
    agent.policy.load_state_dict(checkpoint['policy_state_dict'])
    agent.policy.eval()

    frames = []
    obs, _ = env.reset(seed=SEED)
    done = False
    total_reward = 0
     
    while not done:
        frame = env.render()
        frames.append(frame)
        state_t = torch.as_tensor(obs, dtype=torch.float32, device=device)

        with torch.no_grad():
            action_probs = agent.policy(state_t)
            action = torch.argmax(action_probs).item()
            
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        done = terminated or truncated

    env.close()
    
    print(f"FiNished with reward: {total_reward:.2f}")
    print(f"Saving GIF as {output_name}...")
    imageio.mimsave(output_name, frames, fps=30)
    print("Successfully saved...")

if __name__ == "__main__":
    save_landing_gif("sac_lunar_model.pt")