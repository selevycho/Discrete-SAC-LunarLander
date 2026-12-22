import torch
import numpy as np
from environment import env, SEED 
from sac_agent import DiscreteSACAgent
from discrete_sac import select_action

def test():
    device = "mps" if torch.backends.mps.is_available() else "cpu"    
    agent = DiscreteSACAgent(env=env, device=device)
    model_path = "sac_lunar_model.pt" 
    
    try:
        checkpoint = torch.load(model_path, map_location=device)

        if isinstance(checkpoint, dict):
            if 'policy' in checkpoint:
                agent.policy.load_state_dict(checkpoint['policy'])
            elif 'policy_state_dict' in checkpoint:
                agent.policy.load_state_dict(checkpoint['policy_state_dict'])
            else:
                agent.policy.load_state_dict(checkpoint)
        else:
            agent.policy.load_state_dict(checkpoint)
            
        agent.policy.eval() 
        print(f"MODELLLL {model_path} was successfully loaded")
    except Exception as e:
        print(f"MOdell loading error {e}")
        return

    num_tests = 100
    test_rewards = []
    print(f"Running {num_tests} of testt episodes (Deterministic: True)...")

    for i in range(num_tests):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        step_count = 0
        
        while not done:
            state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device)

            if state_tensor.ndim == 1:
                state_tensor = state_tensor.unsqueeze(0)

            with torch.no_grad():
                action = select_action(agent.policy, state_tensor, deterministic=True)
            
            next_state, reward, terminated, truncated, _ = env.step(action)
            state = next_state
            episode_reward += reward
            done = terminated or truncated
            step_count += 1

            
            if step_count > 1000: break

        test_rewards.append(episode_reward)
        print(f"Episode {i+1}: Reward for it = {episode_reward:.2f} | Steps count = {step_count}")

    print("-" * 40)
    avg_score = np.mean(test_rewards)
    print(f"Average result for the test {avg_score:.2f}")
    
    if avg_score >= 200:
        print("Status: SOLVED)")
    elif avg_score >= 0:
        print("Statusss: BETTER THAN WITHOUT TRAINING")
    else:
        print("Status: NEEDS MORE TRAINING")
    print("-" * 40)

if __name__ == "__main__":
    test()