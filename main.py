import torch
import numpy as np
from environment import env, SEED 
from sac_agent import DiscreteSACAgent
from plotting_light import plot_elite_dashboard
import time as time_module

def main():
    NUM_EPISODES = 1000 
    DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
    
    print(f"Initializing...")
    print(f"Device: {DEVICE} | Environment Seed: {SEED}")

    agent = DiscreteSACAgent(
        env=env,
        lr=3e-4,
       batch_size=512, 
    tau=0.003,
    target_entropy=0.7,
    buffer_size=150000,
    device=DEVICE
    )

    print("Training Process Started....")
    stats = agent.train(
        num_episodes=NUM_EPISODES,
        initial_random_steps=5000,
        log_frequency=10
    )

    rewards = np.array(stats.episode_rewards)
    final_avg = np.mean(rewards[-100:])
    
    print("\n" + "="*40)
    print(f"Performance Report:")
    print(f"Final Average (100 eps): {final_avg:.2f}")
    print(f"Status: {'SOLVED' if final_avg >= 200 else 'FAILED'}")
    print("="*40)
    print("Generating Diagnostics Dashboard...")
    unique_id = f"SAC_S{SEED}_B{agent.batch_size}_{int(time_module.time())}"  
    plot_elite_dashboard(stats, agent.update_stats_history, save_name=f"report_{unique_id}.png")

    model_name = "sac_lunar_model.pt"
    agent.save(model_name)

if __name__ == "__main__":
    main()