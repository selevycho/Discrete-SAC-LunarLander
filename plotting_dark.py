import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

def plot_elite_dashboard(stats, update_history, save_name="elite_report.png"):
    plt.style.use('dark_background')
    sns.set_context("paper", font_scale=1.2)
    
    df = pd.DataFrame(update_history)
    rewards = np.array(stats.episode_rewards)
    lengths = np.array(stats.episode_lengths)
    
    fig, axs = plt.subplots(3, 3, figsize=(24, 18))
    fig.patch.set_facecolor('#0b0c10')
    colors = ["#66fcf1", "#45a29e", "#c5c6c7", "#ec407a", "#ffca28"]

    def style_ax(ax, title):
        ax.set_title(title, fontsize=16, color='#66fcf1', fontweight='bold', pad=15)
        ax.set_facecolor('#1f2833')
        ax.grid(True, alpha=0.1, color='white')
        for spine in ax.spines.values():
            spine.set_color('#45a29e')

    # 1. EPISODE REWARDS
    style_ax(axs[0, 0], "MISSION SUCCESS (REWARDS)")
    axs[0, 0].fill_between(range(len(rewards)), rewards, color=colors[0], alpha=0.1)
    axs[0, 0].plot(rewards, alpha=0.3, color=colors[0], label='Raw Data')
    if len(rewards) > 15:
        smooth = np.convolve(rewards, np.ones(15)/15, mode='valid')
        axs[0, 0].plot(range(14, len(rewards)), smooth, color='#ffffff', linewidth=3, label='Trend')
    axs[0, 0].axhline(y=200, color='#ff4c4c', linestyle='--', linewidth=2, label='Solved')
    axs[0, 0].legend(facecolor='#1f2833', edgecolor=colors[1])

    # 2. FLIGHT EFFICIENCY (STEPS)
    style_ax(axs[0, 1], "FLIGHT DURATION (STEPS)")
    sns.lineplot(data=lengths, ax=axs[0, 1], color="#9575cd", linewidth=2)
    axs[0, 1].set_ylabel("Steps")

    # 3. CRITIC STABILITY (Q-LOSS)
    style_ax(axs[0, 2], "CRITIC NETWORK STABILITY")
    axs[0, 2].plot(df['q_loss'], color=colors[3], alpha=0.8)
    axs[0, 2].set_yscale('log')
    axs[0, 2].set_ylabel("Log Loss")

    # 4. POLICY ENTROPY (EXPLORATION)
    style_ax(axs[1, 0], "STRATEGY ENTROPY")
    axs[1, 0].plot(df['entropy'], color="#81c784", linewidth=2)
    axs[1, 0].fill_between(range(len(df)), df['entropy'], color="#81c784", alpha=0.1)

    # 5. AGENT CONFIDENCE (AVG Q-VALUES)
    style_ax(axs[1, 1], "AGENT CONFIDENCE (EXPECTED Q)")
    axs[1, 1].plot(df['avg_q'], color=colors[4], linewidth=2)
    axs[1, 1].set_ylabel("Q-Value")

    # 6. CURIOSITY DECAY (ALPHA)
    style_ax(axs[1, 2], "ALPHA TEMPERATURE (CURIOSITY)")
    axs[1, 2].plot(df['alpha'], color="#ff8a65", linewidth=2)
    axs[1, 2].set_yscale('log')

    # 7. SUCCESS RATE % (ROBUSTNESS)
    style_ax(axs[2, 0], "SUCCESS RATE % (WINDOW 50)")
    success = (rewards > 200).astype(float)
    if len(success) > 50:
        rate = np.convolve(success, np.ones(50)/50, mode='valid') * 100
        axs[2, 0].plot(range(49, len(success)), rate, color=colors[0], linewidth=4)
        axs[2, 0].fill_between(range(49, len(success)), rate, color=colors[0], alpha=0.2)
    axs[2, 0].set_ylim(0, 105)

    # 8. TD-ERROR DYNAMICS
    style_ax(axs[2, 1], "LEARNING SURPRISE (TD-ERROR)")
    axs[2, 1].plot(df['avg_td_error'], color="#4fc3f7", alpha=0.6)

    # 9. PERFORMANCE DISTRIBUTION
    style_ax(axs[2, 2], "REWARD DENSITY")
    sns.kdeplot(rewards, fill=True, color=colors[0], ax=axs[2, 2], bw_adjust=0.5)
    axs[2, 2].axvline(x=200, color='#ff4c4c', linestyle='--')

    plt.suptitle(f"DEEP REINFORCEMENT LEARNING DIAGNOSTICS\nSAC AGENT - LUNAR LANDER MISSION", 
                 fontsize=28, color='white', fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    plt.savefig(save_name, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Dashboard saved as: {save_name}")