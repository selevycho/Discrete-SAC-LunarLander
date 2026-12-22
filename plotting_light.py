import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from matplotlib.gridspec import GridSpec

def plot_elite_dashboard(stats, update_history, save_name="elite_v3_report.png"):
    sns.set_theme(style="white", palette="muted")
    plt.rcParams['font.family'] = 'sans-serif'
    
    df = pd.DataFrame(update_history)
    rewards = np.array(stats.episode_rewards)
    lengths = np.array(stats.episode_lengths)
    
    fig = plt.figure(figsize=(24, 18), facecolor='#F8F9FA')
    gs = GridSpec(4, 3, figure=fig, hspace=0.4, wspace=0.25)

    fig.suptitle("LUNAR LANDER V3: DEEP REINFORCEMENT LEARNING DIAGNOSTICS", 
                 fontsize=28, fontweight='bold', color='#2D3436', y=0.96)

    def style_axis(ax, title, color):
        ax.set_title(title, fontsize=14, fontweight='bold', pad=15, color='#2D3436')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.set_facecolor('white')

    # 1. Main Reward Curve (Big Plot)
    ax0 = fig.add_subplot(gs[0, 0:2])
    ax0.fill_between(range(len(rewards)), rewards, color='#74B9FF', alpha=0.2)
    ax0.plot(rewards, color='#0984E3', alpha=0.4, label='Raw Reward')                       
    if len(rewards) > 10:
        smooth = pd.Series(rewards).rolling(window=10).mean()                   
        ax0.plot(smooth, color='#0984E3', linewidth=3, label='Avg Reward (W10)')
    ax0.axhline(y=200, color='#FF7675', linestyle='--', linewidth=2, label='Target (200)')                      
    style_axis(ax0, "EPISODE REWARDS (PROGRESS)", '#0984E3')
    ax0.legend(loc='upper left', frameon=True)

    # 2. Episode Lengths
    ax1 = fig.add_subplot(gs[0, 2])
    ax1.plot(lengths, color='#6C5CE7', linewidth=1.5, alpha=0.7)
    style_axis(ax1, "EPISODE DURATION (STEPS)", '#6C5CE7')

    # 3. CRITIC LOSS
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(df['q_loss'], color='#D63031', alpha=0.8, linewidth=1)             
    ax2.set_yscale('log')
    style_axis(ax2, "CRITIC LOSS (TD-ERROR LOG)", '#D63031')

    # 4. ACTOR LOSS
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(df['actor_loss'], color='#E17055', alpha=0.8)
    style_axis(ax3, "ACTOR LOSS (POLICY GRADIENT)", '#E17055')

    # 5. Entropy
    ax4 = fig.add_subplot(gs[1, 2])
    ax4.plot(df['entropy'], color='#00B894', linewidth=2)
    style_axis(ax4, "POLICY ENTROPY (EXPLORATION)", '#00B894')

    # 6. ALPHA      
    ax5 = fig.add_subplot(gs[2, 0])                     
    ax5.plot(df['alpha'], color='#2D3436', linewidth=2)                 
    style_axis(ax5, "ALPHA (TEMPERATURE)", '#2D3436')

    # 7. TD-Error Distribution
    ax6 = fig.add_subplot(gs[2, 1])                 
    sns.kdeplot(df['avg_td_error'], fill=True, color='#FAB1A0', ax=ax6)             
    style_axis(ax6, "TD-ERROR DENSITY", '#FAB1A0')

    # 8. Success Rate (Sliding Window)
    ax7 = fig.add_subplot(gs[2, 2])
    success = (rewards > 200).astype(float)
    if len(success) >= 20:
        rate = pd.Series(success).rolling(window=20).mean() * 100
        ax7.fill_between(range(len(rate)), rate, color='#FDCB6E', alpha=0.3)
        ax7.plot(rate, color='#F1C40F', linewidth=2.5)
    style_axis(ax7, "SUCCESS RATE % (WINDOW 20)", '#F1C40F')

    # 9. Reward Distribution (Histogram)
    ax8 = fig.add_subplot(gs[3, 0])
    sns.histplot(rewards, bins=25, kde=True, color='#81ECEC', ax=ax8)
    style_axis(ax8, "REWARD DISTRIBUTION", '#81ECEC')

    # 10. Learning Stability (Standard Deviation of rewards)
    ax9 = fig.add_subplot(gs[3, 1])
    if len(rewards) > 10:
        std_rev = pd.Series(rewards).rolling(window=10).std()
        ax9.plot(std_rev, color='#A29BFE', linewidth=2)
    style_axis(ax9, "REWARD STABILITY (STD DEV)", '#A29BFE')

    # 11. Mission Summary Card
    ax10 = fig.add_subplot(gs[3, 2])
    ax10.set_facecolor('#DFE6E9')
    ax10.axis('off')
    summary_text = (
        f"MISSION CONTROL SUMMARY\n"
        f"----------------------\n"
        f"Total Episodes: {len(rewards)}\n"
        f"Max Reward: {np.max(rewards):.1f}\n"
        f"Final Avg (L10): {np.mean(rewards[-10:]):.1f}\n"
        f"Total Training Steps: {int(np.sum(lengths))}\n"
        f"Status: {'SOLVED' if np.mean(rewards[-10:]) > 200 else 'LEARNING'}"
    )
    ax10.text(0.1, 0.5, summary_text, fontsize=16, family='monospace', 
              va='center', fontweight='bold', color='#2D3436')

    plt.tight_layout(rect=[0.05, 0.05, 0.95, 0.93])
    plt.savefig(save_name, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Dashboard saved as: {save_name}")