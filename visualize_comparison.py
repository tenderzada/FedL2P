"""
Visualization for FedL2P Experiments Comparison
Compares: FedL2P (top-k=1), FedL2P (top-k=3), FedAvg Baseline
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from glob import glob

# Find stats files
stats_files = {
    'FedL2P (top-k=1)': glob('logs/fed_l2p/cifar224/0/10/*topk1*_stats.json'),
    'FedL2P (top-k=3)': glob('logs/fed_l2p/cifar224/0/10/*topk3*_stats.json'),
    'FedAvg Baseline': glob('logs/fedavg_baseline/cifar224/0/10/*_stats.json'),
}

# Load stats
results = {}
for method, files in stats_files.items():
    if files:
        with open(files[0], 'r') as f:
            results[method] = json.load(f)
        print(f"Loaded: {method} from {files[0]}")
    else:
        print(f"Warning: No stats file found for {method}")

if not results:
    print("No results found! Please run experiments first.")
    exit(1)

# Create output directory
os.makedirs('results', exist_ok=True)

# Colors for methods
colors = {
    'FedL2P (top-k=1)': '#2196F3',  # Blue
    'FedL2P (top-k=3)': '#4CAF50',  # Green
    'FedAvg Baseline': '#F44336',   # Red
}

# Create figure with subplots
fig = plt.figure(figsize=(18, 12))

# =============================================================================
# Plot 1: Learning Curves (Average across clients)
# =============================================================================
ax1 = fig.add_subplot(2, 3, 1)

for method, data in results.items():
    # Compute average accuracy curve across clients
    all_curves = []
    for client_id, client_data in data['clients'].items():
        curve = client_data['accuracy_curve']
        all_curves.append(curve)

    # Pad curves to same length
    max_len = max(len(c) for c in all_curves)
    padded_curves = []
    for c in all_curves:
        if len(c) < max_len:
            c = c + [c[-1]] * (max_len - len(c))
        padded_curves.append(c)

    avg_curve = np.mean(padded_curves, axis=0)
    std_curve = np.std(padded_curves, axis=0)
    tasks = np.arange(1, len(avg_curve) + 1)

    ax1.plot(tasks, avg_curve, marker='o', label=method, color=colors.get(method, 'gray'), linewidth=2)
    ax1.fill_between(tasks, avg_curve - std_curve, avg_curve + std_curve, alpha=0.2, color=colors.get(method, 'gray'))

ax1.set_xlabel('Task', fontsize=12)
ax1.set_ylabel('Accuracy (%)', fontsize=12)
ax1.set_title('Learning Curves (Avg ± Std across Clients)', fontsize=13)
ax1.legend(loc='lower left', fontsize=10)
ax1.grid(True, alpha=0.3)
ax1.set_xticks(range(1, 11))

# =============================================================================
# Plot 2: Final Accuracy Comparison (Bar Chart)
# =============================================================================
ax2 = fig.add_subplot(2, 3, 2)

methods = list(results.keys())
final_accs = []
avg_accs = []
for method in methods:
    data = results[method]
    # Final accuracy: average of last task accuracy across clients
    finals = [data['clients'][cid]['accuracy_curve'][-1] for cid in data['clients']]
    final_accs.append(np.mean(finals))
    # Average accuracy
    avgs = [np.mean(data['clients'][cid]['accuracy_curve']) for cid in data['clients']]
    avg_accs.append(np.mean(avgs))

x = np.arange(len(methods))
width = 0.35

bars1 = ax2.bar(x - width/2, avg_accs, width, label='Average Acc', color=[colors.get(m, 'gray') for m in methods], alpha=0.7)
bars2 = ax2.bar(x + width/2, final_accs, width, label='Final Acc', color=[colors.get(m, 'gray') for m in methods], edgecolor='black', linewidth=2)

ax2.set_ylabel('Accuracy (%)', fontsize=12)
ax2.set_title('Accuracy Comparison', fontsize=13)
ax2.set_xticks(x)
ax2.set_xticklabels([m.replace('FedL2P ', 'FedL2P\n') for m in methods], fontsize=10)
ax2.legend(loc='lower right', fontsize=10)

# Add value labels
for bar, val in zip(bars1, avg_accs):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{val:.1f}', ha='center', va='bottom', fontsize=9)
for bar, val in zip(bars2, final_accs):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{val:.1f}', ha='center', va='bottom', fontsize=9)

# =============================================================================
# Plot 3: Per-Client Final Accuracy
# =============================================================================
ax3 = fig.add_subplot(2, 3, 3)

x = np.arange(5)  # 5 clients
width = 0.25
offset = 0

for method in methods:
    data = results[method]
    client_finals = [data['clients'][str(i)]['accuracy_curve'][-1] for i in range(5)]
    ax3.bar(x + offset, client_finals, width, label=method, color=colors.get(method, 'gray'), alpha=0.8)
    offset += width

ax3.set_xlabel('Client ID', fontsize=12)
ax3.set_ylabel('Final Accuracy (%)', fontsize=12)
ax3.set_title('Per-Client Final Accuracy', fontsize=13)
ax3.set_xticks(x + width)
ax3.set_xticklabels(['0', '1', '2', '3', '4'])
ax3.legend(loc='lower left', fontsize=9)
ax3.grid(True, alpha=0.3, axis='y')

# =============================================================================
# Plot 4: Forgetting Analysis (if FedL2P methods available)
# =============================================================================
ax4 = fig.add_subplot(2, 3, 4)

for method in methods:
    data = results[method]
    # Compute forgetting: max accuracy - final accuracy for each task
    all_forgetting = []
    for client_id, client_data in data['clients'].items():
        curve = client_data['accuracy_curve']
        if len(curve) > 1:
            # Approximate forgetting by comparing early vs late performance
            forgetting = max(curve) - curve[-1]
            all_forgetting.append(forgetting)

    if all_forgetting:
        avg_forgetting = np.mean(all_forgetting)
        ax4.bar(method, avg_forgetting, color=colors.get(method, 'gray'), alpha=0.8)
        ax4.text(method, avg_forgetting + 0.3, f'{avg_forgetting:.1f}%', ha='center', fontsize=10)

ax4.set_ylabel('Forgetting (%)', fontsize=12)
ax4.set_title('Average Forgetting (Max - Final Acc)', fontsize=13)
ax4.tick_params(axis='x', rotation=15)
ax4.grid(True, alpha=0.3, axis='y')

# =============================================================================
# Plot 5: Prompt Selection (FedL2P only)
# =============================================================================
ax5 = fig.add_subplot(2, 3, 5)

prompt_methods = ['FedL2P (top-k=1)', 'FedL2P (top-k=3)']
pool_size = 10

for i, method in enumerate(prompt_methods):
    if method in results and 'prompt_selection' in results[method]['clients']['0']:
        data = results[method]
        total_counts = np.zeros(pool_size)

        for client_id, client_data in data['clients'].items():
            if 'prompt_selection' in client_data:
                for task_data in client_data['prompt_selection']:
                    counts = np.array(task_data['prompt_counts'])
                    if len(counts) == pool_size:
                        total_counts += counts

        if total_counts.sum() > 0:
            freq = total_counts / total_counts.sum() * 100
            x = np.arange(pool_size)
            ax5.bar(x + i * 0.35, freq, 0.35, label=method, color=colors.get(method, 'gray'), alpha=0.8)

ax5.set_xlabel('Prompt ID', fontsize=12)
ax5.set_ylabel('Selection Frequency (%)', fontsize=12)
ax5.set_title('Prompt Selection Distribution', fontsize=13)
ax5.set_xticks(np.arange(pool_size) + 0.175)
ax5.set_xticklabels(range(pool_size))
ax5.axhline(y=10, color='red', linestyle='--', alpha=0.5, label='Uniform (10%)')
ax5.legend(loc='upper right', fontsize=9)
ax5.grid(True, alpha=0.3, axis='y')

# =============================================================================
# Plot 6: Summary Table
# =============================================================================
ax6 = fig.add_subplot(2, 3, 6)
ax6.axis('off')

# Create summary table
table_data = []
for method in methods:
    data = results[method]
    global_avg = data.get('global_avg_accuracy', 0)
    finals = [data['clients'][cid]['accuracy_curve'][-1] for cid in data['clients']]
    final_avg = np.mean(finals)
    final_std = np.std(finals)
    top_k = data['config'].get('top_k', 'N/A')
    table_data.append([method.replace('FedL2P ', 'L2P-'), top_k, f'{global_avg:.2f}', f'{final_avg:.2f}±{final_std:.2f}'])

table = ax6.table(
    cellText=table_data,
    colLabels=['Method', 'Top-K', 'Avg Acc (%)', 'Final Acc (%)'],
    cellLoc='center',
    loc='center',
    colWidths=[0.35, 0.15, 0.25, 0.25]
)
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.2, 1.8)

# Color header
for i in range(4):
    table[(0, i)].set_facecolor('#4CAF50')
    table[(0, i)].set_text_props(color='white', fontweight='bold')

ax6.set_title('Summary Results', fontsize=13, pad=20)

# =============================================================================
# Save figure
# =============================================================================
plt.tight_layout()
plt.savefig('results/fedl2p_comparison.png', dpi=150, bbox_inches='tight')
plt.savefig('results/fedl2p_comparison.pdf', bbox_inches='tight')
print("\nSaved: results/fedl2p_comparison.png and results/fedl2p_comparison.pdf")

# =============================================================================
# Print summary
# =============================================================================
print("\n" + "=" * 70)
print("FedL2P Experiment Results Summary")
print("=" * 70)
print(f"{'Method':<25} {'Top-K':<8} {'Avg Acc (%)':<15} {'Final Acc (%)':<15}")
print("-" * 70)

for method in methods:
    data = results[method]
    global_avg = data.get('global_avg_accuracy', 0)
    finals = [data['clients'][cid]['accuracy_curve'][-1] for cid in data['clients']]
    final_avg = np.mean(finals)
    final_std = np.std(finals)
    top_k = data['config'].get('top_k', 'N/A')
    print(f"{method:<25} {str(top_k):<8} {global_avg:<15.2f} {final_avg:.2f}±{final_std:.2f}")

print("=" * 70)

# Best method
best_method = max(methods, key=lambda m: results[m].get('global_avg_accuracy', 0))
print(f"\nBest Method: {best_method}")
print(f"Global Average Accuracy: {results[best_method].get('global_avg_accuracy', 0):.2f}%")
print("=" * 70)

plt.show()
