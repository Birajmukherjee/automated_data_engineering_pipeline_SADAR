#!/usr/bin/env python3
"""
Generate a professional Remediation Performance Summary diagram for thesis.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

# Set up the figure with high DPI for Word document
fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=300)
fig.suptitle('SADAR Remediation Agent Performance Summary', fontsize=16, fontweight='bold', y=0.98)

# Color scheme
colors = {
    'success': '#2ecc71',  # Green
    'fp': '#e74c3c',       # Red
    'reward': '#3498db',   # Blue
    'neutral': '#95a5a6',  # Gray
    'background': '#ecf0f1'
}

# Data from the CSV
success_rate = 95.92
false_positive_rate = 0.12
avg_reward = 5.94
total_episodes = 500

# ============ Plot 1: Success Rate Gauge ============
ax1 = axes[0, 0]
ax1.set_xlim(0, 1)
ax1.set_ylim(0, 1)
ax1.set_aspect('equal')
ax1.axis('off')
ax1.set_title('Success Rate', fontsize=14, fontweight='bold', pad=20)

# Draw gauge background
theta1 = np.linspace(0, np.pi, 100)
r = 0.35
x_bg = 0.5 + r * np.cos(theta1)
y_bg = 0.4 + r * np.sin(theta1)
ax1.fill_between(x_bg, 0.4, y_bg, color=colors['background'], alpha=0.5)

# Draw success portion
success_angle = np.pi * success_rate / 100
theta2 = np.linspace(0, success_angle, 100)
x_success = 0.5 + r * np.cos(theta2)
y_success = 0.4 + r * np.sin(theta2)
ax1.fill_between(x_success, 0.4, y_success, color=colors['success'], alpha=0.8)

# Add percentage text
ax1.text(0.5, 0.35, f'{success_rate:.2f}%', fontsize=28, fontweight='bold', 
         ha='center', va='center', color=colors['success'])
ax1.text(0.5, 0.15, 'of anomalies correctly handled', fontsize=10, 
         ha='center', va='center', color='#555555')

# ============ Plot 2: False Positive Rate ============
ax2 = axes[0, 1]
ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1)
ax2.set_aspect('equal')
ax2.axis('off')
ax2.set_title('False Positive Rate', fontsize=14, fontweight='bold', pad=20)

# Draw gauge background
ax2.fill_between(x_bg, 0.4, y_bg, color=colors['background'], alpha=0.5)

# Draw FP portion (inverted - lower is better)
fp_angle = np.pi * false_positive_rate / 100
theta3 = np.linspace(0, fp_angle, 100)
x_fp = 0.5 + r * np.cos(theta3)
y_fp = 0.4 + r * np.sin(theta3)
ax2.fill_between(x_fp, 0.4, y_fp, color=colors['fp'], alpha=0.8)

# Add percentage text
ax2.text(0.5, 0.35, f'{false_positive_rate:.2f}%', fontsize=28, fontweight='bold', 
         ha='center', va='center', color=colors['success'])  # Green because low is good
ax2.text(0.5, 0.15, 'unnecessary interventions', fontsize=10, 
         ha='center', va='center', color='#555555')

# ============ Plot 3: Key Metrics Bar Chart ============
ax3 = axes[1, 0]
metrics = ['Success\nRate', 'Correct\nNo-Action', 'Active\nInterventions']
values = [95.92, 97.1, 2.9]
bar_colors = [colors['success'], colors['neutral'], colors['reward']]

bars = ax3.bar(metrics, values, color=bar_colors, edgecolor='white', linewidth=2)
ax3.set_ylabel('Percentage (%)', fontsize=12)
ax3.set_title('Policy Distribution', fontsize=14, fontweight='bold')
ax3.set_ylim(0, 105)
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)

# Add value labels on bars
for bar, value in zip(bars, values):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height + 1,
             f'{value:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')

# ============ Plot 4: Summary Statistics Table ============
ax4 = axes[1, 1]
ax4.axis('off')
ax4.set_title('Performance Summary', fontsize=14, fontweight='bold', pad=20)

# Create a table-like display
summary_data = [
    ('Metric', 'Value', 'Status'),
    ('Success Rate', f'{success_rate:.2f}%', '✓ Excellent'),
    ('False Positive Rate', f'{false_positive_rate:.2f}%', '✓ Minimal'),
    ('Average Reward', f'{avg_reward:.2f}', '✓ Strong'),
    ('Training Episodes', f'{int(total_episodes)}', '✓ Converged'),
    ('No-Action Policy', '97.1%', '✓ Conservative'),
    ('End-to-End Latency', '< 5ms', '✓ Real-time'),
]

# Draw table
table_y_start = 0.85
row_height = 0.12
col_widths = [0.35, 0.3, 0.3]

for i, (metric, value, status) in enumerate(summary_data):
    y = table_y_start - i * row_height
    
    # Background for header
    if i == 0:
        rect = patches.FancyBboxPatch((0.02, y - 0.05), 0.96, row_height - 0.02,
                                       boxstyle="round,pad=0.01", 
                                       facecolor=colors['reward'], alpha=0.3,
                                       edgecolor='none')
        ax4.add_patch(rect)
        fontweight = 'bold'
        fontsize = 11
    else:
        fontweight = 'normal'
        fontsize = 10
        # Alternating row colors
        if i % 2 == 0:
            rect = patches.FancyBboxPatch((0.02, y - 0.05), 0.96, row_height - 0.02,
                                           boxstyle="round,pad=0.01", 
                                           facecolor=colors['background'], alpha=0.5,
                                           edgecolor='none')
            ax4.add_patch(rect)
    
    ax4.text(0.05, y, metric, fontsize=fontsize, fontweight=fontweight, va='center')
    ax4.text(0.42, y, value, fontsize=fontsize, fontweight=fontweight, va='center', ha='center')
    
    # Color the status based on checkmark
    status_color = colors['success'] if '✓' in status else '#333333'
    ax4.text(0.75, y, status, fontsize=fontsize, fontweight=fontweight, va='center', 
             ha='center', color=status_color)

# Add a note at the bottom
ax4.text(0.5, 0.02, 'DQN Agent trained with conservative reward shaping', 
         fontsize=9, ha='center', va='center', style='italic', color='#666666')

plt.tight_layout(rect=[0, 0.02, 1, 0.96])

# Save the figure
output_path = '../saved_models/remediation_hdfs_results/remediation_performance_summary.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
print(f"Saved: {output_path}")

# Also save to docs/figures for easy access
output_path2 = '../docs/figures/Figure_4.8_Remediation_Performance_Summary.png'
plt.savefig(output_path2, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
print(f"Saved: {output_path2}")

plt.close()
print("\n✓ Remediation Performance Summary diagram generated successfully!")
print("  - High resolution (300 DPI) suitable for Word documents")
print("  - Files saved to:")
print(f"    1. saved_models/remediation_hdfs_results/remediation_performance_summary.png")
print(f"    2. docs/figures/Figure_4.8_Remediation_Performance_Summary.png")

