#!/usr/bin/env python3
"""
Generate a professional Remediation Action Distribution pie chart for thesis.
"""

import matplotlib.pyplot as plt
import numpy as np

# Set up the figure with high DPI for Word document
fig, ax = plt.subplots(figsize=(10, 8), dpi=300)

# Data from the thesis - DQN learned policy action distribution
actions = ['No Action', 'Rebalance Blocks', 'Run FSCK', 'Restart DataNode', 'Clear Cache', 'Increase Replication']
percentages = [97.1, 1.6, 1.2, 0.1, 0.0, 0.0]

# Color scheme - conservative colors with No Action highlighted
colors = [
    '#2ecc71',  # Green - No Action (correct majority)
    '#3498db',  # Blue - Rebalance
    '#9b59b6',  # Purple - FSCK
    '#e74c3c',  # Red - Restart (severe)
    '#95a5a6',  # Gray - Clear Cache (unused)
    '#bdc3c7',  # Light Gray - Increase Replication (unused)
]

# Explode the No Action slice slightly
explode = (0.05, 0, 0, 0, 0, 0)

# Create pie chart
wedges, texts, autotexts = ax.pie(
    percentages, 
    labels=None,  # We'll add custom labels
    colors=colors,
    explode=explode,
    autopct=lambda pct: f'{pct:.1f}%' if pct > 0.5 else '',
    startangle=90,
    pctdistance=0.75,
    wedgeprops=dict(width=0.6, edgecolor='white', linewidth=2)
)

# Style the percentage labels
for autotext in autotexts:
    autotext.set_fontsize(11)
    autotext.set_fontweight('bold')
    autotext.set_color('white')

# Add title
ax.set_title('DQN Agent Learned Policy: Action Distribution\n', 
             fontsize=16, fontweight='bold')

# Create custom legend with better formatting
legend_labels = [f'{action}: {pct:.1f}%' for action, pct in zip(actions, percentages)]
ax.legend(wedges, legend_labels, 
          title="Actions",
          title_fontsize=12,
          loc="center left", 
          bbox_to_anchor=(1, 0, 0.5, 1),
          fontsize=10,
          frameon=True,
          fancybox=True,
          shadow=True)

# Add center annotation
centre_circle = plt.Circle((0, 0), 0.35, fc='white', ec='#333333', linewidth=2)
ax.add_patch(centre_circle)
ax.text(0, 0.05, 'Conservative\nPolicy', ha='center', va='center', 
        fontsize=12, fontweight='bold', color='#333333')
ax.text(0, -0.15, '97.1%\nNo Action', ha='center', va='center', 
        fontsize=14, fontweight='bold', color='#2ecc71')

# Add annotation box with key insight
textstr = '\n'.join([
    'Key Insight:',
    '• Agent learned that 97.1% of states are normal',
    '• Only 2.9% require active intervention',
    '• Matches dataset anomaly rate (2.93%)',
    '• Prefers non-disruptive actions (FSCK, Rebalance)',
])
props = dict(boxstyle='round,pad=0.5', facecolor='#f8f9fa', edgecolor='#dee2e6', alpha=0.9)
ax.text(1.15, -0.3, textstr, transform=ax.transAxes, fontsize=9,
        verticalalignment='top', bbox=props)

plt.tight_layout()

# Save the figure
output_path = '../saved_models/remediation_hdfs_results/remediation_action_distribution.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
print(f"Saved: {output_path}")

# Also save to docs/figures for easy access
output_path2 = '../docs/figures/Figure_4.7_Remediation_Action_Distribution.png'
plt.savefig(output_path2, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
print(f"Saved: {output_path2}")

plt.close()
print("\n✓ Remediation Action Distribution diagram generated successfully!")
print("  - High resolution (300 DPI) suitable for Word documents")
print("  - Files saved to:")
print(f"    1. saved_models/remediation_hdfs_results/remediation_action_distribution.png")
print(f"    2. docs/figures/Figure_4.7_Remediation_Action_Distribution.png")

