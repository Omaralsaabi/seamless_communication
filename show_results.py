import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# S2TT BLEU scores
ar_to_en_before = 25.56
en_to_ar_before = 21.89
ar_to_en_after = 36.26
en_to_ar_after = 26.12

# Data preparation
directions = ['ar-to-en', 'en-to-ar']
before_scores = [ar_to_en_before, en_to_ar_before]
after_scores = [ar_to_en_after, en_to_ar_after]
improvement = [after - before for before, after in zip(before_scores, after_scores)]
improvement_pct = [(after - before) / before * 100 for before, after in zip(before_scores, after_scores)]

# Create figure with subplots (2x2 grid)
fig = plt.figure(figsize=(18, 14))

# 1. Grouped Bar Chart - top left
ax1 = fig.add_subplot(2, 2, 1)
x = np.arange(len(directions))
width = 0.35

bar1 = ax1.bar(x - width/2, before_scores, width, label='Before Fine-tuning', color='#3498db')
bar2 = ax1.bar(x + width/2, after_scores, width, label='After Fine-tuning', color='#2ecc71')

# Add text annotations for improvement
for i, imp in enumerate(improvement):
    ax1.annotate(f"+{imp:.2f}", 
               xy=(i, after_scores[i] + 0.5),
               ha='center', va='bottom',
               fontsize=10, fontweight='bold')

# Customize plot
ax1.set_ylabel('BLEU Score')
ax1.set_title('S2TT BLEU Scores Before and After Fine-tuning')
ax1.set_xticks(x)
ax1.set_xticklabels(directions)
ax1.legend()
ax1.grid(axis='y', linestyle='--', alpha=0.7)

# Show exact values on each bar
for bar in [bar1, bar2]:
    for rect in bar:
        height = rect.get_height()
        ax1.annotate(f'{height:.2f}',
                   xy=(rect.get_x() + rect.get_width()/2, height),
                   xytext=(0, 3),
                   textcoords="offset points",
                   ha='center', va='bottom')

# 2. Stacked Bar Chart - top right
ax2 = fig.add_subplot(2, 2, 2)
bar3 = ax2.bar(directions, before_scores, label='Before Fine-tuning', color='#3498db')
bar4 = ax2.bar(directions, improvement, bottom=before_scores, label='Improvement', color='#2ecc71')

# Add text for total values
for i in range(len(directions)):
    ax2.annotate(f"{after_scores[i]:.2f}",
                xy=(i, after_scores[i] + 0.2),
                ha='center', va='bottom',
                fontweight='bold')

# Add text for improvement percentage
for i, (imp, pct) in enumerate(zip(improvement, improvement_pct)):
    ax2.annotate(f"+{imp:.2f} (+{pct:.1f}%)", 
                xy=(i, before_scores[i] + imp/2),
                ha='center', va='center',
                fontsize=9,
                color='white',
                fontweight='bold')

ax2.set_ylabel('BLEU Score')
ax2.set_title('S2TT BLEU Score Improvement After Fine-tuning')
ax2.legend()
ax2.grid(axis='y', linestyle='--', alpha=0.7)

# 3. Relative Improvement Chart - bottom left
ax3 = fig.add_subplot(2, 2, 3)
bars = ax3.bar(directions, improvement_pct, color='#e74c3c')

# Add value labels on top of bars
for bar in bars:
    height = bar.get_height()
    ax3.annotate(f"+{height:.2f}%",
                xy=(bar.get_x() + bar.get_width()/2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha='center', va='bottom',
                fontweight='bold')

ax3.set_ylabel('Relative Improvement (%)')
ax3.set_title('Relative Improvement in S2TT BLEU Scores After Fine-tuning')
ax3.grid(axis='y', linestyle='--', alpha=0.7)
ax3.axhline(y=0, color='black', linestyle='-', alpha=0.3)

# 4. Data Table - bottom right
ax4 = fig.add_subplot(2, 2, 4)
ax4.axis('tight')
ax4.axis('off')

data = {
    'Direction': directions,
    'Before Fine-tuning': [f"{score:.2f}" for score in before_scores],
    'After Fine-tuning': [f"{score:.2f}" for score in after_scores],
    'Absolute Improvement': [f"+{imp:.2f}" for imp in improvement],
    'Relative Improvement': [f"+{pct:.2f}%" for pct in improvement_pct]
}

df = pd.DataFrame(data)
table = ax4.table(cellText=df.values, colLabels=df.columns, cellLoc='center', loc='center')
table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1.2, 1.5)

# Add a title for the table
ax4.set_title('S2TT BLEU Score Comparison Data')

plt.tight_layout(pad=3.0)
plt.savefig('s2tt_results_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nResults Summary:")
print("-" * 50)
print(f"Arabic to English improvement: +{improvement[0]:.2f} points (+{improvement_pct[0]:.2f}%)")
print(f"English to Arabic improvement: +{improvement[1]:.2f} points (+{improvement_pct[1]:.2f}%)")
print("-" * 50)
print(f"Average improvement: +{sum(improvement)/len(improvement):.2f} points (+{sum(improvement_pct)/len(improvement_pct):.2f}%)")
