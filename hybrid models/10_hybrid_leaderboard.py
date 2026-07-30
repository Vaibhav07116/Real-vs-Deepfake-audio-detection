import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# ==========================================
# ⬇️ YOUR ACCURACY NUMBERS (Percent) ⬇️
# ==========================================
hybrid_1_acc = 92.2294
hybrid_2_acc = 88.1297
hybrid_3_acc = 85.3698
# ==========================================

# Create Data (Dividing by 100 to match the 0.0-1.0 scale of the chart)
data = [
    {"Model": "Hybrid 1\n(KNN + RBF SVM)", "Accuracy": hybrid_1_acc / 100},
    {"Model": "Hybrid 2\n(XGBoost + Gradient Boosting)", "Accuracy": hybrid_2_acc / 100},
    {"Model": "Hybrid 3\n(Random Forest + Linear SVM)", "Accuracy": hybrid_3_acc / 100}
]

df = pd.DataFrame(data).sort_values(by="Accuracy", ascending=False)

# Print Leaderboard
print("\n" + "⭐"*40)
print("      🏆 HYBRID LEADERBOARD 🏆")
print("⭐"*40)
# We multiply by 100 here because the formatter expects a float 0-1 for % display
print(df.to_string(index=False, formatters={'Accuracy': '{:.4%}'.format}))

# Plot Chart
plt.figure(figsize=(10, 6))
chart = sns.barplot(data=df, x="Accuracy", y="Model", palette="viridis")

plt.title("Hybrid Models Performance", fontsize=16, fontweight='bold')
plt.xlabel("Accuracy", fontsize=12)
plt.xlim(0.5, 1.0) # Scale from 50% to 100%
plt.tight_layout()

# Add labels
for container in chart.containers:
    chart.bar_label(container, fmt='%.2%', padding=3, fontsize=11, fontweight='bold')

plt.savefig("data/hybrid_models_chart_manual.png")
print(f"\n✅ Chart saved to: data/hybrid_models_chart_manual.png")