import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --- Configuration ---
# List of result files to combine
FILES_TO_LOAD = [
    "data/dl_model_comparison_results.csv",  # From the main script
    "data/dl_models_part2_results.csv"       # From the EfficientNet/ResNet fix script
]

OUTPUT_IMAGE = "data/dl_models_comparison_chart.png"

# --- 1. Load and Combine Data ---
dfs = []
for f in FILES_TO_LOAD:
    if os.path.exists(f):
        print(f"Loading results from: {f}")
        dfs.append(pd.read_csv(f))
    else:
        print(f"⚠️ Warning: File not found: {f}")

if not dfs:
    print("❌ Error: No result files found!")
    print("Please ensure you have trained the models first.")
    exit()

# Combine all results
df = pd.concat(dfs, ignore_index=True)

# --- 2. Clean Data ---
# If a model appears twice (e.g., you re-trained it), keep the LAST one
df.drop_duplicates(subset=['Model'], keep='last', inplace=True)

# Sort by Accuracy for better visualization
df.sort_values(by='Accuracy', ascending=False, inplace=True)

print("\n--- Combined DL Leaderboard ---")
print(df.to_string(index=False))

# --- 3. Create the Chart ---
# We'll reshape the data so we can plot multiple metrics side-by-side
# We want to plot: Accuracy, F1-Score, Precision, Recall
df_melted = df.melt(id_vars="Model", 
                    value_vars=["Accuracy", "F1-Score (Fake)", "Precision (Fake)", "Recall (Fake)"], 
                    var_name="Metric", 
                    value_name="Score")

# Set style
sns.set_style("whitegrid")
plt.figure(figsize=(12, 6))

# Create Bar Plot
chart = sns.barplot(data=df_melted, x="Model", y="Score", hue="Metric", palette="viridis")

# Customization
plt.title("Deep Learning Models Comparison (ASVspoof 2019)", fontsize=16, fontweight='bold')
plt.xlabel("Model Architecture", fontsize=12)
plt.ylabel("Score (0-1)", fontsize=12)
plt.ylim(0.5, 1.05) # Zoom in on the top half (since accuracy is likely high)
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0)
plt.xticks(rotation=15) # Rotate labels slightly if they overlap

# Add value labels on top of bars
for container in chart.containers:
    chart.bar_label(container, fmt='%.2f', padding=3, fontsize=9)

plt.tight_layout()

# --- 4. Save ---
plt.savefig(OUTPUT_IMAGE, dpi=300)
print(f"\n✅ Chart saved to: {OUTPUT_IMAGE}")
print("Open this image to see your final comparison!")