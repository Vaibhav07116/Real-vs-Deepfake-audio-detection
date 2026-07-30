import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns

# --- Configuration ---
# We look for these 3 result files
FILES = [
    "data/ml_model_comparison_results.csv",   # The 10 ML models
    "data/dl_model_comparison_results.csv",   # The DL models
    "data/dl_models_part2_results.csv",       # Extra DL models (if any)
    "data/greedy_ensemble_result.csv"         # The Greedy Ensemble
]

OUTPUT_CSV = "data/FINAL_TOP_6_MODELS.csv"

# --- 1. Load and Combine ---
dfs = []
for f in FILES:
    if os.path.exists(f):
        try:
            d = pd.read_csv(f)
            # Clean 'Accuracy' column (handle strings like '95.50%')
            if d['Accuracy'].dtype == 'O':
                d['Accuracy'] = d['Accuracy'].astype(str).str.replace('%', '').astype(float)
                # If it was a string "95.50", it's now 95.5. Convert to 0.955 if needed.
                # Usually sklearn gives 0.95, but your print format made it %. 
                # Let's assume if > 1, it needs dividing by 100.
                if d['Accuracy'].mean() > 1.0:
                    d['Accuracy'] = d['Accuracy'] / 100.0
            
            # Select only relevant columns
            dfs.append(d[['Model', 'Accuracy']])
        except Exception as e:
            print(f"Skipping {f}: {e}")

if not dfs:
    print("❌ No result files found.")
    exit()

combined_df = pd.concat(dfs, ignore_index=True)

# --- 2. Clean and Sort ---
# Sort by Accuracy Descending
combined_df = combined_df.sort_values(by="Accuracy", ascending=False)
# Remove duplicates (keep best score)
combined_df = combined_df.drop_duplicates(subset=['Model'], keep='first')

# Pick Top 6
top_6 = combined_df.head(6)

# --- 3. Display and Save ---
print("\n" + "⭐"*40)
print("      🏆 FINAL TOP 6 MODELS 🏆")
print("⭐"*40)
print(top_6.to_string(index=False, formatters={'Accuracy': '{:.2%}'.format}))

top_6.to_csv(OUTPUT_CSV, index=False)
print(f"\n✅ Saved Top 6 to: {OUTPUT_CSV}")

# --- 4. Plot ---
plt.figure(figsize=(10, 6))
chart = sns.barplot(data=top_6, x="Accuracy", y="Model", palette="magma")
plt.title("Top 6 Deepfake Detection Models", fontsize=16, fontweight='bold')
plt.xlabel("Accuracy", fontsize=12)
plt.xlim(0.5, 1.0) 
plt.tight_layout()

# Add labels
for container in chart.containers:
    chart.bar_label(container, fmt='%.2%', padding=3)

plt.savefig("data/final_top_6_chart.png")
print("✅ Chart saved to: data/final_top_6_chart.png")
