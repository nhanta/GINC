import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os

# ---------------------------
# 1. Input path and file
# ---------------------------
path = "../data/1KGP/output_10/phasing/"   # base path
file_name = "1KGP_target_missing_10.phased"
tools = ["gip", "beagle", "eagle", "shapeit"]
tool_label = ["Gip 0.1", "Beagle 5.5", "Eagle 2.4", "Shapeit 5.1"]

# ---------------------------
# 2. Define MAF bins
# ---------------------------
bins = [0, 0.005, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
labels = ["0-0.5", "0.5-1", "1-5", "5-10", "10-20", "20-30", "30-50"]

all_data = []

# ---------------------------
# 3. Load per-tool results
# ---------------------------
for tool in tools:
    folder = os.path.join(path, tool)
    # You are using glob, but likely only one file; still fine
    for file in glob.glob(f"{folder}/{file_name}.vcf_per_variant_results.txt"):
        df = pd.read_csv(file, sep="\t")
        df["tool"] = tool
        # Categorize variants into MAF bins
        df["MAF_bin"] = pd.cut(
            df["WGS_MAF"],
            bins=bins,
            labels=labels,
            include_lowest=True,
            right=True
        )
        all_data.append(df)

# Concatenate all tools
df_all = pd.concat(all_data)

# ---------------------------
# 4. Count variants per bin/tool
# ---------------------------
bin_counts = df_all.groupby(["MAF_bin", "tool"]).size().reset_index(name="n")

# ---------------------------
# 5. Plot IQS boxplot
# ---------------------------
plt.figure(figsize=(10,7))  # figure size is okay for ~7 bins
sns.boxplot(
    x="MAF_bin",
    y="IQS",
    hue="tool",
    data=df_all,
    showfliers=False  # remove outliers to avoid overplotting
)

plt.ylabel("IQS")
plt.title("Boxplot of IQS by Tool and MAF bins")
plt.legend(title="Tool")
plt.grid(True, axis="y", linestyle="--", alpha=0.6)

# ---------------------------
# 6. Add variant counts under x-axis
# ---------------------------
for i, bin_label in enumerate(df_all["MAF_bin"].cat.categories):
    subset = bin_counts[bin_counts["MAF_bin"] == bin_label]
    # ---------------------------
    # WARNING: This can explode figure size if there are many tools/bins
    # Each text object increases the required pixel height if using transform=plt.gca().transData
    # For very large datasets or many bins, matplotlib tries to allocate huge canvas → ValueError
    # ---------------------------
    text = "\n".join([f"{tool}: n={n}" for tool, n in zip(subset["tool"], subset["n"])])
    # plt.text(i, -0.15, text, ha="center", va="top", fontsize=8, transform=plt.gca().transData)

# ---------------------------
# 7. Layout and save
# ---------------------------
plt.tight_layout()  # sometimes tight_layout with many texts also increases figure size
plt.savefig(f"iqs_boxplot.{file_name}.png", dpi=300, bbox_inches="tight")
plt.show()
