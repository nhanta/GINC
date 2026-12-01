import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os

# Nhập đường dẫn gốc
path = "../data/HLA_TAPAS/"   # <-- chỉnh ở đây
file_name = "HGDP_chr6_MHC_non_HLA_low_miss_rate_missing_chr6.imputed"
tools = ["beagle5.5", "minimac4", "impute5", "gip"]
tool_label = ["Beagle 5.5", "Minimac 4", "Impute 5", "Gip 0.1"]

# Bins theo WGS_MAF
bins = [0, 0.005, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
labels = ["0-0.5", "0.5-1", "1-5", "5-10", "10-20", "20-30", "30-50"]

all_data = []

for tool in tools:
    folder = os.path.join(path, tool)
    for file in glob.glob(f"{folder}/{file_name}.{tool}.vcf_per_variant_results.txt"):
        df = pd.read_csv(file, sep="\t")
        df["tool"] = tool
        df["MAF_bin"] = pd.cut(
            df["WGS_MAF"],
            bins=bins,
            labels=labels,
            include_lowest=True,
            right=True
        )
        all_data.append(df)

df_all = pd.concat(all_data)

# Đếm số lượng variants trong mỗi bin/tool
bin_counts = df_all.groupby(["MAF_bin", "tool"]).size().reset_index(name="n")

# Vẽ boxplot IQS
plt.figure(figsize=(12,6))
sns.boxplot(
    x="MAF_bin",
    y="IQS",
    hue="tool",
    data=df_all,
    showfliers=False  # bỏ outliers để dễ nhìn
)

plt.xlabel("MAF bins (%)")
plt.ylabel("IQS")
plt.title("Boxplot of IQS by Tool and MAF bins")
plt.legend(title="Tool")
plt.grid(True, axis="y", linestyle="--", alpha=0.6)

# Thêm số lượng variants (n) dưới trục X
for i, bin_label in enumerate(df_all["MAF_bin"].cat.categories):
    subset = bin_counts[bin_counts["MAF_bin"] == bin_label]
    text = "\n".join([f"{tool}: n={n}" for tool, n in zip(subset["tool"], subset["n"])])
    plt.text(i, -0.15, text, ha="center", va="top", fontsize=8, transform=plt.gca().transData)

plt.tight_layout()
plt.savefig(f"iqs_boxplot.{file_name}.png", dpi=300, bbox_inches="tight")
plt.show()
