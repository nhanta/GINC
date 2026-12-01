import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os

# Nhập đường dẫn gốc, ví dụ: path = "path/"
path = "../data/1KGP/output_70/phasing/"   # <-- edit here
file_name = "1KGP_target_missing_70.phased"

tools = ["gip", "beagle", "eagle", "shapeit"]
label_map = {
    "gip": "Gip 0.1",
    "beagle": "Beagle 5.5",
    "eagle": "Eagle 2.4",
    "shapeit": "Shapeit 5.1"
}

palette_dict = {
    "gip": "#3274a1",
    "beagle": "#e1812c",
    "eagle": "#3a923a",
    "shapeit": "#c03d3e",
}
# Bins theo WGS_MAF
bins = [0, 0.005, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
labels = ["0-0.5", "0.5-1", "1-5", "5-10", "10-20", "20-30", "30-50"]

all_data = []

for tool in tools:
    folder = os.path.join(path, tool)
    for file in glob.glob(f"{folder}/{file_name}.vcf_per_variant_results.txt"):
        df = pd.read_csv(file, sep="\t")
        df["tool"] = tool
        df["MAF_bin"] = pd.cut(df["IMPUTED_MAF"], bins=bins, labels=labels, include_lowest=True, right=True)
        all_data.append(df)

df_all = pd.concat(all_data)

# Đếm số lượng variants trong mỗi bin/tool
bin_counts = df_all.groupby(["MAF_bin", "tool"]).size().reset_index(name="n")

# Vẽ violin plot IQS
plt.figure(figsize=(10, 7))
fig, ax = plt.subplots()
sns.violinplot(
    x="MAF_bin",
    y="IQS",
    hue="tool",
    data=df_all,
    split=False,
    inner="quartile",
    cut=0,
    palette=palette_dict,
    ax=ax
)

# Update legend labels
handles, labels = ax.get_legend_handles_labels()
new_labels = [label_map[l] for l in labels]

ax.legend(handles, new_labels, loc="lower right", bbox_to_anchor=(1, 0), fontsize=12)
# title="Tools"
plt.xlabel("MAF bins (%)", fontsize=14)
# ax.set_xlabel(None)

plt.ylabel("IQS", fontsize=14)
plt.title("Distribution of IQS by MAF bins", fontsize=16)
plt.tick_params(axis='x', labelsize=12)
plt.tick_params(axis='y', labelsize=12)
# plt.legend(title="Tools",fontsize=12)
plt.grid(True, axis="y", linestyle="--", alpha=0.6)

# Thêm số lượng variants (n) dưới trục X
for i, bin_label in enumerate(df_all["MAF_bin"].cat.categories):
    subset = bin_counts[bin_counts["MAF_bin"] == bin_label]
    # text = "\n".join([f"{tool}: n={n}" for tool, n in zip(subset["tool"], subset["n"])])
    # text = "\n".join([f"n={n}" for tool, n in zip(subset["tool"], subset["n"])])
    # plt.text(i, -0.15, text, ha="center", va="top", fontsize=12, color=palette_dict[tool], transform=plt.gca().transData)
    '''
        for j, (tool, n) in enumerate(zip(subset["tool"], subset["n"])):
        plt.text(
            i, -0.15 - j * 0.07,  # mỗi tool một dòng
            f"n={n}",
            ha="center", va="top",
            fontsize=12, # fontweight="bold",
            color=palette_dict[tool]
        )
    '''
plt.tight_layout(rect=[-0.3, -0.3, 0.95, 0.95])
plt.savefig(f"iqs_violin.{file_name}.png", dpi=300, bbox_inches="tight")
plt.show()
