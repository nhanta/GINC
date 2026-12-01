import pandas as pd
import matplotlib.pyplot as plt
import glob
import os
from matplotlib.transforms import offset_copy

# Enter the root path, for example: path = "path/"
# path = "../data/HGDP/output_321/phasing/"   # <-- edit here
# file_name = "sub_chr7_missing_321.phased"
# path = "../data/QTRG/output/phasing/"   # <-- edit here
# file_name = "QTRG_HLA_chr6_missing_500.phased"
path = "../data/GAsP/output_match_30/phasing/"   # <-- edit here
file_name = "GAsP_chr20_20kb_match_missing_30.phased"
phasing_tools = ["gip", "beagle", "eagle", "shapeit"]
tool_label = ["Gip 0.1", "Beagle 5.5", "Eagle 2.4", "Shapeit 5.1", ]

# Bins mới theo WGS_MAF
bins = [0, 0.005, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
labels = ["0-0.5", "0.5-1", "1-5", "5-10", "10-20", "20-30", "30-50"]

all_data = []
palette_dict = {
    "gip": "#3274a1",
    "beagle": "#e1812c",
    "eagle": "#3a923a",
    "shapeit": "#c03d3e",
}
for phasing_tool in phasing_tools:
    folder = os.path.join(path, phasing_tool)
    for file in glob.glob(f"{folder}/{file_name}.vcf_per_variant_results.txt"):
        df = pd.read_csv(file, sep="\t")
        df["phasing_tool"] = phasing_tool
        df["MAF_bin"] = pd.cut(df["IMPUTED_MAF"], bins=bins, labels=labels, include_lowest=True, right=True)
        all_data.append(df)

df_all = pd.concat(all_data)

# Tính mean r2 (%) + số lượng variants
df_summary = df_all.groupby(["phasing_tool", "MAF_bin"]).agg(
    mean_r2_pct=("r2", lambda x: x.mean() * 100),
    n_variants=("r2", "size")
).reset_index()

# Vẽ biểu đồ
plt.figure(figsize=(10, 7))
fig, ax = plt.subplots()
# ax.set_ylim(75, 105)
ax.set_ylim(10, 120)
ax.tick_params(axis='x', labelsize=12)
ax.tick_params(axis='y', labelsize=12)
offset = offset_copy(ax.transData, fig=fig, x=0, y=3, units='points')
for phasing_tool in phasing_tools:
    lst = "-"
    color = "orange"
    # Color band: "#1588c1", "#e3b631", "#C44E52", "#8172B3"
    if phasing_tool == "gip":
        offset = offset_copy(ax.transData, fig=fig, x=0, y=30, units='points')
    elif phasing_tool=="beagle":
        offset = offset_copy(ax.transData, fig=fig, x=0, y=17, units='points')
    elif phasing_tool == "eagle":
        offset = offset_copy(ax.transData, fig=fig, x=0, y=-17, units='points')
    else:
        offset = offset_copy(ax.transData, fig=fig, x=0, y=5, units='points')

    subset = df_summary[(df_summary["phasing_tool"] == phasing_tool)]
    ax.plot(subset["MAF_bin"], subset["mean_r2_pct"], marker="o", linestyle=lst, color=palette_dict[phasing_tool],
            label=tool_label[phasing_tools.index(phasing_tool)])
    # Add text (mean r2%, n) on each point
    for x, y, n in zip(subset["MAF_bin"], subset["mean_r2_pct"], subset["n_variants"]):
        # if phasing_tool == "gip":
            # ax.text(x, y, f"{y:.2f}\n({n})", ha="center", va="bottom", color=color_text, fontsize=12, transform=offset)
        #else:
        ax.text(x, y, f"{y:.2f}", ha="center", va="bottom", color=palette_dict[phasing_tool], fontsize=12, transform=offset)

plt.xlabel("MAF bins (%)", fontsize=14)
plt.ylabel("Mean r² (%)", fontsize=14)
plt.title("Inferring Accuracy (R²) Across MAF Bins at 70% Genotype Missingness", fontsize=16)
plt.legend(loc="lower right", fontsize=12)
plt.tight_layout(rect=[-0.3, -0.3, 0.95, 0.95]) #
plt.grid(True, axis="y", linestyle="--", alpha=0.6)
plt.savefig(f"r2_comparison.phasing.{file_name}.png", dpi=300, bbox_inches="tight")
plt.close(fig)
# plt.show()
