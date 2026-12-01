import pandas as pd
import matplotlib.pyplot as plt
import glob
import os
from matplotlib.transforms import offset_copy

# Nhập đường dẫn gốc, ví dụ: path = "path/"
path = "../data/HGDP/output/imputing/"   # <-- chỉnh ở đây
file_name = "HGDP_chr7_50Kb_OMNI_missing.imputed"
# path = "../data/HLA_TAPAS/output/imputing/"   # <-- chỉnh ở đây
# file_name = "HGDP_chr6_MHC_non_HLA_low_miss_rate_missing.imputed"

tools = ["beagle", "impute", "minimac"]
phasing_tools = ["beagle", "eagle", "shapeit"]
tool_label = ["Beagle 5.5", "Impute 5", "Minimac 4"]
phasing_tools_label = ["Beagle 5.5", "Eagle 2", "Shapeit 5"]

# Bins mới theo IMPUTED_MAF
bins = [0, 0.005, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1]
labels = ["0-0.5", "0.5-1", "1-5", "5-10", "10-20", "20-30", "30-50", "30-100"]

all_data = []

for tool in tools:
    for phasing_tool in phasing_tools:
        folder = os.path.join(path, tool, phasing_tool)
        for file in glob.glob(f"{folder}/{file_name}.vcf_per_variant_results.txt"):
            df = pd.read_csv(file, sep="\t")
            df["tool"] = tool
            df["phasing_tool"] = phasing_tool
            df["MAF_bin"] = pd.cut(df["IMPUTED_MAF"], bins=bins, labels=labels, include_lowest=True, right=True)
            all_data.append(df)
        folder = os.path.join(path, "gip", tool, phasing_tool)
        for file in glob.glob(f"{folder}/{file_name}.vcf_per_variant_results.txt"):
            df = pd.read_csv(file, sep="\t")
            df["tool"] = tool
            df["phasing_tool"] = "gip_" + phasing_tool
            df["MAF_bin"] = pd.cut(df["IMPUTED_MAF"], bins=bins, labels=labels, include_lowest=True, right=True)
            all_data.append(df)
df_all = pd.concat(all_data)

# Tính mean r2 (%) + số lượng variants
df_summary = df_all.groupby(["tool", "phasing_tool", "MAF_bin"]).agg(
    mean_r2_pct=("r2", lambda x: x.mean() * 100),
    n_variants=("r2", "size")
).reset_index()

phasing_tools.append("gip_beagle")
phasing_tools.append("gip_eagle")
phasing_tools.append("gip_shapeit")
for tool in ["minimac"]: # tools:
    # Vẽ biểu đồ
    plt.figure(figsize=(10, 7))
    fig, ax = plt.subplots()
    ax.set_ylim(-10, 110)
    ax.tick_params(axis='x', labelsize=12)
    ax.tick_params(axis='y', labelsize=12)
    offset = offset_copy(ax.transData, fig=fig, x=0, y=3, units='points')
    for phasing_tool in ["gip_beagle", "beagle"]: # phasing_tools:
        lst = "-"
        # color = "#1588c1"
        color = "red"
        # "#1588c1", "#e3b631", "#C44E52", "#8172B3"
        if phasing_tool=="beagle":
            # lst = "--"
            color = "#e3b631"
            # offset = offset_copy(ax.transData, fig=fig, x=0, y=-20, units='points')
        elif phasing_tool == "eagle":
            color = "#C44E52"
        elif phasing_tool == "shapeit":
            color = "#8172B3"
            # offset = offset_copy(ax.transData, fig=fig, x=0, y=-30, units='points')

        subset = df_summary[(df_summary["tool"] == tool) & (df_summary["phasing_tool"] == phasing_tool)]
        ax.plot(subset["MAF_bin"], subset["mean_r2_pct"], marker="o", linestyle=lst, color = color, label=phasing_tool)

        # add text (mean r2%, n) per point
        for x, y, n in zip(subset["MAF_bin"], subset["mean_r2_pct"], subset["n_variants"]):
            ax.text(x, y, f"{y:.2f}", ha="center", va="bottom", fontsize=12, transform=offset)

    '''
    offset = offset_copy(ax.transData, fig=fig, x=0, y=17, units='points')
    subset = df_summary[df_summary["tool"] == tools[0]]
    ax.plot(subset["MAF_bin"], subset["mean_r2_pct"], marker="o", label=tool_label[0])

    # Thêm text (mean r2%, n) trên mỗi điểm
    for x, y, n in zip(subset["MAF_bin"], subset["mean_r2_pct"], subset["n_variants"]):
        ax.text(x, y, f"{y:.2f}\n({n})", ha="center", va="bottom", fontsize=12, transform=offset)
    '''
    plt.xlabel("MAF bins (%)", fontsize=14)
    plt.ylabel("Mean r² (%)", fontsize=14)

    plt.title(f"{tool_label[tools == tool]} and {tool_label[tools == tool]} + GIP across phasing tools", fontsize=16)
    plt.legend(loc="lower right", fontsize=14)
    plt.grid(False)
    plt.tight_layout(rect=[-0.3, -0.3, 0.95, 0.95]) #
    plt.savefig(f"r2_comparison.imputing.{tool}.{file_name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    # plt.show()
