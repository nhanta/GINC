import pandas as pd
import matplotlib.pyplot as plt
import glob
import os
import numpy as np

# --- Data path ---
# path = "../data/HGDP/output/imputing/"
# file_name = "HGDP_chr7_50Kb_OMNI_missing.imputed"

path = "../data/GAsP/output_omni/imputing/"
file_name = "GAsP_chr20_20kb_omni_filled_tags.imputed"

tools = ["beagle", "impute", "minimac"]
phasing_tools = ["beagle", "eagle", "shapeit"]
tool_label = {"beagle": "Beagle 5.5", "impute": "Impute 5", "minimac": "Minimac 4"}

# --- Read data ---
all_data = []
for tool in tools:
    for phasing_tool in phasing_tools:
        # 1. Without GIP (Standard)
        # Theo script trước: {tool}/{phasing_tool}/{file_prefix}.imputed.vcf_per_variant_results.txt
        folder_std = os.path.join(path, tool, phasing_tool)
        file_std = os.path.join(folder_std, f"{file_name}.vcf_per_variant_results.txt")

        if os.path.exists(file_std):
            df = pd.read_csv(file_std, sep="\t")
            df["tool"] = tool
            df["phasing_tool"] = phasing_tool
            df["is_gip"] = False
            all_data.append(df)
        else:
            print(f"Warning: Missing standard file {file_std}")

        # 2. With GIP (Updated path and file suffix)
        # Theo script mới: gip/{tool}/{phasing_tool}/{file_prefix}.imputed.masked.vcf_per_variant_results.txt
        folder_gip = os.path.join(path, "gip", tool, phasing_tool)
        file_gip = os.path.join(folder_gip, f"{file_name}.masked.vcf_per_variant_results.txt")

        if os.path.exists(file_gip):
            df = pd.read_csv(file_gip, sep="\t")
            df["tool"] = tool
            df["phasing_tool"] = phasing_tool  # Giữ nguyên tên để dễ group sau này
            df["is_gip"] = True
            all_data.append(df)
        else:
            print(f"Warning: Missing GIP file {file_gip}")

if not all_data:
    print("Error: No data found to plot!")
    exit()

df_all = pd.concat(all_data, ignore_index=True)

# --- Calculate mean r² (%) ---
# Group by tool, phasing_tool và flag is_gip
df_summary = (
    df_all.groupby(["tool", "phasing_tool", "is_gip"])
    .agg(mean_r2_pct=("r2", lambda x: x.mean() * 100))
    .reset_index()
)

# --- Assign display labels ---
phasing_display = {
    "beagle": "Beagle 5.5",
    "eagle": "Eagle 2.4",
    "shapeit": "Shapeit 5.1",
}
phasing_order = ["beagle", "eagle", "shapeit"]

# --- Draw a compound diagram ---
for tool in tools:
    subset = df_summary[df_summary["tool"] == tool]
    if subset.empty:
        continue

    # Setup plot
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_ylim(0, 115)  # Tăng giới hạn một chút để hiển thị text bên trên bar

    base_vals, gip_vals, labels = [], [], []

    for ph in phasing_order:
        val_std = subset[(subset["phasing_tool"] == ph) & (subset["is_gip"] == False)]["mean_r2_pct"]
        val_gip = subset[(subset["phasing_tool"] == ph) & (subset["is_gip"] == True)]["mean_r2_pct"]

        # Chỉ thêm vào nếu ít nhất một trong hai có dữ liệu
        if not val_std.empty or not val_gip.empty:
            base_vals.append(val_std.values[0] if not val_std.empty else 0)
            gip_vals.append(val_gip.values[0] if not val_gip.empty else 0)
            labels.append(phasing_display[ph])

    if not labels:
        continue

    x = np.arange(len(labels))
    width = 0.35

    bars1 = ax.bar(x - width / 2, base_vals, width, label="Without GIP", color="#e1812c", edgecolor='black', alpha=0.8)
    bars2 = ax.bar(x + width / 2, gip_vals, width, label="With GIP", color="#3274a1", edgecolor='black', alpha=0.8)


    # Viết giá trị lên đầu cột
    def autolabel(bars):
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.annotate(f'{height:.2f}',
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 3),  # 3 points vertical offset
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=10, fontweight='bold')


    autolabel(bars1)
    autolabel(bars2)

    # --- Trang trí ---
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_xlabel("Phasing Tools", fontsize=14, labelpad=10)
    ax.set_ylabel("Mean R² (%)", fontsize=14, labelpad=10)

    title_text = f"Tool: {tool_label[tool]}\nMean R² Across Phasing Tools (Standard vs GIP)"
    ax.set_title(title_text, fontsize=16, weight='bold', pad=20)

    ax.legend(loc="upper right", fontsize=12, frameon=True)
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    output_name = f"r2_bar_grouped_{tool}_{file_name}.png"
    plt.savefig(output_name, dpi=300, bbox_inches="tight")
    print(f"Saved plot: {output_name}")
    plt.close(fig)