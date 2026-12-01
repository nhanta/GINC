import pandas as pd
import matplotlib.pyplot as plt
import glob
import os
import numpy as np

# --- Data path ---
path = "../data/HGDP/output/imputing/"
file_name = "HGDP_chr7_50Kb_OMNI_missing.imputed"

tools = ["beagle", "impute", "minimac"]
phasing_tools = ["beagle", "eagle", "shapeit"]
tool_label = {"beagle": "Beagle 5.5", "impute": "Impute 5", "minimac": "Minimac 4"}

# --- Read data ---
all_data = []
for tool in tools:
    for phasing_tool in phasing_tools:
        # without gip
        folder = os.path.join(path, tool, phasing_tool)
        for file in glob.glob(f"{folder}/{file_name}.vcf_per_variant_results.txt"):
            df = pd.read_csv(file, sep="\t")
            df["tool"] = tool
            df["phasing_tool"] = phasing_tool
            all_data.append(df)

        # with gip
        folder = os.path.join(path, "gip", tool, phasing_tool)
        for file in glob.glob(f"{folder}/{file_name}.vcf_per_variant_results.txt"):
            df = pd.read_csv(file, sep="\t")
            df["tool"] = tool
            df["phasing_tool"] = "gip_" + phasing_tool
            all_data.append(df)

df_all = pd.concat(all_data, ignore_index=True)

# --- Calculate mean r² (%) ---
df_summary = (
    df_all.groupby(["tool", "phasing_tool"])
    .agg(mean_r2_pct=("IQS", lambda x: x.mean()* 100))
    .reset_index()
)

# --- Assign display labels ---
phasing_labels = {
    "beagle": "Beagle 5.5",
    "eagle": "Eagle 2.4",
    "shapeit": "Shapeit 5.1",
}
phasing_order = ["beagle", "eagle", "shapeit"]

# --- Draw a compound diagram ---
for tool in tools:
    plt.figure(figsize=(10, 7))
    fig, ax = plt.subplots()
    ax.set_ylim(0, 100)
    ax.tick_params(axis='y', labelsize=12)

    subset = df_summary[df_summary["tool"] == tool]

    base_vals, gip_vals, labels = [], [], []
    for ph in phasing_order:
        base = subset[subset["phasing_tool"] == ph]["mean_r2_pct"]
        gip = subset[subset["phasing_tool"] == "gip_" + ph]["mean_r2_pct"]
        if not base.empty and not gip.empty:
            base_vals.append(base.values[0])
            gip_vals.append(gip.values[0])
            labels.append(phasing_labels[ph])

    x = np.arange(len(labels))
    width = 0.35

    bars1 = plt.bar(x - width/2, base_vals, width, label="Without Gip 0.1", color="#e1812c")
    bars2 = plt.bar(x + width/2, gip_vals, width, label="With Gip 0.1", color="#3274a1")

    # Write the value at the top of the column
    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2, h + 0.8, f"{h:.2f}",
                     ha='center', va='bottom', fontsize=11)

    # --- Academic decoration ---
    plt.xticks(x, labels, fontsize=12)
    plt.xticks(x, labels, fontsize=12)
    plt.xlabel("Phasing tools", fontsize=14)
    plt.ylabel("Mean IQS (%)", fontsize=14)

    plt.title(f"{tool_label[tool]}", fontsize=16, weight='normal')
    plt.legend(loc="upper right", fontsize=12)
    plt.tight_layout(rect=[-0.3, -0.3, 0.95, 0.95])  #
    plt.grid(True, axis="y", linestyle="--", alpha=0.6)

    # plt.tight_layout()
    plt.savefig(f"IQS_bar_grouped.{tool}.{file_name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
