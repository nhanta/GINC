import pandas as pd
import glob
import os

# --- Đường dẫn ---
path = "../data/1KGP/output_70/phasing/"
file_name = "1KGP_target_missing_70.phased"
phasing_tools = ["gip", "beagle", "eagle", "shapeit"]

all_data = []

# --- Đọc tất cả file ---
for tool in phasing_tools:
    folder = os.path.join(path, tool)
    pattern = f"{folder}/{file_name}.vcf_per_variant_results.txt"
    for file in glob.glob(pattern):
        df = pd.read_csv(file, sep="\t")
        df["phasing_tool"] = tool
        all_data.append(df)

df_all = pd.concat(all_data)

# --- Tính thống kê trung bình cho từng tool, có IQS ---
df_stats = df_all.groupby("phasing_tool").agg(
    IQS=("IQS", "mean"),        # cần có cột IQS trong file
    R2=("r2", "mean"),
    F_score=("F-score", "mean"),
    Precision=("precision", "mean"),
    Recall=("recall", "mean")
).reset_index()

print(df_stats)
