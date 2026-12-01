import matplotlib.pyplot as plt
import numpy as np

# Dữ liệu
tools = ["Beagle 5.5", "Minimac 4", "Impute 5", "GIP 0.1"]

iqs_500 = [0.847896, 0.780487, 0.847342, 0.856990]
r2_500  = [0.814588, 0.742519, 0.815683, 0.816680]
r2_sample_500  = [0.981059, 0.962763, 0.982969, 0.995787]

iqs_300 = [0.897776, 0.820643, 0.896995, 0.913589]
r2_300  = [0.87478,  0.788935, 0.875821, 0.885184]
r2_sample_300  = [0.982386,  0.963860, 0.984249, 0.997274]

x = np.arange(len(tools))  # vị trí trục X
width = 0.35  # độ rộng mỗi cột

fig, ax1 = plt.subplots(figsize=(10, 7))

# --- Trục Y bên trái (IQS) ---
rects1 = ax1.bar(x - width/2, iqs_500, width, label="Mean IQS across Variants - 50% Missing (Rare)", color="#1588c1")
rects2 = ax1.bar(x + width/2, iqs_300, width, label="Mean IQS across Variants - 30% Missing (Rare)", color="#e3b631")

ax1.set_ylabel("IQS (%)", fontsize=14)
ax1.set_ylim(0.6, 1.05)
ax1.set_xticks(x)
ax1.set_xticklabels(tools, fontsize=16)

# Hiển thị % trên trục Y trái
ax1.set_yticklabels([f"{int(t*100)}" for t in ax1.get_yticks()], fontsize=12)

# --- Trục Y bên phải (R²) ---
ax2 = ax1.twinx()
line1, = ax2.plot(x, r2_sample_500, marker="o", color="#C44E52", linestyle="--", label="Mean R² across Samples - 50% Missing (Rare)")
line2, = ax2.plot(x, r2_sample_300, marker="s", color="#1588c1", label="Mean R² across Samples - 30% Missing (Rare)")
line3, = ax2.plot(x, r2_500, marker="o", color="#C44E52", label="Mean R² across Variants - 50% Missing (Rare)")
line4, = ax2.plot(x, r2_300, marker="s", color="#8172B3", label="Mean R² across Variants - 30% Missing (Rare)")
ax2.set_ylabel("R² (%)", fontsize=14)
ax2.set_ylim(0.6, 1.05)

# Hiển thị % trên trục Y phải
ax2.set_yticklabels([f"{int(t*100)}" for t in ax2.get_yticks()], fontsize=12)

# --- Ghi nhãn giá trị trên cột ---
def autolabel(rects, ax):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height*100:.2f}',  # đổi thành %
                    xy=(rect.get_x() + rect.get_width()/2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=12)

autolabel(rects1, ax1)
autolabel(rects2, ax1)

# --- Ghi nhãn giá trị trên line ---
for i, v in enumerate(r2_sample_500):
    ax2.annotate(f"{v*100:.2f}", xy=(x[i], v),
                 xytext=(0, -20), textcoords="offset points",
                 ha="center", color="#C44E52", fontsize=12)

for i, v in enumerate(r2_sample_300):
    ax2.annotate(f"{v*100:.2f}", xy=(x[i], v),
                 xytext=(0, 10), textcoords="offset points",
                 ha="center", color="#8172B3", fontsize=12)

for i, v in enumerate(r2_500):
    ax1.annotate(f"{v*100:.2f}", xy=(x[i], v),
                 xytext=(0, 10), textcoords="offset points",
                 ha="center", color="#C44E52", fontsize=12)

for i, v in enumerate(r2_300):
    ax2.annotate(f"{v*100:.2f}", xy=(x[i], v),
                 xytext=(0, 10), textcoords="offset points",
                 ha="center", color="#8172B3", fontsize=12)

# --- Gộp legend 2 trục ---
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
lines3, labels3 = ax2.get_legend_handles_labels()
lines4, labels4 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2 + lines3 + lines4, labels1 + labels2, loc="lower right", fontsize=14)

# Ẩn ticks và nhãn trục trái/phải
ax1.yaxis.set_ticks([])
# ax1.set_yticklabels([])
ax2.yaxis.set_ticks([])
# ax2.set_yticklabels([])

plt.title("IQS and R² Comparison among Tools", fontsize=16)
plt.tight_layout()

# Lưu ảnh
plt.savefig("iqs_r2_comparison_percent.png", dpi=300, bbox_inches="tight")
plt.show()
