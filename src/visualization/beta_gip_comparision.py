import matplotlib.pyplot as plt
import numpy as np

# Dữ liệu
beta = np.array([1000, 100, 10, 1])  # thay 0 bằng 1 cho log scale
metrics = {
    "IQS": [0.85667, 0.85667, 0.85666, 0.852206],
    "r2": [0.814923, 0.808023, 0.801181, 0.800605],
    "F-score": [0.978404, 0.978103, 0.977803, 0.953692],
    "precision": [0.97445, 0.973985, 0.973553, 0.940879],
    "recall": [0.986883, 0.986882, 0.986879, 0.973847]
}

plt.figure(figsize=(8, 5), dpi=300)

for metric, values in metrics.items():
    values_percent = [v * 100 for v in values]
    plt.plot(beta, values_percent, marker="o", label=metric)

# Log scale cho trục X
plt.xscale("log")

# Gán nhãn trục X theo yêu cầu
plt.xticks([1, 10, 100, 1000], ["0", "10", "100", "1000"])

# Nhãn trục
plt.xlabel("Beta (log scale)")
plt.ylabel("Value (%)")

# Thêm grid mờ cho dễ nhìn
plt.grid(True, which="both", linestyle="--", alpha=0.6)

# Hiển thị legend
plt.legend()
plt.tight_layout()

# Lưu ảnh độ phân giải cao
plt.savefig("metrics_vs_beta.png", dpi=300)
plt.show()
