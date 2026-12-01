import matplotlib.pyplot as plt
import numpy as np

epochs = [200, 500, 1000, 2000]

# Plus copying regularizer
plus_r2_samples = [0.995726, 0.995738, 0.995806, 0.995805]
plus_iqs        = [0.856319, 0.856635, 0.857456, 0.857298]
plus_r2_var     = [0.815541, 0.815919, 0.817295, 0.817078]

# No copying regularizer
no_r2_samples = [0.99301, 0.995022, 0.995147, 0.995164]
no_iqs        = [0.829398, 0.846858, 0.849731, 0.850077]
no_r2_var     = [0.748387, 0.786289, 0.793932, 0.794742]

plt.figure(figsize=(10, 7))

# --- Vẽ từng cặp + tô vùng chênh lệch ---
def plot_with_fill(x, y_plus, y_no, label, color, marker):
    # Vẽ 2 đường
    plt.plot(x, y_plus, marker=marker, color=color, linestyle="-", label=f"{label} (+CopyReg)")
    plt.plot(x, y_no, marker=marker, color=color, linestyle="--", label=f"{label} (NoCopyReg)")
    # Tô vùng chênh lệch
    plt.fill_between(x, y_plus, y_no, color=color, alpha=0.15)
    # Hiển thị giá trị %
    for xi, yi in zip(x, y_plus):
        plt.text(xi, yi+0.003, f"{yi*100:.2f}", ha="center", fontsize=12, color=color)

# Mỗi metric 1 màu khác
plot_with_fill(epochs, plus_r2_samples, no_r2_samples, "Mean R² across Samples", "#1588c1", "o")
plot_with_fill(epochs, plus_iqs, no_iqs, "Mean IQS across Variants", "#dd8911", "s")
plot_with_fill(epochs, plus_r2_var, no_r2_var, "Mean R² across Variants", "#2ca02c", "^")

plt.yticks(plt.yticks()[0], [f"{int(t*100)}" for t in plt.yticks()[0]], fontsize=12)
plt.xticks(fontsize=12)
plt.ylim(0.72, 1.02)
plt.xlabel("Epochs", fontsize=14)
plt.ylabel("Metric Value (%)", fontsize=14)
plt.title("Performance Metrics With and Without the Copying Regularizer", fontsize=16)
plt.legend(fontsize=14, loc="center right", bbox_to_anchor=(1, 0.7))
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("Regularizer_comparison_area.png", dpi=300, bbox_inches="tight")
plt.show()
