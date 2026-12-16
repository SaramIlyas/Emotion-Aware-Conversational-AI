from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
import numpy as np

matrix = np.array([
    [79, 0, 2, 50],
    [0, 51, 5, 9],
    [1, 2, 80, 19],
    [30, 5, 30, 1541]
])

labels = ["Anger", "Fear", "Sadness", "Neutral"]

fig, ax = plt.subplots(figsize=(7, 5))

ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=labels
).plot(cmap="Blues", values_format="d", ax=ax)

ax.set_xlabel("Predicted category")
ax.set_ylabel("Actual category")

plt.tight_layout()

plt.savefig(
    Path(__file__).parent / "figures_final" / "Confusion_Matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()