from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
import pandas as pd

root = Path(__file__).parent

matrix = pd.read_csv(
    root / "Results" / "final_four_category_confusion_matrix.csv",
    index_col=0
).to_numpy()

labels = ["Anger", "Fear", "Sadness", "Neutral"]

fig, ax = plt.subplots(figsize=(7, 5))

ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=labels
).plot(cmap="Blues", values_format="d", ax=ax)

ax.set_xlabel("Predicted category")
ax.set_ylabel("Actual category")

plt.tight_layout()

folder = root / "figures_final"
folder.mkdir(exist_ok=True)

plt.savefig(
    folder / "Confusion_Matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()