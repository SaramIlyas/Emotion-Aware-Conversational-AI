from datasets import load_dataset
from transformers import pipeline
from sklearn.metrics import (
    precision_recall_fscore_support,
    confusion_matrix,
    accuracy_score
)
import pandas as pd
import numpy as np
import torch
from pathlib import Path

MODEL_NAME = "SamLowe/roberta-base-go_emotions"
TARGET_EMOTIONS = ["anger", "fear", "sadness", "neutral"]
THRESHOLD = 0.50

# LOADING HELD-OUT TEST SET

print("Loading GoEmotions test set...")

test_data = load_dataset(
    "google-research-datasets/go_emotions",
    "simplified",
    split="test"
)

label_names = test_data.features["labels"].feature.names

print("Test examples:", len(test_data))
print("Labels:", len(label_names))


# LOADING CLASSIFIER

device = 0 if torch.cuda.is_available() else -1

classifier = pipeline(
    "text-classification",
    model=MODEL_NAME,
    top_k=None,
    device=device
)

print("Running classifier...")

outputs = classifier(
    list(test_data["text"]),
    batch_size=8,
    truncation=True,
    max_length=512
)


# COLLECTING RESULTS

rows = []

for example, output in zip(test_data, outputs):

    gold_labels = [
        label_names[i]
        for i in example["labels"]
    ]

    scores = {
        item["label"]: item["score"]
        for item in output
    }

    global_top_label = max(scores, key=scores.get)

    forced_label = max(
        TARGET_EMOTIONS,
        key=lambda emotion: scores[emotion]
    )

    target_gold = [
        emotion
        for emotion in TARGET_EMOTIONS
        if emotion in gold_labels
    ]

    rows.append({
        "text": example["text"],
        "gold_labels": ", ".join(gold_labels),
        "number_gold_labels": len(gold_labels),

        "anger_score": scores["anger"],
        "fear_score": scores["fear"],
        "sadness_score": scores["sadness"],
        "neutral_score": scores["neutral"],

        "global_top_label": global_top_label,
        "global_top_score": scores[global_top_label],

        "forced_label": forced_label,
        "forced_score": scores[forced_label],

        "target_gold_labels": ", ".join(target_gold),
        "number_target_gold": len(target_gold),

        "forced_disagrees_global":
            forced_label != global_top_label
    })


df = pd.DataFrame(rows)


# STANDARD MULTI-LABEL PERFORMANCE AT 0.50

y_true = []
y_pred = []

for example, output in zip(test_data, outputs):

    gold_labels = [
        label_names[i]
        for i in example["labels"]
    ]

    scores = {
        item["label"]: item["score"]
        for item in output
    }

    y_true.append([
        1 if emotion in gold_labels else 0
        for emotion in TARGET_EMOTIONS
    ])

    y_pred.append([
        1 if scores[emotion] >= THRESHOLD else 0
        for emotion in TARGET_EMOTIONS
    ])


y_true = np.array(y_true)
y_pred = np.array(y_pred)

precision, recall, f1, support = precision_recall_fscore_support(
    y_true,
    y_pred,
    average=None,
    zero_division=0
)

standard_metrics = pd.DataFrame({
    "Emotion": TARGET_EMOTIONS,
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "Support": support
})

print("\nSTANDARD MULTI-LABEL PERFORMANCE")
print(standard_metrics.to_string(index=False))


# FINAL FOUR-CATEGORY EVALUATION

strict_target = df[
    (df["number_gold_labels"] == 1)
    &
    (df["number_target_gold"] == 1)
].copy()


y_true_final = strict_target["target_gold_labels"].tolist()
y_pred_final = strict_target["forced_label"].tolist()


precision, recall, f1, support = precision_recall_fscore_support(
    y_true_final,
    y_pred_final,
    labels=TARGET_EMOTIONS,
    average=None,
    zero_division=0
)

final_metrics = pd.DataFrame({
    "Emotion": TARGET_EMOTIONS,
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "Support": support
})


accuracy = accuracy_score(y_true_final, y_pred_final)

macro_precision, macro_recall, macro_f1, _ = (
    precision_recall_fscore_support(
        y_true_final,
        y_pred_final,
        labels=TARGET_EMOTIONS,
        average="macro",
        zero_division=0
    )
)


print("\nFINAL FOUR-CATEGORY EVALUATION")
print(final_metrics.to_string(index=False))

print("\nOverall:")
print(f"Examples:        {len(strict_target)}")
print(f"Accuracy:        {accuracy:.4f}")
print(f"Macro Precision: {macro_precision:.4f}")
print(f"Macro Recall:    {macro_recall:.4f}")
print(f"Macro F1:        {macro_f1:.4f}")


# MAJORITY-CLASS BASELINE

majority_class = strict_target["target_gold_labels"].mode()[0]

majority_accuracy = (
    strict_target["target_gold_labels"] == majority_class
).mean()

print("\nMAJORITY-CLASS BASELINE")
print("Majority class:", majority_class)
print(f"Baseline accuracy: {majority_accuracy:.2%}")
print(f"Improvement: {(accuracy - majority_accuracy) * 100:.2f} percentage points")


# CONFUSION MATRIX

cm = confusion_matrix(
    y_true_final,
    y_pred_final,
    labels=TARGET_EMOTIONS
)

cm_df = pd.DataFrame(
    cm,
    index=[f"True {x}" for x in TARGET_EMOTIONS],
    columns=[f"Pred {x}" for x in TARGET_EMOTIONS]
)

print("\nCONFUSION MATRIX")
print(cm_df)


# CLASSIFICATION DIAGNOSTICS

disagreement = (
    strict_target["forced_disagrees_global"].mean()
)

print("\nCLASSIFICATION DIAGNOSTICS")
print("Global-top disagreement:", f"{disagreement:.2%}")

low_score_rate = (
    strict_target["forced_score"] < 0.50
).mean()

print(
    "Maximum restricted score below 0.50:",
    f"{low_score_rate:.2%}"
)


# DATASET COMPOSITION

print("\nDATASET COMPOSITION")

print(
    "No target emotion:",
    (df["number_target_gold"] == 0).sum()
)

print(
    "Exactly one target emotion:",
    (df["number_target_gold"] == 1).sum()
)

print(
    "Multiple target emotions:",
    (df["number_target_gold"] > 1).sum()
)

excluded = (
    (df["number_target_gold"] == 1)
    &
    (df["number_gold_labels"] > 1)
).sum()

print("Excluded samples with additional non-target labels:", excluded)
print("Final restricted test subset:", len(strict_target))


# SAVING RESULTS

folder = Path(__file__).parent / "Results"
folder.mkdir(exist_ok=True)

standard_metrics.to_csv(
    folder / "standard_multilabel_metrics.csv", index=False
)

final_metrics.to_csv(
    folder / "final_four_category_metrics.csv", index=False
)

cm_df.to_csv(
    folder / "final_four_category_confusion_matrix.csv"
)

print("\nFiles saved successfully.")
