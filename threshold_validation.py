from pathlib import Path
from datasets import load_dataset
from transformers import pipeline
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
import pandas as pd
import torch


MODEL_NAME = "SamLowe/roberta-base-go_emotions"

TARGET_EMOTIONS = ["anger", "fear", "sadness", "neutral"]

THRESHOLDS = [0.30, 0.40, 0.50, 0.60]


print("Loading validation set...")

validation_data = load_dataset(
    "google-research-datasets/go_emotions",
    "simplified",
    split="validation"
)

label_names = validation_data.features["labels"].feature.names


# Keeping only examples with exactly one gold label overall,
# belonging to one of the four target categories.
strict_examples = []

for example in validation_data:

    gold_labels = [
        label_names[label_id]
        for label_id in example["labels"]
    ]

    if (
        len(gold_labels) == 1
        and gold_labels[0] in TARGET_EMOTIONS
    ):
        strict_examples.append({
            "text": example["text"],
            "gold": gold_labels[0]
        })


print("Strict target validation examples:", len(strict_examples))

device = 0 if torch.cuda.is_available() else -1

classifier = pipeline(
    task="text-classification",
    model=MODEL_NAME,
    top_k=None,
    device=device
)


print("Running classifier...")

outputs = classifier(
    [x["text"] for x in strict_examples],
    batch_size=32,
    truncation=True
)


# ORIGINAL FORCED RULE

forced_predictions = []

for output in outputs:

    scores = {
        item["label"]: item["score"]
        for item in output
    }

    forced_predictions.append(
        max(
            TARGET_EMOTIONS,
            key=lambda emotion: scores[emotion]
        )
    )


gold = [x["gold"] for x in strict_examples]

precision, recall, f1, _ = precision_recall_fscore_support(
    gold,
    forced_predictions,
    labels=TARGET_EMOTIONS,
    average="macro",
    zero_division=0
)

forced_accuracy = accuracy_score(gold, forced_predictions)


print("\nORIGINAL FORCED FOUR-CATEGORY RULE")

print(f"Accuracy:        {forced_accuracy:.4f}")
print(f"Macro Precision: {precision:.4f}")
print(f"Macro Recall:    {recall:.4f}")
print(f"Macro F1:        {f1:.4f}")


# THRESHOLD RULES

results = []

# Including the original decision rule in the comparison.
results.append({
    "Threshold": "No threshold",
    "Accuracy": forced_accuracy,
    "Macro Precision": precision,
    "Macro Recall": recall,
    "Macro F1": f1
})


for threshold in THRESHOLDS:

    predictions = []

    for output in outputs:

        scores = {
            item["label"]: item["score"]
            for item in output
        }

        best_label = max(
            TARGET_EMOTIONS,
            key=lambda emotion: scores[emotion]
        )

        best_score = scores[best_label]

        # Neutral stays neutral.
        # Negative emotions require a minimum score.
        if best_label == "neutral":
            final_label = "neutral"

        elif best_score >= threshold:
            final_label = best_label

        else:
            final_label = "neutral"

        predictions.append(final_label)

    precision, recall, f1, _ = precision_recall_fscore_support(
        gold,
        predictions,
        labels=TARGET_EMOTIONS,
        average="macro",
        zero_division=0
    )

    accuracy = accuracy_score(gold, predictions)

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Macro Precision": precision,
        "Macro Recall": recall,
        "Macro F1": f1
    })


results_df = pd.DataFrame(results)

print("\nTHRESHOLD COMPARISON")
print(results_df.to_string(index=False))


best_row = results_df.loc[
    results_df["Macro F1"].idxmax()
]

print("\nBEST VALIDATION DECISION RULE")
print(best_row)


# SAVING RESULTS

folder = Path(__file__).parent / "Results"
folder.mkdir(exist_ok=True)

results_df.to_csv(
    folder / "threshold_validation_results.csv",
    index=False
)

print("\nResults saved successfully.")