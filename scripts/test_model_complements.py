from pathlib import Path

import pandas as pd
import numpy as np
from evaluate import clean_predictions, evaluate, load_classes, load_truth, read_predictions


# Add one entry for each model run you want to compare.
# The name becomes the column header in the comparison report.
model_folders = {
    "cnn": "outputs/test_confidence_column1412",
    "rf": "outputs/rf",
}

# Load the true labels for the test split. These are the labels to compare against.
df3 = load_truth("uvp6net-test", 1, Path("data/uvp6net"))
df3 = df3.rename(columns={"label": "true_label"})
truth = df3.rename(columns={"true_label": "label"})
classes = load_classes()

# Score each model folder against the same test labels.
prediction_files = {}
prediction_frames = {}
model_results = {}

for model_name, folder in model_folders.items():
    prediction_file = Path(folder) / "predictions_uvp6net_test.csv"
    prediction_files[model_name] = prediction_file
    prediction_frames[model_name] = pd.read_csv(prediction_file, dtype={"object_id": str})

    predictions = clean_predictions(read_predictions(prediction_file), 1, classes)
    model_results[model_name] = evaluate(truth, predictions, 1, classes)

# Add the overall scores to the comparison dataframe.
metric_rows = []
overall_metrics = [
    ("accuracy", "accuracy"),
    ("balanced accuracy", "balanced_accuracy"),
    ("macro F1", "macro_f1"),
]

for metric_label, metric_name in overall_metrics:
    row = {"metric": metric_label}
    for model_name in model_folders:
        row[model_name] = model_results[model_name]["metrics"]["unweighted"][metric_name]
    metric_rows.append(row)

# Add precision, recall, and F1 for each class.
for class_name in model_results[list(model_folders)[0]]["table"].index:
    for metric_name in ("precision", "recall", "f1"):
        row = {"metric": f"{class_name} {metric_name}"}
        for model_name in model_folders:
            row[model_name] = model_results[model_name]["table"].loc[class_name, metric_name]
        metric_rows.append(row)

dfmetrics = pd.DataFrame(metric_rows)
output_dir = Path("outputs/comparisontest")
output_dir.mkdir(parents=True, exist_ok=True)

dfmetrics.to_csv(output_dir / "model_comparison1.csv", index=False)
print(dfmetrics)


