"""Build an HTML comparison from the recorded training and evaluation metrics."""

import argparse
import base64
import io
import json
import re
from html import escape
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARTIFACTS = Path("/artifacts")
METRICS = {
    "loss": "Validation loss",
    "rouge1": "ROUGE-1 F1",
    "rougeL": "ROUGE-L F1",
    "bleu": "BLEU",
    "chrf": "chrF",
    "bertscore_f1": "BERTScore F1",
    "bertscore_precision": "BERTScore precision",
    "bertscore_recall": "BERTScore recall",
    "exact_match": "Exact match (%)",
    "fallback_recall": "Fallback recall (%)",
    "false_fallback_rate": "False fallback rate (%)",
    "generation_examples": "Generated validation answers",
}
PANELS = [
    ("Training and validation loss", {"loss": "Training", "eval_loss": "Validation"}),
    ("ROUGE", {"eval_rouge1": "ROUGE-1", "eval_rougeL": "ROUGE-L"}),
    ("Text similarity", {
        "eval_bleu": "BLEU",
        "eval_chrf": "chrF",
        "eval_exact_match": "Exact match",
        "eval_bertscore_f1": "BERTScore F1",
    }),
    ("Grounding fallback", {"eval_fallback_recall": "Recall", "eval_false_fallback_rate": "False fallback"}),
]


def read_json(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def load_run(preset, run):
    directory = ARTIFACTS / f"aims-{preset}" / run
    adapter = directory / "adapter"
    history = read_json(adapter / "training_history.json", [])
    if not history:
        checkpoints = list(directory.glob("checkpoints/checkpoint-*/trainer_state.json"))
        if checkpoints:
            latest = max(checkpoints, key=lambda file: int(file.parent.name.rsplit("-", 1)[1]))
            history = read_json(latest, {}).get("log_history", [])
    metrics = read_json(adapter / "eval_metrics.json", {})
    return history, metrics


def plot(runs):
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for axis, (title, series) in zip(axes.flat, PANELS, strict=True):
        for index, (model, (history, _)) in enumerate(runs.items()):
            for (key, label), style in zip(series.items(), ("-", "--", ":", "-."), strict=False):
                points = [(row["step"], row[key]) for row in history if key in row and "step" in row]
                if points:
                    steps, values = zip(*points)
                    axis.plot(steps, values, style, color=f"C{index}", marker=".", label=f"{model} · {label}")
        axis.set_title(title)
        axis.set_xlabel("Optimizer step")
        axis.set_ylabel("Loss" if title.startswith("Training") else "Score (0–100)")
        axis.grid(alpha=0.2)
        if axis.lines:
            axis.legend(fontsize="small")
        else:
            axis.text(0.5, 0.5, "No checkpoint metrics recorded", transform=axis.transAxes, ha="center")
    output = io.BytesIO()
    figure.savefig(output, format="png", dpi=120)
    plt.close(figure)
    return base64.b64encode(output.getvalue()).decode("ascii")


def table(runs):
    header = "".join(f"<th>{escape(model)}</th>" for model in runs)
    rows = []
    for key, name in METRICS.items():
        row = [f"<th scope='row'>{name}</th>"]
        for _, metrics in runs.values():
            value = metrics.get(f"final_{key}", metrics.get(f"eval_{key}"))
            display = "—" if value is None else f"{value:g}" if isinstance(value, int) else f"{value:.3f}"
            row.append(f"<td>{display}</td>")
        rows.append("<tr>" + "".join(row) + "</tr>")
    return f"<table><thead><tr><th>Metric</th>{header}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gemma-run", default="full")
    parser.add_argument("--qwen-run", default="full")
    args = parser.parse_args()
    names = {"gemma": args.gemma_run, "qwen": args.qwen_run}
    if any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name) for name in names.values()):
        parser.error("Run names must start with a letter or number and use letters, numbers, underscores or hyphens")
    runs = {f"{preset.title()} ({run})": load_run(preset, run) for preset, run in names.items()}
    if not any(history or metrics for history, metrics in runs.values()):
        parser.error("No training or evaluation metrics found for the selected runs")
    missing = [escape(model) for model, (history, metrics) in runs.items() if not history and not metrics]
    missing_notice = f"<p>No saved training or evaluation data for {', '.join(missing)}.</p>" if missing else ""
    output = ARTIFACTS / "comparison.html"
    output.write_text(f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>AIMS model comparison</title>
<style>
body {{ font: 16px/1.6 system-ui, sans-serif; margin: 2rem auto; max-width: 75rem; padding: 0 1rem; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border-bottom: 1px solid #ccc; padding: .5rem; text-align: left; }}
img {{ width: 100%; height: auto; }}
</style>
<h1>AIMS model comparison</h1>
<h2>Final validation</h2>
{missing_notice}
{table(runs)}
<p>A dash means the selected run has no saved value for that metric.</p>
<p>Scores use the supplied reference answers. Higher scores are better except for loss and false fallback rate.
Compare runs using the same validation split and generation limit.</p>
<h2>Training history</h2>
<p>Periodic validation uses a fixed sample. Final validation uses the full configured split.</p>
<img alt="Four charts showing loss, ROUGE, text similarity, and fallback metrics over optimizer steps"
     src="data:image/png;base64,{plot(runs)}">
</html>
""", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
