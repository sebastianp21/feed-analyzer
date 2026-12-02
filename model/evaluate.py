"""Score trained models on the held-out test split (or val).

Usage (from the model/ folder):
    python evaluate.py                          # every model in output/, on test.csv
    python evaluate.py --models modernbert roberta
    python evaluate.py --zero-shot 300          # also score BART zero-shot on 300 posts
    python evaluate.py --split val --limit 100  # quick check, doesn't touch test

Each model goes through the server's own Classifier, with the same cleanup the
server applies, so scores reflect what the extension would get.

Output in results/<split>/:
    summary.csv                 one row per model: accuracy, macro-F1, % uncertain
    <model>_report.csv          precision, recall, F1 and support per category
    <model>_confusion.csv/.png  rows = true category, columns = predicted
    <model>_predictions.csv     every post with its true and predicted category

The test split is for final scoring only: don't tune anything on these results.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from prepare_data import CATEGORIES, MODEL_DIR, PROCESSED_DIR, SEED
from app import config  # noqa: E402  (server package; path set by prepare_data)
from app.preprocess import normalize_text  # noqa: E402

OUTPUT_DIR = MODEL_DIR / "output"
RESULTS_DIR = MODEL_DIR / "results"
ZERO_SHOT_MODEL = "facebook/bart-large-mnli"
UNCERTAIN_BELOW = 0.5  # same threshold the popup will use for "uncertain"


# ---------- Small pure helpers (covered by tests) ----------


def is_fine_tuned(model_dir):
    """True if model_dir holds a model whose labels are exactly our 4 categories."""
    config_file = Path(model_dir) / "config.json"
    if not config_file.exists():
        return False
    labels = json.loads(config_file.read_text()).get("id2label", {}).values()
    return set(labels) == set(CATEGORIES)


def find_models(names=None):
    """{name: path} for the fine-tuned models in output/.
    names=None means all of them; a list (even empty) means only those."""
    found = {
        path.name: path
        for path in sorted(OUTPUT_DIR.iterdir()) if path.is_dir() and is_fine_tuned(path)
    } if OUTPUT_DIR.exists() else {}
    if names is not None:
        missing = [n for n in names if n not in found]
        if missing:
            raise SystemExit(f"Not found in {OUTPUT_DIR}: {missing}. Available: {list(found)}")
        found = {n: found[n] for n in names}
    return found


def stratified_sample(df, n, seed=SEED):
    """About n rows with the same share of each category as df."""
    if n >= len(df):
        return df
    sample = df.groupby("category").sample(frac=n / len(df), random_state=seed)
    return sample.reset_index(drop=True)


def score(true, predicted, confidence):
    """Summary scores, per-category report and confusion matrix as DataFrames."""
    summary = {
        "posts": len(true),
        "accuracy": accuracy_score(true, predicted),
        "macro_f1": f1_score(true, predicted, labels=CATEGORIES, average="macro", zero_division=0),
        "uncertain_share": float((pd.Series(confidence) < UNCERTAIN_BELOW).mean()),
    }
    precision, recall, f1, support = precision_recall_fscore_support(
        true, predicted, labels=CATEGORIES, zero_division=0
    )
    report = pd.DataFrame(
        {"precision": precision, "recall": recall, "f1": f1, "support": support},
        index=pd.Index(CATEGORIES, name="category"),
    )
    confusion = pd.DataFrame(
        confusion_matrix(true, predicted, labels=CATEGORIES),
        index=pd.Index(CATEGORIES, name="true"),
        columns=pd.Index(CATEGORIES, name="predicted"),
    )
    return summary, report, confusion


# ---------- Running models and saving results ----------


def predict(model_path, texts, batch_size):
    """Classify texts the way the server does. Returns (results, seconds)."""
    from app.classifier import Classifier  # imported here: loads torch/transformers

    classifier = Classifier(str(model_path), batch_size=batch_size)
    cleaned = [normalize_text(text)[: config.MAX_CHARS] for text in texts]
    start = time.perf_counter()
    results = classifier.classify(cleaned)
    return results, time.perf_counter() - start


def save_confusion_png(confusion, title, path):
    import matplotlib

    matplotlib.use("Agg")  # no display needed (works on servers and Colab)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(confusion.values, cmap="Blues")
    ax.set_xticks(range(len(CATEGORIES)), CATEGORIES, rotation=30)
    ax.set_yticks(range(len(CATEGORIES)), CATEGORIES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    biggest = confusion.values.max()
    for i in range(len(CATEGORIES)):
        for j in range(len(CATEGORIES)):
            value = confusion.values[i, j]
            ax.text(j, i, value, ha="center", va="center",
                    color="white" if value > biggest / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate(name, model_path, df, split, out_dir, batch_size):
    print(f"\n=== {name} ({len(df)} posts) ===")
    results, seconds = predict(model_path, df["text"].tolist(), batch_size)
    predicted = [r["category"] for r in results]
    confidence = [r["confidence"] for r in results]

    summary, report, confusion = score(df["category"].tolist(), predicted, confidence)
    summary = {"model": name, **summary, "seconds_per_post": seconds / len(df)}

    report.round(4).to_csv(out_dir / f"{name}_report.csv")
    confusion.to_csv(out_dir / f"{name}_confusion.csv")
    save_confusion_png(confusion, f"{name}: {split} split", out_dir / f"{name}_confusion.png")
    df.assign(predicted=predicted, confidence=confidence).to_csv(
        out_dir / f"{name}_predictions.csv", index=False
    )

    print(f"accuracy={summary['accuracy']:.3f}  macro-F1={summary['macro_f1']:.3f}  "
          f"uncertain={summary['uncertain_share']:.1%}  {summary['seconds_per_post'] * 1000:.0f} ms/post")
    print(report.round(3).to_string())
    print(confusion.to_string())
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*",
                        help="folder names in output/ (default: all fine-tuned models there; "
                             "--models with no names: none, e.g. for zero-shot only)")
    parser.add_argument("--split", choices=["test", "val"], default="test")
    parser.add_argument("--zero-shot", type=int, default=0, metavar="N",
                        help=f"also score {ZERO_SHOT_MODEL} on N posts (slow: ~2.4 s/post on CPU)")
    parser.add_argument("--limit", type=int,
                        help="score only this many posts per model (quick check)")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--out", help="output folder (default: results/<split>)")
    args = parser.parse_args()

    df = pd.read_csv(PROCESSED_DIR / f"{args.split}.csv")
    if args.limit:
        df = stratified_sample(df, args.limit)
    out_dir = Path(args.out or RESULTS_DIR / args.split)
    out_dir.mkdir(parents=True, exist_ok=True)

    models = find_models(args.models)
    if not models and not args.zero_shot:
        raise SystemExit(f"No fine-tuned models in {OUTPUT_DIR}. Train one, or use --zero-shot N.")

    summaries = [evaluate(name, path, df, args.split, out_dir, args.batch_size) for name, path in models.items()]
    if args.zero_shot:
        sample = stratified_sample(df, args.zero_shot)
        summaries.append(evaluate("bart-zero-shot", ZERO_SHOT_MODEL, sample, args.split, out_dir, args.batch_size))

    summary = pd.DataFrame(summaries).sort_values("macro_f1", ascending=False)
    summary_file = out_dir / "summary.csv"
    summary.round(4).to_csv(summary_file, index=False)
    print(f"\nSummary ({args.split} split):")
    print(summary.round(3).to_string(index=False))
    print(f"\nWrote {out_dir}")
    print("Note: ms/post here includes batching on this machine; benchmark.py measures speed properly.")


if __name__ == "__main__":
    main()
