"""Measure how fast and how big each model is, on CPU only.

Usage (from the model/ folder):
    python benchmark.py                        # every model in output/
    python benchmark.py --models distilbert-v2
    python benchmark.py --zero-shot            # also BART zero-shot (slow: minutes)
    python benchmark.py --threads 1            # pin torch to one CPU thread

For each model it reports:
    ms_per_post_batch1   median time to classify one post on its own
    ms_per_batch20       median time to classify a batch of 20 posts
    ms_per_post_batch20  the same, divided by 20
    size_mb              size of the weight files on disk
    parameters           number of model parameters

Posts are real posts from val.csv (never test.csv), cleaned the way the server
cleans them. Each measurement has warm-up runs first, then reports the median of
several timed runs. Timing goes through the server's own Classifier, so it
includes the tokenizer and pipeline overhead a live request pays.

Output: results/benchmark.csv, plus a table printed to the terminal.
"""

import argparse
import os
import platform
import statistics
import time
from pathlib import Path

import pandas as pd

from evaluate import RESULTS_DIR, ZERO_SHOT_MODEL, find_models, stratified_sample
from prepare_data import PROCESSED_DIR
from app import config  # noqa: E402  (server package; path set by prepare_data)
from app.preprocess import normalize_text  # noqa: E402

BATCH_SIZE = 20  # roughly one screen of posts sent by the extension
WEIGHT_SUFFIXES = {".safetensors", ".bin"}
NOT_WEIGHTS = {"training_args.bin"}  # saved by the Trainer, not part of the model


# ---------- Small pure helpers (covered by tests) ----------


def median_ms(seconds):
    """Median of a list of durations in seconds, in milliseconds."""
    if not seconds:
        raise ValueError("no timings")
    return statistics.median(seconds) * 1000


def make_batches(texts, size, count):
    """count batches of `size` consecutive texts, no text used twice."""
    if size * count > len(texts):
        raise ValueError(f"need {size * count} texts for {count} batches of {size}, got {len(texts)}")
    return [texts[i * size:(i + 1) * size] for i in range(count)]


def weight_files(folder):
    """The model weight files in folder. Prefers .safetensors when both formats are
    there (that's what transformers loads), and skips training_args.bin."""
    files = [
        f for f in Path(folder).iterdir()
        if f.suffix in WEIGHT_SUFFIXES and f.name not in NOT_WEIGHTS
    ]
    safetensors = [f for f in files if f.suffix == ".safetensors"]
    return sorted(safetensors or files)


def size_mb(files):
    """Total size of files in MB (10^6 bytes). Follows symlinks (Hugging Face cache)."""
    return sum(Path(f).stat().st_size for f in files) / 1e6


def count_parameters(model):
    """Number of parameters in a torch model."""
    return sum(p.numel() for p in model.parameters())


# ---------- Timing ----------


def time_calls(classify, batches, warmup):
    """Run classify on the first `warmup` batches untimed, then time each of the rest."""
    for batch in batches[:warmup]:
        classify(batch)
    seconds = []
    for batch in batches[warmup:]:
        start = time.perf_counter()
        classify(batch)
        seconds.append(time.perf_counter() - start)
    return seconds


def model_folder(name, path):
    """Local folder holding the weights. Hub models are looked up in the HF cache."""
    if Path(path).is_dir():
        return Path(path)
    from huggingface_hub import try_to_load_from_cache

    for filename in ("model.safetensors", "pytorch_model.bin"):
        cached = try_to_load_from_cache(str(path), filename)
        if isinstance(cached, str):
            return Path(cached).parent
    raise SystemExit(f"Could not find the downloaded weights for {name} ({path})")


def benchmark(name, path, texts, runs_single, runs_batch, warmup):
    from app.classifier import Classifier  # imported here: loads torch/transformers

    print(f"\n=== {name} ===")
    classifier = Classifier(str(path), batch_size=BATCH_SIZE)

    singles = make_batches(texts, 1, warmup + runs_single)
    single_seconds = time_calls(classifier.classify, singles, warmup)

    batches = make_batches(texts, BATCH_SIZE, warmup + runs_batch)
    batch_seconds = time_calls(classifier.classify, batches, warmup)

    batch_ms = median_ms(batch_seconds)
    row = {
        "model": name,
        "ms_per_post_batch1": median_ms(single_seconds),
        "ms_per_batch20": batch_ms,
        "ms_per_post_batch20": batch_ms / BATCH_SIZE,
        "size_mb": size_mb(weight_files(model_folder(name, path))),
        "parameters": count_parameters(classifier.pipe.model),
        "runs_batch1": runs_single,
        "runs_batch20": runs_batch,
        "warmup": warmup,
    }
    print(f"batch of 1: {row['ms_per_post_batch1']:.1f} ms/post   "
          f"batch of {BATCH_SIZE}: {batch_ms:.0f} ms ({row['ms_per_post_batch20']:.1f} ms/post)   "
          f"{row['size_mb']:.0f} MB   {row['parameters'] / 1e6:.1f}M parameters")
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*",
                        help="folder names in output/ (default: all fine-tuned models there; "
                             "--models with no names: none, e.g. for zero-shot only)")
    parser.add_argument("--zero-shot", action="store_true",
                        help=f"also benchmark {ZERO_SHOT_MODEL} (slow: several minutes on CPU)")
    parser.add_argument("--runs", type=int, default=30, help="timed batch-of-1 runs per model")
    parser.add_argument("--batch-runs", type=int, default=10,
                        help=f"timed batch-of-{BATCH_SIZE} runs per model")
    parser.add_argument("--warmup", type=int, default=3, help="untimed runs before timing")
    parser.add_argument("--threads", type=int, help="torch CPU threads (default: torch's choice)")
    parser.add_argument("--out", default=str(RESULTS_DIR / "benchmark.csv"))
    args = parser.parse_args()

    # CPU only, even on a machine with a GPU. Must be set before torch is imported.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    if args.threads:
        torch.set_num_threads(args.threads)

    models = find_models(args.models)
    if args.zero_shot:
        models["bart-zero-shot"] = ZERO_SHOT_MODEL
    if not models:
        raise SystemExit("No fine-tuned models in output/. Train one, or use --zero-shot.")

    # Enough distinct val posts that no post is timed twice in the batch-of-20 runs.
    needed = max(args.warmup + args.runs, (args.warmup + args.batch_runs) * BATCH_SIZE)
    val = pd.read_csv(PROCESSED_DIR / "val.csv")
    sample = stratified_sample(val, needed).sample(frac=1, random_state=42)  # mix categories
    texts = [normalize_text(t)[: config.MAX_CHARS] for t in sample["text"]][:needed]
    if len(texts) < needed:
        raise SystemExit(f"val.csv has {len(texts)} posts, need {needed}: lower --runs/--batch-runs")

    threads = torch.get_num_threads()
    print(f"CPU: {platform.processor() or platform.machine()}, torch threads: {threads}, "
          f"posts from val.csv: {len(texts)}")

    rows = [benchmark(name, path, texts, args.runs, args.batch_runs, args.warmup)
            for name, path in models.items()]
    table = pd.DataFrame(rows).assign(threads=threads)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.round(2).to_csv(out, index=False)

    shown = table[["model", "ms_per_post_batch1", "ms_per_batch20", "ms_per_post_batch20",
                   "size_mb", "parameters"]]
    print("\nCPU benchmark (median ms):")
    print(shown.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
