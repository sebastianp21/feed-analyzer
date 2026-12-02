"""Tests for evaluate.py helpers. No models are loaded."""

import json

import pandas as pd

import evaluate as ev


def test_is_fine_tuned_checks_labels(tmp_path):
    ours = tmp_path / "ours"
    ours.mkdir()
    labels = {str(i): c for i, c in enumerate(ev.CATEGORIES)}
    (ours / "config.json").write_text(json.dumps({"id2label": labels}))

    nli = tmp_path / "nli"
    nli.mkdir()
    nli_labels = {"0": "contradiction", "1": "neutral", "2": "entailment"}
    (nli / "config.json").write_text(json.dumps({"id2label": nli_labels}))

    assert ev.is_fine_tuned(ours)
    assert not ev.is_fine_tuned(nli)
    assert not ev.is_fine_tuned(tmp_path / "missing")


def test_stratified_sample_keeps_category_shares():
    df = pd.DataFrame({
        "text": [f"post {i}" for i in range(400)],
        "category": [c for c in ev.CATEGORIES for _ in range(100)],
    })
    sample = ev.stratified_sample(df, 40)
    assert len(sample) == 40
    assert sample["category"].value_counts().to_dict() == {c: 10 for c in ev.CATEGORIES}
    assert ev.stratified_sample(df, 40).equals(sample)  # same seed, same posts
    assert len(ev.stratified_sample(df, 1000)) == 400  # n bigger than df: everything


def test_score_counts_correctly():
    true = ["news", "news", "outrage", "other"]
    predicted = ["news", "clickbait", "outrage", "outrage"]
    confidence = [0.9, 0.4, 0.8, 0.3]

    summary, report, confusion = ev.score(true, predicted, confidence)

    assert summary["posts"] == 4
    assert summary["accuracy"] == 0.5
    assert summary["uncertain_share"] == 0.5
    assert confusion.loc["news", "clickbait"] == 1  # row = true, column = predicted
    assert confusion.loc["other", "outrage"] == 1
    assert confusion.values.sum() == 4
    assert report.loc["outrage", "precision"] == 0.5
    assert report.loc["outrage", "recall"] == 1.0
    assert report.loc["clickbait", "support"] == 0


def test_find_models_empty_list_means_none():
    assert ev.find_models([]) == {}
