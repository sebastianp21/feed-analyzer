# Feed Analyzer: Model Results (Phase 3)

*As of 2026-12-04*

All three fine-tuned models were retrained on the third data version (16,000 posts) and scored on the held-out test split. **Twitter-RoBERTa is the winner**, with 0.866 test macro-F1. The zero-shot baseline reaches 0.539. Most of the remaining errors come from noisy labels in the source datasets, not from the models.

## Data versions

| Version | Date | Posts | Split (train / val / test) | What changed |
|---------|------|-------|----------------------------|--------------|
| v1 | Oct 27 | 8,000 | 5,600 / 1,200 / 1,200 | First version. Had a length shortcut: almost no short "other" posts |
| v2 | Oct 28 | 8,000 | 5,600 / 1,200 / 1,200 | Length shortcut fixed: half of "other" now comes from the TweetEval emoji subset |
| **v3** | **Dec 1** | **16,000** | **11,200 / 2,400 / 2,400** | Mentions and links removed from all text. TweetTopic's `{@Name@}` markers kept as plain names. 4,000 posts per category |

**Why v3:** mentions and links revealed which dataset a post came from. `@user` was in 99–100% of TweetTopic posts but only 5–6% of clickbait and outrage posts, and `http` appeared only in TweetTopic. A model could learn "has a mention → news or other" instead of reading the wording. `prepare_data.py` now prints a per-source check of links, mentions, hashtags and emoji, and links and mentions are 0% in every source. The same `normalize_text()` cleans both the training data and live posts, so the server sees text in the same form.

The split is stratified, with seed 42, and the test split has never been used for training or tuning.

## Validation scores across runs

| Run | Data | Val posts | ModernBERT | Twitter-RoBERTa | DistilBERT |
|-----|------|-----------|------------|-----------------|------------|
| Oct 27 | v1 | 1,200 | 0.869 | 0.879 | 0.877 |
| Dec 3, first Colab run | v2 | 1,200 | 0.866 | 0.866 | 0.861 |
| **Dec 3, final** | **v3** | **2,400** | **0.856** | **0.869** | **0.851** |

The numbers are validation macro-F1. The first Dec 3 run cloned the old `phase_2` branch by mistake, so it used v2; those models were discarded. Scores dropped a little each time a shortcut was removed. The shortcuts made validation look easier than the live feed. With 2,400 validation posts, 1 point of accuracy is about 24 posts.

Sources: `model/output/<model>/val_metrics.json` for the final run, and the Colab output for the earlier runs.

## Test-set comparison

The test split has 2,400 posts, 600 per category. BART zero-shot was scored on a stratified sample of 300 test posts because it is slow, so its numbers are less precise. Speed is the median over repeated runs on a laptop CPU (Intel i7-1165G7, 4 torch threads), after warm-up runs.

| Model | Test accuracy | Test macro-F1 | F1 clickbait | F1 news | F1 outrage | F1 other | ms/post (CPU) | ms/batch of 20 | Size on disk | Parameters |
|-------|---------------|---------------|--------------|---------|------------|----------|---------------|----------------|--------------|------------|
| BART-MNLI (zero-shot) | 0.560 | 0.539 | 0.494 | 0.440 | 0.753 | 0.468 | 471 | 14,627 | 1,629 MB | 407.3M |
| DistilBERT | 0.855 | 0.855 | 0.826 | 0.776 | 0.948 | 0.868 | 25 | 410 | 268 MB | 67.0M |
| ModernBERT | 0.855 | 0.855 | 0.825 | 0.779 | 0.943 | 0.875 | 64 | 1,159 | 598 MB | 149.6M |
| **Twitter-RoBERTa** | **0.866** | **0.866** | **0.839** | **0.793** | 0.940 | **0.892** | 48 | 805 | 499 MB | 124.6M |

Sources:
- Scores: `model/results/test/summary.csv` and `model/results/test/<model>_report.csv`, from `python evaluate.py --zero-shot 300`.
- Fine-tuned model speed and size: `model/results/benchmark.csv`, from `python benchmark.py`.
- BART speed and size: `model/results/benchmark_bart.csv`, from `python benchmark.py --models --zero-shot`.

### Is RoBERTa's lead real?

Bootstrap over the same 2,400 test posts (2,000 resamples, seed 42):

| Comparison | Macro-F1 difference | 95% range |
|------------|---------------------|-----------|
| RoBERTa − DistilBERT | +1.2 points | +0.0 to +2.4 |
| RoBERTa − ModernBERT | +1.1 points | −0.2 to +2.3 |
| ModernBERT − DistilBERT | +0.1 points | −1.2 to +1.4 |

RoBERTa is probably slightly better, but the margin is small. ModernBERT and DistilBERT are tied.

## Choosing the winner

Rule from the proposal: highest test macro-F1, with speed breaking ties.

- **ModernBERT is ruled out.** It is slower, bigger and less accurate than RoBERTa.
- **Twitter-RoBERTa wins.** It has the best macro-F1, and at about 40 ms per post a batch of 10 takes under half a second on the local server.
- **DistilBERT stays as the fallback** for an optional in-browser model. It is about 2× faster and half the size, at about 1 point less F1.

Pretraining on tweets mattered more than model size: ModernBERT is 2.2× bigger than DistilBERT and scored the same.

## Tuning: more epochs

To check whether longer training helps, Twitter-RoBERTa was trained for 5 epochs instead of 3 (`python train.py --model roberta --epochs 5`), with everything else the same.

![Twitter-RoBERTa trained for 5 epochs: training loss keeps falling, validation loss rises after epoch 3, and validation macro-F1 peaks at epoch 3](img/roberta_5ep_curves.png)

*One run, seed 42, 11,200 training / 2,400 validation posts. Data: `docs/data/roberta_5ep_training_log.csv`. Chart: `docs/data/plot_roberta_5ep.py`.*

| Epoch | Val macro-F1 | Val loss |
|-------|--------------|----------|
| 1 | 0.852 | 0.406 |
| 2 | 0.870 | 0.398 |
| **3** | **0.870** (best, saved) | 0.401 |
| 4 | 0.864 | 0.490 |
| 5 | 0.868 | 0.525 |

- **The best epoch is 3**, the same number the current model trains for. The saved 5-epoch model scores 0.870 on validation, against 0.869 for the current model: +0.1 point, well within seed noise.
- **After epoch 3 the model overfits.** Training loss keeps falling (0.21 → 0.08) while validation loss rises (0.40 → 0.52).
- **Decision: keep the current 3-epoch model.** The 5-epoch model was not adopted, so it was not scored on the test split.

## Where the models go wrong

- **Outrage is easiest** (F1 0.94–0.95). **News is hardest** (0.78–0.79), mostly confused with clickbait. RoBERTa labelled 80 of the 600 news posts as clickbait and 60 of the 600 clickbait posts as news.
- **151 test posts (6.3%) were labelled wrong by all three models, which all picked the same label.** Most of these are labelling problems in the source datasets:
  - **Webis news ↔ clickbait (77 posts):** a Webis post counts as clickbait when 3 of 5 judges score it at 0.5 or more, so close votes turn plain headlines into "clickbait". Example: *"Briton killed in New Zealand paraglider accident"* is labelled clickbait, and all models said news.
  - **TweetTopic news ↔ other (38 posts):** TweetTopic's "news & social concern" topic includes fan and personal posts. Example: *"I really feel bad for England it s not coming home"* is labelled news, and all models said other.
- Because of this, a larger model would probably gain only about 1–2 points, at about 3× the CPU time. Cleaner labels, such as keeping only Webis posts with a clear judge vote, are the more promising improvement.

## Zero-shot baseline

BART-MNLI with no training reaches 0.539 macro-F1. It is about 10× slower than RoBERTa (471 ms per post) and 3.3× bigger. It labels outrage far too often: outrage recall is 0.97 but precision only 0.61, which matches the Phase 1–2 finding. 29% of its answers are below 0.5 confidence. Fine-tuning was clearly worth it.

## Confidence and the "uncertain" label

Fine-tuned models are rarely unsure. Only 0.5–0.8% of test posts score below the extension's 0.5 threshold (RoBERTa: 0.6%), so the "uncertain" label almost never appears. If the threshold changes, it must be chosen on the validation split, not on these test results.

## Lessons from this phase

1. **Check every feature that could reveal the source dataset, not just length.** Mentions and links were a second shortcut of the same kind as the length problem.
2. **Confirm what the training run actually used.** The first Colab run silently cloned an old branch. The log line `Generating train split: 11200 examples` shows which data was used.
3. **Rerunning the notebook's clone cell broke it.** Cell 3 deletes the folder the notebook is standing in. Adding `%cd /content` before `rm -rf` fixes it.
4. **When different models agree on a "wrong" answer, check the label.** Most shared errors came from noisy labels in the source data, not from the models.
5. **Training longer didn't help.** Validation macro-F1 peaks at epoch 3, and later epochs only overfit, so 3 epochs is the right setting.

## Still to do

- Choose the "uncertain" threshold on the validation split.
- Score RoBERTa on test sets from other sources (hateday for outrage, the English part of TweetTopic multilingual for news and other).
- Check the live feed with RoBERTa and collect mislabelled posts.
- Update the slides: 16,000 posts (11,200 / 2,400 / 2,400), ModernBERT at 149.6M parameters, and the results table above.
