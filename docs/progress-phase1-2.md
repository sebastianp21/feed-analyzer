# Feed Analyzer: Progress and Lessons (Phases 1–2)

*As of 2026-10-28*

The full system now runs on a live X feed in Firefox, and the fine-tuned models reach about 0.87–0.88 macro-F1 on validation. The biggest lesson so far: problems in the training data mattered more than the choice of model.

## What we built

| Part | What it does |
|------|--------------|
| Content script (`extension/content.js`) | Finds posts already shown on x.com as they load, skips duplicates and non-English posts, and sends batches of up to 10 posts |
| Background script (`extension/background.js`) | Calls the local server (the page itself can't, because of x.com's security rules) and keeps stats for the last 50 posts |
| Popup | Shows the share of each category, a summary like "Mostly news (42%)", server status and errors, and the server address setting |
| Server (`server/`, FastAPI) | `POST /classify` and `GET /health`. Loads one model from `MODEL_PATH`, and detects whether it's zero-shot or fine-tuned, so swapping models needs no code change |
| Model pipeline (`model/`) | Data prep from public datasets, training script, and a Colab notebook (free T4 GPU) |

```mermaid
flowchart LR
    A[x.com page<br/>posts already on screen] --> B[Content script<br/>find, dedupe, English only]
    B -->|batch of posts| C[Background script]
    C -->|POST /classify| D[FastAPI server<br/>localhost:8000]
    D --> E[Fine-tuned encoder<br/>ModernBERT / RoBERTa / DistilBERT]
    E -->|category + confidence| D
    D --> C
    C -->|last 50 results| F[Popup<br/>% per category]
```

Constraints we kept: no LLMs or external AI APIs, no X API or scraping, no hand labelling, and one model with one category per post. Tie rule when a post fits two categories: outrage > clickbait > news > other. The extension works in Chrome and Firefox (Manifest V3).

## Training data

8,000 posts, 2,000 per category, split 70/15/15 into train/val/test (5,600 / 1,200 / 1,200). The split is stratified by category and uses a fixed seed (42). The test split is never used in training.

| Category | Sources (share) | Labelling rule |
|----------|-----------------|----------------|
| clickbait | Webis Clickbait 2017 (100%) | Most of the 5 human judges scored the post ≥ 0.5 |
| news | Webis (50%) + TweetTopic (50%) | Webis: most judges said *not* clickbait. TweetTopic: has the `news_&_social_concern` topic |
| outrage | TweetEval `offensive` (100%) | Labelled offensive |
| other | TweetTopic (50%) + TweetEval `emoji` (50%) | TweetTopic: no news topic. TweetEval emoji: everyday captions |

Webis is used for both clickbait and news. That way the model has to learn clickbait *wording*, not "news outlet = clickbait".

## Results so far

| Model | Type | Val accuracy | Val macro-F1 |
|-------|------|--------------|--------------|
| facebook/bart-large-mnli | Zero-shot baseline | not scored yet (Phase 3) | — |
| answerdotai/ModernBERT-base | Fine-tuned (main) | 0.869 | 0.869 |
| cardiffnlp/twitter-roberta-base-2022-154m | Fine-tuned (challenger) | 0.881 | 0.879 |
| distilbert/distilbert-base-uncased | Fine-tuned (fallback) | 0.878 | 0.877 |

- **Fine-tuned models are close:** the three are within about 1 point of each other. With 1,200 validation posts, that gap is within noise. Phase 3 compares them on the held-out test split, together with speed and size.
- **These scores are from the first data version:** they predate the "short posts" fix described under Lessons learned. The models are being retrained on the fixed data.
- **Zero-shot is slow and inaccurate:** about 2.4 s per post on CPU. On 5 hand-picked examples it got 3 right, and it swapped the two key ones ("You won't believe what happened next 👇" came out as news, and "Senate passes the funding bill 52–48" as clickbait).

## Lessons learned

1. **Zero-shot results depend on wording.** The NLI baseline needs a full sentence per category. Each rewording we tried fixed some examples and broke others. Because scores are independent per label and outrage wins ties, it labelled harmless posts like "Oh…" and "Action balls 999" as outrage.
2. **Different datasets write mentions and links differently.** TweetTopic uses `{{USERNAME}}` and `{{URL}}`, TweetEval uses `@user` and `URL`, and Webis has real handles and links. Left as is, a model could learn "contains `{{URL}}` → news/other". **Fix:** one `normalize_text()` function, used for training data *and* live posts, turns all of them into `@user` and `http`.
3. **Replies leaked the label.** Offensive tweets are mostly replies starting with `@user @user …`, but X doesn't show those leading mentions in the post text. **Fix:** strip leading mentions everywhere, so "starts with a mention" can't stand in for outrage.
4. **A length shortcut made the live feed look 61% clickbait.** In the first data version, only 4 of the 509 training posts with ≤ 6 words were "other". The rest were clickbait (245), outrage (233) and news (27). The model learned "short post = clickbait or outrage", while many X posts are short captions on images and videos. A live check of 36 posts in Firefox showed 61% clickbait and 19% outrage. **Fix:** half of "other" now comes from TweetEval's `emoji` subset of everyday captions. Short posts are now 14% of clickbait, other and outrage alike. `prepare_data.py` prints this length check on every run.
5. **Validation scores didn't reveal the problems.** The validation data comes from the same sources, with the same shortcut, so validation reported about 0.87 while the live feed looked clearly wrong. Testing on the real feed caught what the metrics missed.
6. **The feed isn't all English.** About 1 in 6 posts in a test feed was in Spanish, while all our training data is English. **Fix:** X tags each post with a language code, so the extension classifies only English posts and the popup reports how many it skipped.
7. **Practical engineering issues:**
    - **Firefox and Chrome need different manifest keys:** Firefox needs `background.scripts` instead of a service worker, an add-on ID, and site access granted by the user.
    - **Colab disconnects in Firefox:** it dropped the connection when run there; restarting the runtime fixed it.
    - **transformers 5 removed an option:** `warmup_ratio` is gone, so warmup steps are now computed by hand.

## Limitations and next steps

- **Old data:** the datasets are from 2016–2021 and may not fully match a 2026 feed.
- **Outrage includes swearing:** TweetEval "offensive" also covers profanity aimed at no one, so some harmless posts with swearing will be labelled outrage.
- **Few short news posts:** only 2% of news posts are short, compared with 14% for the other categories, so short news posts may be misread.
- **English only.**
- **Phase 3:** score every model on the held-out test split (accuracy, macro-F1, per-category precision, recall and F1, confusion matrix), benchmark CPU speed and model size, and add "uncertain" (confidence < 0.5) and hiding posts by category.

## Slide-ready summary

**Slide: The system**
- Browser extension reads posts already on screen, so no X API and no scraping
- Local FastAPI server runs one fine-tuned encoder model, with no LLMs
- Popup shows the category mix of the last 50 posts

**Slide: Data**
- 8,000 posts from 4 public datasets, 2,000 per category, no hand labelling
- Same source (Webis) for clickbait and news, so the model learns wording, not outlet
- Held-out test split never used in training

**Slide: Results so far**
- Zero-shot baseline: slow (2.4 s/post) and brittle
- Fine-tuned models: 0.87–0.88 validation macro-F1, within noise of each other

**Slide: What we learned**
- A data shortcut (short = clickbait) made the live feed 61% clickbait
- Validation scores didn't show it; testing on the live feed did
- Fix: balance post length across categories with a 4th public dataset
- Same text cleanup for training and live posts (mentions, links, reply mentions)

**Slide: Next**
- Test-set comparison of all models, speed benchmark, "uncertain" label, hide by category
