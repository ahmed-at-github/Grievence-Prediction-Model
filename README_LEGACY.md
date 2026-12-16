# CampusCare grievance screener (archived 90-post workflow)

This document preserves the previous workflow. Its code is now under `src/legacy/` and `scripts/legacy/`. The commands and paths below describe the historical layout and are not the active npm workflow; see [README.md](README.md) and [WORKFLOW.md](WORKFLOW.md) for the current category model.

A small, reproducible ML project built from the 90-post dataset in
`../jsonl-training-undated/jsonl-training-undated`. It answers two questions for a
university-community post (Bengali, English or romanized Bengali):

1. **Is this a grievance?** (a problem report or complaint the university should look at)
2. **Which category might it belong to?** (experimental suggestion only; see results)

It is a **screening aid**: output always requires human review. Nothing here routes,
merges, closes or rejects a case automatically, and no identity fields are used.

---

## Quick start

```bash
npm install              # only needed for the optional embedding comparison
npm test                 # 9 unit/integration tests, no network
npm run eval             # repeated CV + comparisons -> artifacts/evaluation.json
npm run train            # fits final artifact -> artifacts/screener-model.json
npm run predict -- "ল্যাবের কম্পিউটারগুলো কাজ করছে না, ক্লাসের সময় ল্যাব খোলা থাকে না" --pretty
npm run serve            # local JSON API on http://127.0.0.1:8787
```

Prediction needs **no model download and no network**: the final artifact is a 247 KB
JSON file (word TF-IDF vocabulary + logistic weights + category softmax). The
embeddings package is only used by `npm run eval` for the comparison table.

### CLI

```bash
node src/predict.mjs "text" [--pretty] [--review-threshold 0.15] [--likely-threshold 0.25]
node src/predict.mjs --jsonl posts.jsonl [--pretty]     # each line: {"id": "...", "text": "..."}
node src/predict.mjs --stdin [--pretty]
```

### JSON API

```bash
curl -X POST http://127.0.0.1:8787/screen -H "Content-Type: application/json" \
  -d '{"text":"ফি পেমেন্ট কাজ করছে না, সার্টিফিকেট আটকে আছে"}'
```

`GET /health` returns the model name, version and label set. The server binds to
`127.0.0.1` by default (`SCREENER_HOST`, `SCREENER_PORT`), stores nothing, rejects
bodies over 64 KB and texts over 20,000 characters, and is not meant to be exposed
publicly as-is.

Response shape:

```json
{
  "screening": "likely_grievance | uncertain | likely_not_grievance",
  "grievance_score": 0.476,
  "review_recommended": true,
  "thresholds": { "review": 0.15, "likely": 0.25 },
  "category": {
    "suggested": "Administration",
    "confidence": 0.63,
    "alternatives": [{ "label": "Transportation", "probability": 0.12 }],
    "status": "experimental_low_data",
    "note": "..."
  },
  "signals": ["না", "কাজ", "থাকে"],
  "model": { "name": "CampusCare grievance screener", "version": "0.1.0", "labels": "agent_review_v1 ...", "training_rows": 90 },
  "notice": "Screening aid only..."
}
```

`category` is `null` when `screening` is `likely_not_grievance`.

---

## Data

- Source files were copied unchanged from `../jsonl-training-undated/jsonl-training-undated`
  into `data/source/`:
  - `candidates.jsonl` (sha256 `b9e1b3ca…92e7`): 90 posts.
  - `ranked_candidates.jsonl` (sha256 `bf9cfe43…0dff`): earlier keyword + semantic screen fields, used only as comparison priors.
  - `problems.jsonl` (sha256 `e2cdb93b…f985`): the 11 keyword-screen matches.
- Every source row had `is_problem: null`; there were **no ground-truth labels**. All 90
  posts were reviewed for this project and labeled in `data/labels.jsonl` (plus a
  spreadsheet-friendly `data/labels-review.csv`). The authoring table and rubric live in
  `scripts/build-labels.mjs`.
- `data/labels.jsonl` fields: `index`, `id`, `content_hash`, `is_problem`, `category`,
  `confidence`, `needs_review`, `reviewer_note`, `label_source: "agent_review_v1"`.

### Labeling rubric

**`is_problem = true`** when the post reports a specific problem, deficiency, unfair
treatment or unmet need affecting students/the university community, or asks the
university or its services to fix/answer/clarify it, or demands accountability for a
campus-related incident.

**`is_problem = false`** for announcements, event promos, congratulations, club/sports
news, ads, slogans, religious or reflective essays, banter, general advice queries,
lost-and-found notices, and vague posts with no actionable issue.

Categories for positives: `Academic`, `Administration`, `Campus facilities`, `Financial`,
`IT infrastructure`, `Transportation`. Lost-and-found notices are negative with the
non-grievance tag `Lost and found` (kept for analysis only).

### Label summary

| | Count |
| --- | --- |
| Total posts | 90 |
| Grievances (positive) | 14 (15.6%) |
| Not grievances | 76 |
| Flagged `needs_review` | 5 (#13, #16, #43, #54, #70) |
| Positives by category | Administration 8, Academic 2, Transportation 2, IT infrastructure 1, Financial 1 |

**These labels are a first-pass assistant review, not gold-standard human annotation.**
Have a person confirm `data/labels-review.csv` before using the model or retraining.

---

## Model

### Preprocessing (`src/text.mjs`)

- Unicode NFKC, lowercase, strip scrape noise (`See less`, URLs, `[redacted]`, zero-width
  characters, Arabic diacritics), convert Bengali digits to ASCII, collapse whitespace.
- Tokens keep combining marks (`\p{M}`) so Bengali words such as "ল্যাবের" stay intact.
- Binary features: word unigrams (`w:`) + bigrams (`b:`); TF-IDF with sublinear term
  frequency, L2-normalized; `min_df = 2`; features appearing in every document dropped.
- Optional `word+char` mode (character 2–5 grams) is used only in evaluation.

### Binary screener (selected: `word-tfidf-logreg`)

Word unigram + bigram TF-IDF → L2-regularized logistic regression trained with
full-batch Adam (`l2 = 0.0001`, 700 iterations, lr 0.05), with class weighting equal to
the negative/positive ratio (5.43 on the full data; computed per fold in CV). Final
vocabulary: 961 features; artifact size 247 KB.

Decision thresholds chosen on out-of-fold scores:

| Threshold | Meaning | Out-of-fold TP/FP/FN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| 0.15 | `review` — flag for human screening | 12 / 11 / 2 | 0.52 | 0.86 | 0.65 |
| 0.25 | `likely` — stronger flag | 9 / 5 / 5 | 0.64 | 0.64 | 0.64 |

`score >= 0.25 → likely_grievance`; `0.15 ≤ score < 0.25 → uncertain`;
otherwise `likely_not_grievance`. Scores are class-weighted logistic outputs, not
calibrated probabilities; the thresholds carry the operating point.

### Category suggestion (experimental)

Word TF-IDF → softmax logistic regression on the 14 positives (`min_df = 1`,
`max_features = 3000`, `l2 = 0.03`). **Evaluation equals the majority-class baseline**
(0.571 LOO accuracy, 0.145 macro-F1; 8 of 14 positives are Administration). It ships
only as a suggestion tagged `status: "experimental_low_data"` and must not drive routing.

### Results (`artifacts/evaluation-report.md`, `artifacts/evaluation.json`)

Repeated stratified 5-fold CV, 10 repeats (n = 90):

| Model | F1 @0.5 | ROC-AUC | Avg. precision | Balanced acc. |
| --- | --- | --- | --- | --- |
| Prior keyword screen | 0.160 | - | - | - |
| Prior semantic screen | 0.242 | - | - | - |
| **word-tfidf-logreg (selected)** | **0.484** | **0.917** | **0.695** | 0.671 |
| word+char tfidf-logreg | 0.452 | 0.888 | 0.668 | 0.650 |
| embedding kNN (k=5) | 0.280 | 0.679 | 0.407 | 0.580 |
| embedding logreg | 0.410 | 0.708 | 0.440 | 0.656 |
| hybrid 0.8·word + 0.2·embedding | 0.553 | 0.888 | 0.662 | 0.704 |

- Selected for the best ranking quality (ROC-AUC / average precision) and zero inference
  dependencies. The hybrid has a slightly better F1 at 0.5 but needs a ~100 MB ONNX model
  at inference and scores lower on ranking; not worth it at this scale.
- Embedding model used in the comparison only: `Xenova/paraphrase-multilingual-MiniLM-L12-v2`
  (mean-pooled, normalized, quantized).
- The earlier keyword and semantic screens from the source JSONL perform poorly against the
  reviewed labels (F1 0.16 and 0.24) and are kept only as baselines.
- Hyperparameter search notes: initial L2 values (0.005–0.02) over-regularized and collapsed
  probabilities to the base rate; a sweep over L2, class weighting, feature modes, NB, kNN,
  and softmax settings led to the selected configuration. Tuning scripts were exploratory
  and removed; this README and `evaluation.json` record the retained evidence.

---

## Project layout

```
data/source/*.jsonl          raw 90-post dataset (copied unchanged)
data/labels.jsonl            reviewed labels with confidence / needs_review / notes
data/labels-review.csv       same labels + post text for human review
scripts/build-labels.mjs     authoring table + rubric; writes labels files
scripts/render-report.mjs    evaluation.json -> evaluation-report.md
src/dataset.mjs              join sources + labels, validation, summary
src/text.mjs                 normalization, Bengali-aware tokenizer, features
src/tfidf.mjs                sparse TF-IDF vectorizer with serialization
src/linear.mjs               logistic regression (binary/softmax), metrics, CV helpers
src/embeddings.mjs           optional multilingual embeddings with disk cache
src/models.mjs               kNN over embeddings, probability blend
src/config.mjs               selected configurations
src/evaluate.mjs             repeated CV, priors, threshold sweep, category LOO
src/train.mjs                fits final artifact
src/screen.mjs               loadModel / screenText (shared scoring logic)
src/predict.mjs              CLI
src/server.mjs               local JSON API
src/check-labels.mjs         label integrity and summary
test/screener.test.mjs       tests
artifacts/screener-model.json  final model
artifacts/evaluation.json      full evaluation output
artifacts/evaluation-report.md readable report
```

## Retraining and extending

1. Edit labels in `data/labels-review.csv` (or the table in `scripts/build-labels.mjs`)
   and rebuild: `node scripts/build-labels.mjs`. Keep `content_hash` / `id` stable.
2. `npm run eval` and inspect `artifacts/evaluation-report.md`.
3. `npm run train` and `npm test`.
4. When more labeled posts exist (especially 10–20 per category), re-run the category
   comparison and update `CATEGORY_CONFIG` in `src/config.mjs` if a model beats the
   majority baseline.

## Integrating with CampusCare (CMP3_1)

The app's AI rules still apply: AI only assists a human, never auto-routes or auto-closes.
A future optional CCM routing helper should call this service after a Not sure post is
screened, show the suggestion as a hint with its `experimental_low_data` status, and log
only metadata. No code in `CMP3_1` was changed for this project, and no real student data
was sent to any provider for it.

See `MODEL_CARD.md` for intended use, limitations and ethical notes.
