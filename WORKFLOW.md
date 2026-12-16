# Grievance screening and category workflow

## End-to-end flow

```mermaid
flowchart LR
    A[306 candidate JSONL rows] --> B[Validate labels and group duplicates]
    B --> C[Fit and evaluate binary screener on all rows]
    B --> D[Fit and evaluate multi-label categories on 82 grievances]
    C --> E[Combined versioned model]
    D --> E
    E --> F[New post: grievance score and decision]
    F -->|Positive| G[Ranked category suggestions]
    F -->|Negative| H[No category inference]
    G --> I[Human review]
```

| Step | Input | Output | Implementation |
| --- | --- | --- | --- |
| Audit | Candidate JSONL | Validated rows, label counts, source hash | `src/category/data.mjs`, `bin/check-data.mjs` |
| Split | Validated rows | Folds grouped by ID and content hash | `src/evaluation/splits.mjs` |
| Train | All rows for screening; positive rows for categories | Combined model JSON | `src/screening/model.mjs`, `src/category/model.mjs`, `bin/train.mjs` |
| Evaluate | Held-out folds | Binary, conditional category, and full-pipeline metrics | `src/evaluation/pipeline.mjs` |
| Predict | New text | Grievance decision and, if positive, category suggestions | `src/pipeline/model.mjs`, `bin/predict.mjs`, `src/pipeline/server.mjs` |

## Dataset and audit

The source is `data/source/candidates.jsonl`, with one JSON object per line. The loader uses these fields:

| Field | Role | Validation or use |
| --- | --- | --- |
| `id`, `content_hash` | Duplicate grouping | Nonempty strings; connected rows must have consistent labels |
| `text` | Model input | Nonempty string; the only feature used by either model |
| `is_problem` | Binary target | Numeric `0` or `1` |
| `categories` | Multi-label targets | String or array; empty for non-grievances, nonempty after cleanup for grievances |
| `screening_status`, `label_source`, `mode` | Provenance | Audited, but never supplied as model features |

Category values are trimmed and deduplicated; null and blank values are removed. Duplicate IDs or hashes with conflicting binary or category labels are rejected. Other source columns, such as `author`, `date`, and `administrative_grievance`, are not used for training.

Run `npm run label:check` before training. The current source audit is:

| Measure | Count |
| --- | ---: |
| Total rows | 306 |
| Grievances (`is_problem: 1`) | 82 |
| Non-grievances (`is_problem: 0`) | 224 |
| Unique IDs / unique content hashes | 299 / 298 |
| Duplicate groups kept together in evaluation | 8 |

| Category among the 82 grievances | Labeled rows |
| --- | ---: |
| Academic | 53 |
| Administration | 30 |
| Financial | 10 |
| IT Division | 1 |
| Proctorial | 13 |
| Transportation | 9 |

Category counts overlap because labels are multi-label. The source SHA-256 is `9c5942299825cc4377957c881950e5748d94cb159f941f757941d67714b05229`; both active artifacts record it, so a hash mismatch signals stale results.

The 275 `hybrid_screen` records and 31 `self_reported_survey` records have different provenance. All survey records are positive. `is_problem` agrees exactly with `screening_status`, so the dataset does not provide independent confirmation of that binary label. Only `text` is a model feature; provenance fields are for auditing.

## Data preprocessing

The same text pipeline runs during training and prediction:

1. `src/text.mjs` applies Unicode NFKC, lowercasing, and Bengali-digit conversion. It removes URLs, `See less`, `[redacted]`, selected invisible formatting characters, and Arabic diacritics, then collapses whitespace.
2. It tokenizes runs of Unicode letters, numbers, and combining marks. Word features include unigrams longer than one character and adjacent bigrams. The candidate character mode adds 2–5 character n-grams.
3. `src/tfidf.mjs` keeps features appearing in at least two training documents and fewer than all training documents, up to 3,000 features. It weights counts with `1 + ln(count)` and smoothed IDF `ln((1 + N) / (1 + df)) + 1`, then L2-normalizes each post vector.

The vectorizer is fitted **inside each training fold**. A held-out post cannot change the fold's vocabulary or IDF. The final saved model fits new vectorizers on all eligible training rows. Unseen words at prediction time contribute no feature value.

## Models used

| Stage | Training rows and target | Model | Current final settings |
| --- | --- | --- | --- |
| Grievance screening | All 306 rows; `is_problem` | Binary, L2-regularized logistic regression | Word TF-IDF; 3,000 features; positive weight 2.732; threshold 0.25 |
| Category suggestion | 82 grievance rows; each category independently | Five one-vs-rest logistic regressions | Word TF-IDF; 1,075 features; threshold 0.5 per category |

Both stages use the same text as input but fit separate vectorizers. The binary stage compares four candidates: word or word-plus-character features, each with or without positive-class weighting. Its configuration uses minimum document frequency 2, maximum 3,000 features, L2 value 0.001, learning rate 0.05, and 250 full-batch Adam updates. The category stage uses the same feature limits and L2/learning rate with 400 updates. Its independent sigmoid outputs allow several categories for one post.

`IT Division` remains in the six-category taxonomy but has only one labeled example. It is listed for manual review and is excluded from automatic suggestion and the five-class category metrics.

## Evaluation and final training

```bash
npm run eval    # writes artifacts/pipeline-evaluation.json
npm run train   # evaluates, selects final settings, writes artifacts/pipeline-model.json
npm test
```

`src/evaluation/splits.mjs` joins rows sharing either an ID or content hash, then places whole groups into stratified folds. Five outer folds evaluate the pipeline. Inside each outer training set, two grouped folds select binary feature mode, class weighting, and a threshold from 0.10 to 0.90 in steps of 0.05. Selection maximizes F2, which emphasizes recall. The outer held-out fold is used once for metrics. After evaluation, three grouped folds select the final binary settings and threshold on the full dataset. The final binary model fits all 306 rows; the category model fits the 82 positive rows. `artifacts/pipeline-model.json` stores both stages, their thresholds, configurations, and the source hash. `artifacts/pipeline-evaluation.json` stores fold choices and metrics without post text.

The current held-out results against **source labels** are:

| Measure | Result |
| --- | ---: |
| Binary true positives / false negatives | 76 / 6 |
| Binary false positives / true negatives | 96 / 128 |
| Binary precision / recall / F1 | 0.442 / 0.927 / 0.598 |
| Binary average precision | 0.735 |
| Category conditional micro / macro F1 | 0.607 / 0.303 |
| Category end-to-end micro / macro F1 | 0.574 / 0.295 |

Conditional category metrics score the five trainable categories on all true grievance rows, even when the binary stage would miss a post. End-to-end category metrics apply the binary gate first and score those same true grievance rows. They omit the singleton IT Division class. The report also records 107 category suggestions made on binary false-positive posts. These results measure agreement with weak source labels; they are not verified real-world routing accuracy.

## Prediction

```bash
npm run predict -- "The buses are late and students miss class" --pretty
cat post.txt | npm run predict -- --stdin --pretty
npm run serve
curl -X POST http://127.0.0.1:8787/predict -H 'Content-Type: application/json' \
  -d '{"text":"The student portal does not show my courses"}'
```

The CLI and `POST /predict` load `artifacts/pipeline-model.json`. Input is a nonempty `text` string. Prediction follows this decision table:

| Binary score | Decision | Category behavior |
| --- | --- | --- |
| Below 0.25 | `is_grievance: false` | Return empty `categories` and `ranked_categories`; do not run the category model |
| At least 0.25 | `is_grievance: true` | Run five category classifiers; return all ranked scores and suggest each category scoring at least 0.5 |

The response also contains `grievance_score`, `grievance_threshold`, `manual_review_categories`, `review_required`, and a label-quality notice. For example, the current model's response to “The student portal does not show my courses” includes `is_grievance: true`, `grievance_score: 0.7453`, and suggestions `Academic` and `Administration`. `IT Division` appears in `manual_review_categories` because it is not auto-suggested. `review_required` is true for positive decisions and scores within 0.1 of the binary threshold. Scores are **not calibrated probabilities**. The CLI also adds model metadata.

`GET /health` reports the model version, source hash, taxonomy, and trained binary status. The server defaults to `127.0.0.1:8787` and stores no requests. `SCREENER_HOST` and `SCREENER_PORT` change the bind settings. Requests above 64 KB or text above 20,000 characters are rejected. The service has no authentication or rate limiting and is intended for local use.

## Human review and future updates

A person should confirm the grievance decision and any proposed categories before routing a case. Updating the dataset requires rerunning the audit, evaluation, training, and tests; compare the source hash before using an artifact. A human-reviewed test set is needed to measure actual accuracy, particularly because the binary label mirrors the source screening status. Collect more reviewed examples for IT Division and the other low-support categories before relying on their predictions.

`artifacts/category-model.json`, `artifacts/category-evaluation.json`, and the older `screener-model.json`/`evaluation.json` files belong to previous workflows. They are not loaded by the active CLI or API. See `README_LEGACY.md` and `MODEL_CARD_LEGACY.md` for the original 90-post experiment.
