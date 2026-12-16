# Model card: CampusCare grievance screener v0.1.0 (archived)

This describes the former 90-post binary model. The active replacement workflow is documented in [MODEL_CARD.md](MODEL_CARD.md) and [WORKFLOW.md](WORKFLOW.md).

## Overview

- **Task:** binary screening of university-community posts (is this a grievance/problem report
  the university should act on?) plus an experimental category suggestion.
- **Inputs:** raw post text only (Bengali, English, romanized Bengali). No author, date,
  identity, contact, or platform metadata is used.
- **Outputs:** `screening` label (`likely_grievance` / `uncertain` / `likely_not_grievance`),
  a class-weighted `grievance_score`, optional experimental `category` suggestion, and up to
  five top-contributing word features (`signals`).
- **Type:** sparse linear model (word unigram + bigram TF-IDF + class-weighted logistic
  regression) plus a softmax category head. No deep model is needed at inference; the
  artifact is 247 KB JSON and runs offline in Node.js.
- **Version / date:** 0.1.0, 2026-12-15. Labels `agent_review_v1` (pending human review).

## Intended use

- Triage aid for a human reviewer (for example, a CCM member scanning incoming posts) to decide
  which posts to read first.
- Educational / prototype baseline for a future grievance-intake pipeline.

## Out-of-scope use

- Automatic routing, merging, rejecting, or closing of cases.
- Judging individual students, disciplinary decisions, or credibility.
- Any decision without human review. The score is class-weighted and not calibrated.
- Deployment on languages or communities beyond the training distribution without re-evaluation.

## Training data

- 90 posts from one IIUC community scrape (`../jsonl-training-undated`), mostly Bengali with
  English and romanized Bengali, covering student life, events, lost-and-found notices and
  complaints.
- 14 grievance positives, 76 negatives. Positives by category: Administration 8, Academic 2,
  Transportation 2, IT infrastructure 1, Financial 1.
- Labels were assigned by an AI assistant review against an explicit rubric (see README);
  5 of 90 rows are flagged `needs_review`. This is not gold-standard human annotation.

## Evaluation

- Binary: repeated stratified 5-fold CV (10 repeats): ROC-AUC 0.917, average precision 0.695,
  accuracy 0.878, balanced accuracy 0.671. At the chosen review threshold (0.15):
  precision 0.52, recall 0.86; at the likely threshold (0.25): precision 0.64, recall 0.64
  (mean out-of-fold scores).
- Earlier screen fields in the source data score much lower against these labels
  (keyword F1 0.16, semantic F1 0.24).
- Category: leave-one-out accuracy 0.571 / macro-F1 0.145 for every learned router, exactly
  the majority-class baseline. **Category routing is not reliable yet.**
- Full numbers: `artifacts/evaluation-report.md`, `artifacts/evaluation.json`.

## Limitations and risks

- Tiny dataset (14 positives) and single source; variance across folds is large (±0.07 F1).
- Word features miss unseen spellings, synonyms and code-mixing; a model can learn topical
  cues (religion, event names, words like "সমাধান" or "চাই") that correlate with complaints
  in this sample rather than the complaint itself.
- Class weighting makes scores difficult to read as probabilities; use the thresholds.
- Category predictions are biased toward Administration because of class imbalance.
- The sample may contain real people's names or identifying details in text; those were not
  used as features by design, but the model file stores vocabulary pieces from the posts.
  Do not publish the artifact without reviewing it for identifying n-grams (vocab is mostly
  common words and bigrams, minimum document frequency 2).
- Earlier screens in the source data may have influenced which 90 posts were collected
  (selection bias unknown).

## Ethical and privacy notes

- No identities, authors, dates or contact details are used. The API discards text after
  responding and stores nothing.
- Outputs are suggestions for a human; the product rule "humans always decide" is part of
  the notice returned with every result.
- Before operational use: have a person confirm all labels, add more labeled complaints per
  category and language, re-run evaluation, and wire the service behind a feature flag with
  metadata-only logging.

## Maintenance

- Retrain with `npm run eval && npm run train`; tests with `npm test`.
- Source data hashes and label summary are embedded in the artifact metadata.
- If labels are revised, bump `label_source` and the model version, then archive the previous
  evaluation report.
