# Grievance screener: evaluation report

Generated: 2026-12-15T09:03:32.357Z

## Dataset

- 90 candidate posts; 14 labeled grievance (positive), 76 negative. Base rate 15.6%.
- Labels: agent_review_v1 (assistant review, pending human confirmation). 5 rows flagged for human review.
- Category support among positives: Academic 2, Administration 8, Transportation 2, IT infrastructure 1, Financial 1.
- Text hash: `d4253f48c7f092a2f3546527662ddbfaf782ba68e4da6f5dbfbb224e77a96c0b`.

## Binary screening: 10x repeated stratified 5-fold CV (n=90)

| Model | F1 @0.5 | ROC-AUC | Avg. precision | Accuracy | Balanced accuracy |
| --- | --- | --- | --- | --- | --- |
| Majority / prior: keyword screen (11 flagged) | 0.160 | - | - | - | - |
| Prior: semantic screen (19 flagged) | 0.242 | - | - | - | - |
| word-tfidf-logreg | 0.484 ± 0.067 | 0.917 | 0.695 | 0.878 | 0.671 |
| word-char-tfidf-logreg | 0.452 ± 0.073 | 0.888 | 0.668 | 0.886 | 0.650 |
| embedding-knn | 0.280 ± 0.060 | 0.679 | 0.407 | 0.837 | 0.580 |
| embedding-logreg | 0.410 ± 0.068 | 0.708 | 0.440 | 0.802 | 0.656 |
| hybrid-word0.8-embed0.2 | 0.553 ± 0.079 | 0.888 | 0.662 | 0.893 | 0.704 |

Prior screeners (keyword and semantic) are evaluated once against the new labels; they were not trained on them.

### Selected model: `word-tfidf-logreg` (word unigram + bigram TF-IDF, class-weighted L2 logistic regression)

Threshold sweep on mean out-of-fold scores:

| Threshold | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.05 | 14 | 24 | 0 | 0.368 | 1 | 0.538 |
| 0.1 | 13 | 17 | 1 | 0.433 | 0.929 | 0.591 |
| 0.15 | 12 | 11 | 2 | 0.522 | 0.857 | 0.649 |
| 0.2 | 9 | 9 | 5 | 0.5 | 0.643 | 0.563 |
| 0.25 | 9 | 5 | 5 | 0.643 | 0.643 | 0.643 |
| 0.3 | 7 | 4 | 7 | 0.636 | 0.5 | 0.56 |
| 0.35 | 7 | 2 | 7 | 0.778 | 0.5 | 0.609 |
| 0.4 | 7 | 2 | 7 | 0.778 | 0.5 | 0.609 |
| 0.45 | 6 | 2 | 8 | 0.75 | 0.429 | 0.545 |
| 0.5 | 5 | 2 | 9 | 0.714 | 0.357 | 0.476 |
| 0.55 | 5 | 2 | 9 | 0.714 | 0.357 | 0.476 |
| 0.6 | 5 | 1 | 9 | 0.833 | 0.357 | 0.5 |
| 0.65 | 4 | 1 | 10 | 0.8 | 0.286 | 0.421 |
| 0.7 | 3 | 0 | 11 | 1 | 0.214 | 0.353 |
| 0.75 | 3 | 0 | 11 | 1 | 0.214 | 0.353 |

Chosen thresholds: **review = 0.15** (flag candidate for human screening; higher recall), **likely = 0.25** (stronger flag; best F1 region). Both are class-weighted scores, not calibrated probabilities. Every decision remains a human decision.

## Category routing: leave-one-out on 14 grievance posts

Classes and support: Academic 2, Administration 8, Financial 1, IT infrastructure 1, Transportation 2.

| Model | LOO accuracy | Macro-F1 |
| --- | --- | --- |
| majority-class (Administration) | 0.571 | 0.145 |
| tfidf-softmax | 0.571 | 0.145 |
| embedding-softmax | 0.571 | 0.145 |
| hybrid-softmax | 0.571 | 0.145 |

**Finding:** no learned router beats predicting the majority class. With 14 positives and 1-2 examples for three categories, the category model is shipped only as an experimental suggestion and must not drive routing. Collect more labeled grievances per category (at least 10-20 each) before treating it as a router.

## Comparison with the earlier screen fields in the source data

- The keyword screen flagged 11 posts; 2 match the new positive labels (9 false positives, 12 missed positives).
- The hybrid/semantic screen flagged 19 posts; 4 match the new positive labels (15 false positives, 10 missed positives).
- Both earlier screens labeled most posts "uncertain" and left `is_problem` null; the 90 reviewed labels here are a new supervision signal.

## Caveats

- Labels are an assistant review of all 90 posts, not gold-standard human annotation. Five rows carry `needs_review`.
- The sample is 90 posts from one university community, mostly Bengali with English and romanized Bengali; it is not a random sample of complaints.
- CV variance is large because there are only 14 positives; treat metrics as rough.
- The model rewards words that happen to appear in the labeled positives and can miss out-of-vocabulary complaints; use the review threshold and human review.
- Embedding comparison uses `Xenova/paraphrase-multilingual-MiniLM-L12-v2`; embeddings underperformed word TF-IDF on this small labeled set and are not needed at inference.
