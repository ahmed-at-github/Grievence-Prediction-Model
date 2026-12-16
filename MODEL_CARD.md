# Model card: CampusCare grievance pipeline v1.0.0-provisional

## Task

The first stage scores whether a post is a grievance. Only a positive decision invokes the second stage, which suggests multiple categories. All outputs are provisional review aids. Neither stage automatically routes or rejects a CampusCare case.

## Data and labels

The source `data/source/candidates.jsonl` contains 306 rows: 82 labeled grievances and 224 labeled non-grievances. Eight duplicate groups are kept together during evaluation. Binary labels match the `screening_status` field exactly. The 275 hybrid-screen rows may reproduce earlier screening judgments; 31 survey rows are all positive. Category labels are drawn from source fields and have not been independently human-reviewed. `text` is the only feature.

The category model trains on grievance rows. Category support is Academic 53, Administration 30, Financial 10, IT Division 1, Proctorial 13, and Transportation 9. IT Division remains a manual-review category and is excluded from automatic suggestion and category metrics until more examples are available.

## Model and evaluation

Both stages use TF-IDF features and L2-regularized logistic regression. The binary stage compares word and word-plus-character features with and without class weighting; the final model selected word features and class weighting with threshold **0.25**. The category stage uses five independent word-feature classifiers with threshold **0.5**. Scores are not calibrated probabilities.

Nested grouped five-fold evaluation gives binary precision **0.442**, recall **0.927**, F1 **0.598**, average precision **0.735**, with **76 TP, 96 FP, 128 TN, and 6 FN**. Category micro-F1 is **0.607** when evaluated on true grievances regardless of the binary gate and **0.574** through the full pipeline; end-to-end macro-F1 is **0.295** across the five trainable categories. These are agreement metrics against source labels, not performance on independently verified cases. The full report is `artifacts/pipeline-evaluation.json`.

## Limits

- The screening threshold emphasizes recall and generated 96 false positives in held-out source-label evaluation; reviewer capacity should be checked before operational use.
- Rare categories have poor support. IT Division has one example; Transportation had zero recall in the current evaluation.
- Category results can fail even when grievance screening succeeds. A missed grievance receives no category output.
- The survey subset contains only positives, and source labels may reflect earlier automated judgments. A separate human-reviewed test set is needed.
- The model artifact includes a vocabulary derived from source text. Review the artifact before distributing it if source posts may contain identifying phrases.
