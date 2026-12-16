/** Shared model configuration for evaluation and training. */

export const CLASS_NAMES = ["Academic", "Administration", "Financial", "IT infrastructure", "Transportation"];

/** Production binary configuration, chosen by repeated stratified CV (see artifacts/evaluation-report.md). */
export const BINARY_CONFIG = {
  name: "word-tfidf-logreg",
  feature_mode: "word",
  min_df: 2,
  l2: 0.0001,
  class_weighted: true,
  iterations: 700,
  learning_rate: 0.05,
};

/**
 * Category configuration. Leave-one-out evaluation shows every learned router reaches only the
 * majority-class baseline because 14 grievance posts cannot cover five categories
 * (8/14 are Administration; three categories have 1-2 examples). The model is trained and
 * returned only as an explicitly experimental suggestion.
 */
export const CATEGORY_CONFIG = {
  name: "word-tfidf-softmax",
  feature_mode: "word",
  min_df: 1,
  max_features: 3000,
  l2: 0.03,
  iterations: 700,
  learning_rate: 0.05,
};
