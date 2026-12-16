import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { loadDataset, datasetSummary, ROOT } from "./dataset.mjs";
import { fitTfidf, vectorize, serializeTfidf } from "../tfidf.mjs";
import { toDense, trainBinaryLogReg, trainMulticlassLogReg, sigmoid, dot } from "../linear.mjs";
import { featureLabel } from "../text.mjs";
import { BINARY_CONFIG, CATEGORY_CONFIG, CLASS_NAMES } from "./config.mjs";

const MODEL_NAME = "CampusCare grievance screener";
const MODEL_VERSION = "0.1.0";
const MODEL_FORMAT = "grievance-screener-model@1";
const THRESHOLDS = { review: 0.15, likely: 0.25 };

const round = (value, digits = 6) => Number(value.toFixed(digits));
const rows = loadDataset();
const summary = datasetSummary(rows);
const evaluation = existsSync(resolve(ROOT, "artifacts/evaluation.json")) ? JSON.parse(readFileSync(resolve(ROOT, "artifacts/evaluation.json"), "utf8")) : null;

// Binary screener: word unigram + bigram TF-IDF with class-weighted L2 logistic regression.
const binaryTfidf = fitTfidf(rows.map((row) => row.text), { minDf: BINARY_CONFIG.min_df, mode: BINARY_CONFIG.feature_mode });
const binaryDim = binaryTfidf.vocabulary.size;
const positives = rows.filter((row) => row.is_problem);
const negativeCount = rows.length - positives.length;
const positiveWeight = negativeCount / positives.length;
const binaryModel = trainBinaryLogReg(
  rows.map((row) => toDense(vectorize(binaryTfidf, row.text), binaryDim)),
  rows.map((row) => (row.is_problem ? 1 : 0)),
  { l2: BINARY_CONFIG.l2, iterations: BINARY_CONFIG.iterations, lr: BINARY_CONFIG.learning_rate, positiveWeight },
);

// Category suggestion: softmax over the 14 labeled grievances. Evaluation shows this equals the
// majority-class baseline; it ships as an experimental hint only.
const presentClasses = CLASS_NAMES.filter((name) => positives.some((row) => row.category === name));
const categoryTfidf = fitTfidf(positives.map((row) => row.text), { minDf: CATEGORY_CONFIG.min_df, maxFeatures: CATEGORY_CONFIG.max_features, mode: CATEGORY_CONFIG.feature_mode });
const categoryDim = categoryTfidf.vocabulary.size;
const categoryModel = trainMulticlassLogReg(
  positives.map((row) => toDense(vectorize(categoryTfidf, row.text), categoryDim)),
  positives.map((row) => presentClasses.indexOf(row.category)),
  presentClasses,
  { l2: CATEGORY_CONFIG.l2, iterations: CATEGORY_CONFIG.iterations, lr: CATEGORY_CONFIG.learning_rate },
);

const featureNames = [...binaryTfidf.vocabulary.keys()];
const topPositive = featureNames
  .map((feature, index) => ({ feature: featureLabel(feature), weight: binaryModel.weights[index], df: rows.filter((row) => vectorize(binaryTfidf, row.text).some(([i]) => i === index)).length }))
  .sort((a, b) => b.weight - a.weight)
  .slice(0, 15);

const artifact = {
  format: MODEL_FORMAT,
  meta: {
    name: MODEL_NAME,
    version: MODEL_VERSION,
    trained_at: new Date().toISOString(),
    labels: "agent_review_v1 (pending human review; 5 of 90 rows flagged needs_review)",
    training_rows: rows.length,
    positives: summary.positives,
    negatives: summary.negatives,
    text_sha256: summary.text_sha256,
  },
  thresholds: {
    ...THRESHOLDS,
    basis: "Out-of-fold thresholds from 10x repeated stratified 5-fold CV on the 90 labeled posts. review = candidate for human screening; likely = stronger flag. Both still require human confirmation.",
  },
  binary: {
    name: BINARY_CONFIG.name,
    feature_mode: BINARY_CONFIG.feature_mode,
    min_df: BINARY_CONFIG.min_df,
    l2: BINARY_CONFIG.l2,
    iterations: BINARY_CONFIG.iterations,
    learning_rate: BINARY_CONFIG.learning_rate,
    class_weighting: { method: "negative/positive ratio", positive_weight: round(positiveWeight) },
    vectorizer: serializeTfidf(binaryTfidf),
    weights: Array.from(binaryModel.weights, (value) => round(value)),
    bias: round(binaryModel.bias),
    top_positive_features: topPositive.map((item) => ({ feature: item.feature, weight: round(item.weight, 4), documents: item.df })),
  },
  category: {
    name: CATEGORY_CONFIG.name,
    status: "experimental_low_data",
    feature_mode: CATEGORY_CONFIG.feature_mode,
    min_df: CATEGORY_CONFIG.min_df,
    max_features: CATEGORY_CONFIG.max_features,
    l2: CATEGORY_CONFIG.l2,
    classes: presentClasses,
    class_support: Object.fromEntries(presentClasses.map((name) => [name, positives.filter((row) => row.category === name).length])),
    vectorizer: serializeTfidf(categoryTfidf),
    weights: categoryModel.weights.map((row) => Array.from(row, (value) => round(value))),
    bias: Array.from(categoryModel.bias, (value) => round(value)),
    evaluation: evaluation?.category?.models?.[CATEGORY_CONFIG.name]?.metrics
      ? { leave_one_out_accuracy: evaluation.category.models[CATEGORY_CONFIG.name].metrics.accuracy, macro_f1: evaluation.category.models[CATEGORY_CONFIG.name].metrics.macro_f1, majority_baseline_accuracy: evaluation.category.models["majority-class"].metrics.accuracy }
      : null,
  },
  embedding_comparison: evaluation ? {
    model: evaluation.config.embedding_model,
    used_in_final_model: false,
    reason: "Multilingual embeddings (paraphrase-multilingual-MiniLM-L12-v2) scored lower than word TF-IDF on repeated CV and did not improve the blend; the final screener is dependency-free at inference.",
    metrics: Object.fromEntries(Object.entries(evaluation.binary.models).map(([name, value]) => [name, { roc_auc: value.summary.roc_auc.mean, average_precision: value.summary.average_precision.mean }])),
  } : null,
  evaluation_summary: evaluation ? {
    binary_selected: evaluation.binary.models[BINARY_CONFIG.name].summary,
    priors: evaluation.binary.priors,
    threshold_sweep_selected: evaluation.threshold_sweep_selected,
  } : null,
};

mkdirSync(resolve(ROOT, "artifacts"), { recursive: true });
const artifactPath = resolve(ROOT, "artifacts/screener-model.json");
writeFileSync(artifactPath, JSON.stringify(artifact) + "\n");
const bytes = readFileSync(artifactPath).length;
console.log(JSON.stringify({ artifact: artifactPath, bytes, features: binaryDim, category_features: categoryDim, positive_weight: round(positiveWeight), thresholds: THRESHOLDS, top_positive_features: topPositive.map((item) => `${item.feature} (${round(item.weight, 2)})`).slice(0, 12) }, null, 2));
