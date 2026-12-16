import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { ROOT } from "../paths.mjs";
import { fitTfidf, vectorize, serializeTfidf, deserializeTfidf } from "../tfidf.mjs";
import { toDense, trainBinaryLogReg, predictBinary } from "../linear.mjs";

export const CATEGORY_MODEL_PATH = resolve(ROOT, "artifacts/category-model.json");
export const CATEGORY_THRESHOLD = 0.5;
export const CATEGORY_TRAIN_CONFIG = { min_df: 2, max_features: 3000, l2: 0.001, iterations: 400, learning_rate: 0.05 };

export function trainCategoryModel(rows, classes, config = CATEGORY_TRAIN_CONFIG) {
  const tfidf = fitTfidf(rows.map((row) => row.text), { minDf: config.min_df, maxFeatures: config.max_features, mode: "word" });
  const dim = tfidf.vocabulary.size;
  const vectors = rows.map((row) => toDense(vectorize(tfidf, row.text), dim));
  const models = classes.map((name) => trainBinaryLogReg(
    vectors,
    rows.map((row) => Number(row.categories.includes(name))),
    { l2: config.l2, iterations: config.iterations, lr: config.learning_rate },
  ));
  return { tfidf, classes, models, threshold: CATEGORY_THRESHOLD };
}

export function predictCategories(model, text, threshold = model.threshold) {
  if (typeof text !== "string" || !text.trim() || text.length > 20000) throw new Error("text must be a nonempty string of at most 20000 characters");
  if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) throw new Error("threshold must be between 0 and 1");
  const dense = toDense(vectorize(model.tfidf, text), model.tfidf.vocabulary.size);
  const scored = model.classes.map((label, index) => ({ label, rawScore: predictBinary(model.models[index], dense) }))
    .sort((a, b) => b.rawScore - a.rawScore || a.label.localeCompare(b.label));
  return {
    suggested: scored.filter((item) => item.rawScore >= threshold).map((item) => item.label),
    ranked: scored.map((item) => ({ label: item.label, score: Number(item.rawScore.toFixed(4)) })),
    threshold,
    status: "weak_source_categories",
    notice: "Categories come from mixed source fields, including earlier screening suggestions. A human must review every result; these scores are not calibrated probabilities.",
  };
}

export function serializeCategoryModel(model, meta) {
  return {
    format: "grievance-category-model@1",
    meta,
    threshold: model.threshold,
    classes: model.classes,
    vectorizer: serializeTfidf(model.tfidf),
    models: model.models.map(({ weights, bias }) => ({ weights: Array.from(weights, (value) => Number(value.toFixed(6))), bias: Number(bias.toFixed(6)) })),
  };
}

export function loadCategoryModel(path = CATEGORY_MODEL_PATH) {
  return deserializeCategoryModel(JSON.parse(readFileSync(path, "utf8")));
}

export function deserializeCategoryModel(raw) {
  if (raw.format !== "grievance-category-model@1") throw new Error(`Unsupported category model format: ${raw.format}`);
  const tfidf = deserializeTfidf(raw.vectorizer);
  if (raw.classes.length !== raw.models.length || raw.models.some((item) => item.weights.length !== tfidf.vocabulary.size)) throw new Error("Category model dimensions do not match");
  return { meta: raw.meta, threshold: raw.threshold, classes: raw.classes, tfidf, models: raw.models.map((item) => ({ weights: Float64Array.from(item.weights), bias: item.bias })) };
}
