import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { ROOT } from "../paths.mjs";
import { deserializeTfidf, vectorize } from "../tfidf.mjs";
import { toDense, sigmoid, softmax, dot } from "../linear.mjs";
import { explainContributions, normalizeText } from "../text.mjs";

export const DEFAULT_MODEL_PATH = resolve(ROOT, "artifacts/screener-model.json");
export const MAX_TEXT_LENGTH = 20000;

const round = (value, digits = 4) => Number(value.toFixed(digits));

/** Load and hydrate a trained artifact (see artifacts/screener-model.json). */
export function loadModel(path = DEFAULT_MODEL_PATH) {
  const raw = JSON.parse(readFileSync(path, "utf8"));
  if (raw.format !== "grievance-screener-model@1") throw new Error(`Unsupported model format: ${raw.format}`);
  const binaryTfidf = deserializeTfidf(raw.binary.vectorizer);
  const categoryTfidf = deserializeTfidf(raw.category.vectorizer);
  return {
    meta: raw.meta,
    thresholds: raw.thresholds,
    binary: {
      tfidf: binaryTfidf,
      dim: binaryTfidf.vocabulary.size,
      weights: Float64Array.from(raw.binary.weights),
      bias: raw.binary.bias,
    },
    category: {
      tfidf: categoryTfidf,
      dim: categoryTfidf.vocabulary.size,
      classes: raw.category.classes,
      weights: raw.category.weights.map((row) => Float64Array.from(row)),
      bias: Float64Array.from(raw.category.bias),
      status: raw.category.status,
    },
  };
}

/**
 * Screen one text. Pure function over the loaded model (no network, no database, no identity fields).
 * Decisions: score >= likely -> likely_grievance; score >= review -> uncertain; otherwise likely_not_grievance.
 * The category block is an explicitly experimental suggestion and never an authoritative route.
 */
export function screenText(model, text, options = {}) {
  if (typeof text !== "string") throw new TypeError("text must be a string");
  if (text.length > MAX_TEXT_LENGTH) throw new RangeError(`text exceeds ${MAX_TEXT_LENGTH} characters`);
  const normalized = normalizeText(text);
  if (!normalized) throw new Error("Text is empty after normalization");
  const sparse = vectorize(model.binary.tfidf, text);
  const dense = toDense(sparse, model.binary.dim);
  const score = sigmoid(dot(model.binary.weights, dense) + model.binary.bias);
  const reviewThreshold = options.reviewThreshold ?? model.thresholds.review;
  const likelyThreshold = options.likelyThreshold ?? model.thresholds.likely;
  if (!(reviewThreshold <= likelyThreshold)) throw new RangeError("reviewThreshold must not exceed likelyThreshold");
  const screening = score >= likelyThreshold ? "likely_grievance" : score >= reviewThreshold ? "uncertain" : "likely_not_grievance";

  let category = null;
  if (score >= reviewThreshold) {
    const categorySparse = vectorize(model.category.tfidf, text);
    const categoryDense = toDense(categorySparse, model.category.dim);
    const logits = model.category.classes.map((_, k) => dot(model.category.weights[k], categoryDense) + model.category.bias[k]);
    const probabilities = softmax(logits);
    const ranked = probabilities
      .map((probability, index) => ({ label: model.category.classes[index], probability: round(probability) }))
      .sort((a, b) => b.probability - a.probability);
    category = {
      suggested: ranked[0].label,
      confidence: ranked[0].probability,
      alternatives: ranked.slice(1, 3),
      status: model.category.status,
      note: "Experimental: leave-one-out evaluation only matched the majority-class baseline. Treat as a weak hint for a human reviewer, never as an automatic route.",
    };
  }

  return {
    screening,
    grievance_score: round(score),
    review_recommended: score >= reviewThreshold,
    thresholds: { review: reviewThreshold, likely: likelyThreshold },
    category,
    signals: explainContributions(model.binary.weights, model.binary.tfidf.vocabulary, sparse, 5),
    model: {
      name: model.meta.name,
      version: model.meta.version,
      labels: model.meta.labels,
      training_rows: model.meta.training_rows,
    },
    notice: "Screening aid only. Labels are agent-proposed and pending human review; a person decides whether a case is routed or merged.",
  };
}
