import { fitTfidf, vectorize, serializeTfidf, deserializeTfidf } from "../tfidf.mjs";
import { toDense, trainBinaryLogReg, predictBinary } from "../linear.mjs";

export const SCREENING_CANDIDATES = [
  { mode: "word", class_weighted: false },
  { mode: "word", class_weighted: true },
  { mode: "word+char", class_weighted: false },
  { mode: "word+char", class_weighted: true },
];
export const SCREENING_CONFIG = { min_df: 2, max_features: 3000, l2: 0.001, iterations: 250, learning_rate: 0.05 };

export function trainScreeningModel(rows, variant, config = SCREENING_CONFIG) {
  const tfidf = fitTfidf(rows.map((row) => row.text), { minDf: config.min_df, maxFeatures: config.max_features, mode: variant.mode });
  const vectors = rows.map((row) => toDense(vectorize(tfidf, row.text), tfidf.vocabulary.size));
  const positives = rows.filter((row) => row.is_problem === 1).length;
  const positiveWeight = variant.class_weighted && positives ? (rows.length - positives) / positives : 1;
  const linear = trainBinaryLogReg(vectors, rows.map((row) => row.is_problem), {
    l2: config.l2, iterations: config.iterations, lr: config.learning_rate, positiveWeight,
  });
  return { tfidf, linear, variant, config, positiveWeight };
}

export function scoreGrievance(model, text) {
  const vector = toDense(vectorize(model.tfidf, text), model.tfidf.vocabulary.size);
  return predictBinary(model.linear, vector);
}

export function serializeScreeningModel(model, threshold) {
  return { variant: model.variant, config: model.config, positive_weight: model.positiveWeight, threshold,
    vectorizer: serializeTfidf(model.tfidf),
    weights: Array.from(model.linear.weights, (value) => Number(value.toFixed(6))),
    bias: Number(model.linear.bias.toFixed(6)) };
}

export function deserializeScreeningModel(raw) {
  const tfidf = deserializeTfidf(raw.vectorizer);
  if (!Number.isFinite(raw.threshold) || raw.threshold <= 0 || raw.threshold >= 1 || raw.weights.length !== tfidf.vocabulary.size) {
    throw new Error("Invalid screening model dimensions or threshold");
  }
  return { tfidf, linear: { weights: Float64Array.from(raw.weights), bias: raw.bias },
    threshold: raw.threshold, variant: raw.variant, config: raw.config, positiveWeight: raw.positive_weight };
}
