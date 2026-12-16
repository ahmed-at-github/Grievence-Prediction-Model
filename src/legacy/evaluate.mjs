import { writeFileSync, mkdirSync } from "node:fs";
import { resolve } from "node:path";
import { loadDataset, datasetSummary, ROOT } from "./dataset.mjs";
import { fitTfidf, vectorize } from "../tfidf.mjs";
import { toDense, trainBinaryLogReg, predictBinary, trainMulticlassLogReg, predictMulticlass, binaryMetrics, multiclassMetrics, stratifiedFolds, leaveOneOutFolds } from "../linear.mjs";
import { fitKnn, predictKnnBinary, blendProbabilities } from "./models.mjs";
import { embedTexts, EMBEDDING_MODEL } from "./embeddings.mjs";
import { normalizeText } from "../text.mjs";
import { BINARY_CONFIG, CATEGORY_CONFIG, CLASS_NAMES } from "./config.mjs";

const REPEATS = 10;
const K_FOLDS = 5;

const rows = loadDataset();
const summary = datasetSummary(rows);
const labels = rows.map((row) => (row.is_problem ? 1 : 0));
const classes = CLASS_NAMES.filter((name) => rows.some((row) => row.is_problem && row.category === name));

const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;
const std = (values) => { const m = mean(values); return Math.sqrt(mean(values.map((v) => (v - m) ** 2))); };
const round = (value, digits = 4) => Number(value.toFixed(digits));

function summarize(list) {
  const out = {};
  for (const key of ["accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "average_precision"]) {
    const values = list.map((m) => m[key]).filter((v) => typeof v === "number");
    out[key] = { mean: round(mean(values)), std: round(std(values)) };
  }
  return out;
}

function positiveWeight(trainRows) {
  const pos = trainRows.filter((row) => row.is_problem).length;
  const neg = trainRows.length - pos;
  return pos > 0 ? neg / pos : 1;
}

function fitWordModel(trainRows, config = BINARY_CONFIG) {
  const tfidf = fitTfidf(trainRows.map((row) => row.text), { minDf: config.min_df, mode: config.feature_mode });
  const dim = tfidf.vocabulary.size;
  const X = trainRows.map((row) => toDense(vectorize(tfidf, row.text), dim));
  const y = trainRows.map((row) => (row.is_problem ? 1 : 0));
  const model = trainBinaryLogReg(X, y, {
    l2: config.l2,
    iterations: config.iterations,
    lr: config.learning_rate,
    positiveWeight: config.class_weighted ? positiveWeight(trainRows) : 1,
  });
  return { tfidf, model, dim };
}

function predictWordModel(fitted, row) {
  return predictBinary(fitted.model, toDense(vectorize(fitted.tfidf, row.text), fitted.dim));
}

function fitEmbeddingModel(trainRows, embeddings, l2) {
  const X = trainRows.map((row) => Float64Array.from(embeddings.get(row.id)));
  const y = trainRows.map((row) => (row.is_problem ? 1 : 0));
  return trainBinaryLogReg(X, y, { l2, positiveWeight: positiveWeight(trainRows), iterations: 700, lr: 0.05 });
}

function runCv(scoreFold) {
  const repeats = [];
  const oofSum = new Float64Array(rows.length);
  for (let repeat = 1; repeat <= REPEATS; repeat += 1) {
    const folds = stratifiedFolds(labels, K_FOLDS, 1000 + repeat);
    const preds = new Array(rows.length).fill(null);
    for (const testIdx of folds) {
      const testSet = new Set(testIdx);
      const trainIdx = rows.map((_, i) => i).filter((i) => !testSet.has(i));
      const scores = scoreFold(trainIdx, testIdx);
      testIdx.forEach((rowIndex, position) => { preds[rowIndex] = scores[position]; oofSum[rowIndex] += scores[position]; });
    }
    repeats.push(binaryMetrics(labels, preds.map((score) => (score >= 0.5 ? 1 : 0)), preds));
  }
  return { summary: summarize(repeats), repeats, oof: Array.from(oofSum, (value) => value / REPEATS) };
}

const scored = {};
const modelRunners = {
  "word-tfidf-logreg": (trainIdx, testIdx) => {
    const fitted = fitWordModel(trainIdx.map((i) => rows[i]));
    return testIdx.map((i) => predictWordModel(fitted, rows[i]));
  },
  "word-char-tfidf-logreg": (trainIdx, testIdx) => {
    const fitted = fitWordModel(trainIdx.map((i) => rows[i]), { ...BINARY_CONFIG, feature_mode: "word+char" });
    return testIdx.map((i) => predictWordModel(fitted, rows[i]));
  },
};
for (const [name, runner] of Object.entries(modelRunners)) scored[name] = runCv(runner);

const embeddings = await (async () => {
  const vectors = await embedTexts(rows.map((row) => normalizeText(row.text)));
  return new Map(rows.map((row, index) => [row.id, vectors[index]]));
})();

scored["embedding-knn"] = runCv((trainIdx, testIdx) => {
  const knn = fitKnn(trainIdx.map((i) => rows[i]), embeddings, 5);
  return testIdx.map((i) => predictKnnBinary(knn, Float64Array.from(embeddings.get(rows[i].id))));
});
scored["embedding-logreg"] = runCv((trainIdx, testIdx) => {
  const model = fitEmbeddingModel(trainIdx.map((i) => rows[i]), embeddings, 0.0003);
  return testIdx.map((i) => predictBinary(model, Float64Array.from(embeddings.get(rows[i].id))));
});
scored["hybrid-word0.8-embed0.2"] = runCv((trainIdx, testIdx) => {
  const trainRows = trainIdx.map((i) => rows[i]);
  const word = fitWordModel(trainRows);
  const embed = fitEmbeddingModel(trainRows, embeddings, 0.0003);
  return testIdx.map((i) => blendProbabilities(predictWordModel(word, rows[i]), predictBinary(embed, Float64Array.from(embeddings.get(rows[i].id))), 0.8));
});

console.log("Binary screening (repeated stratified 5-fold CV, 10 repeats):");
for (const [name, result] of Object.entries(scored)) {
  console.log(" ", name.padEnd(26), "F1@.5", result.summary.f1.mean.toFixed(3), "AUC", result.summary.roc_auc.mean.toFixed(3), "AP", result.summary.average_precision.mean.toFixed(3), "acc", result.summary.accuracy.mean.toFixed(3), "bal-acc", result.summary.balanced_accuracy.mean.toFixed(3));
}

const priors = {
  keyword: (() => { const scores = rows.map((row) => (row.prior.keyword_match ? 1 : 0)); return binaryMetrics(labels, scores, scores); })(),
  semantic: (() => { const scores = rows.map((row) => (row.prior.screening_status === "likely_problem" ? 1 : 0)); return binaryMetrics(labels, scores, scores); })(),
};
console.log(" prior-keyword (11 flagged)    ", JSON.stringify({ tp: priors.keyword.tp, fp: priors.keyword.fp, fn: priors.keyword.fn, precision: round(priors.keyword.precision, 3), recall: round(priors.keyword.recall, 3), f1: round(priors.keyword.f1, 3) }));
console.log(" prior-semantic (19 flagged)   ", JSON.stringify({ tp: priors.semantic.tp, fp: priors.semantic.fp, fn: priors.semantic.fn, precision: round(priors.semantic.precision, 3), recall: round(priors.semantic.recall, 3), f1: round(priors.semantic.f1, 3) }));

const selected = scored[BINARY_CONFIG.name];
const thresholdGrid = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75];
const thresholdSweep = thresholdGrid.map((threshold) => {
  const m = binaryMetrics(labels, selected.oof.map((score) => (score >= threshold ? 1 : 0)), selected.oof);
  return { threshold, tp: m.tp, fp: m.fp, tn: m.tn, fn: m.fn, precision: round(m.precision, 3), recall: round(m.recall, 3), f1: round(m.f1, 3) };
});
console.log("Threshold sweep (mean out-of-fold probabilities, selected model):");
for (const row of thresholdSweep) console.log("  ", `t=${row.threshold}`, `tp=${row.tp} fp=${row.fp} fn=${row.fn}`, `P=${row.precision} R=${row.recall} F1=${row.f1}`);

// Category routing: leave-one-out on the 14 grievance posts.
const positives = rows.filter((row) => row.is_problem);
const yCategory = positives.map((row) => classes.indexOf(row.category));
const categorySupport = Object.fromEntries(classes.map((name) => [name, positives.filter((row) => row.category === name).length]));
const majorityClass = classes.reduce((best, name) => (categorySupport[name] > categorySupport[best] ? name : best), classes[0]);
const categoryResults = {
  "majority-class": {
    prediction: majorityClass,
    metrics: multiclassMetrics(yCategory, positives.map(() => classes.indexOf(majorityClass)), classes.length),
  },
};
function categoryModel(kind, train, test) {
  if (kind === "tfidf-softmax") {
    const tfidf = fitTfidf(train.map((row) => row.text), { minDf: CATEGORY_CONFIG.min_df, maxFeatures: CATEGORY_CONFIG.max_features, mode: CATEGORY_CONFIG.feature_mode });
    const dim = tfidf.vocabulary.size;
    const model = trainMulticlassLogReg(train.map((row) => toDense(vectorize(tfidf, row.text), dim)), train.map((row) => classes.indexOf(row.category)), classes, { l2: CATEGORY_CONFIG.l2, iterations: CATEGORY_CONFIG.iterations, lr: CATEGORY_CONFIG.learning_rate });
    return predictMulticlass(model, toDense(vectorize(tfidf, test.text), dim));
  }
  const embedModel = trainMulticlassLogReg(train.map((row) => Float64Array.from(embeddings.get(row.id))), train.map((row) => classes.indexOf(row.category)), classes, { l2: 0.01, iterations: 700, lr: 0.05 });
  const pEmbed = predictMulticlass(embedModel, Float64Array.from(embeddings.get(test.id)));
  if (kind === "embedding-softmax") return pEmbed;
  const tfidf = fitTfidf(train.map((row) => row.text), { minDf: CATEGORY_CONFIG.min_df, maxFeatures: CATEGORY_CONFIG.max_features, mode: CATEGORY_CONFIG.feature_mode });
  const dim = tfidf.vocabulary.size;
  const tfidfModel = trainMulticlassLogReg(train.map((row) => toDense(vectorize(tfidf, row.text), dim)), train.map((row) => classes.indexOf(row.category)), classes, { l2: CATEGORY_CONFIG.l2, iterations: CATEGORY_CONFIG.iterations, lr: CATEGORY_CONFIG.learning_rate });
  const pTfidf = predictMulticlass(tfidfModel, toDense(vectorize(tfidf, test.text), dim));
  return pTfidf.map((value, index) => 0.7 * value + 0.3 * pEmbed[index]);
}
for (const kind of ["tfidf-softmax", "embedding-softmax", "hybrid-softmax"]) {
  const predictions = [];
  const yPred = [];
  for (let i = 0; i < positives.length; i += 1) {
    const train = positives.filter((_, index) => index !== i);
    const probs = categoryModel(kind, train, positives[i]);
    const predicted = probs.indexOf(Math.max(...probs));
    yPred.push(predicted);
    predictions.push({ index: positives[i].index, id: positives[i].id, true: positives[i].category, predicted: classes[predicted], probability: round(probs[predicted], 3) });
  }
  categoryResults[kind] = { metrics: multiclassMetrics(yCategory, yPred, classes.length), predictions };
  console.log("Category LOO", kind.padEnd(18), "accuracy", categoryResults[kind].metrics.accuracy.toFixed(3), "macro-F1", categoryResults[kind].metrics.macro_f1.toFixed(3));
}
console.log("Category LOO majority-class      ", "accuracy", categoryResults["majority-class"].metrics.accuracy.toFixed(3), "macro-F1", categoryResults["majority-class"].metrics.macro_f1.toFixed(3));
console.log("Category support:", JSON.stringify(categorySupport));

const out = {
  generated_at: new Date().toISOString(),
  dataset: summary,
  config: { repeats: REPEATS, folds: K_FOLDS, binary_selected: BINARY_CONFIG, category_selected: CATEGORY_CONFIG, classes, embedding_model: EMBEDDING_MODEL },
  binary: {
    models: Object.fromEntries(Object.entries(scored).map(([name, result]) => [name, { summary: result.summary }])),
    priors: Object.fromEntries(Object.entries(priors).map(([name, metrics]) => [name, { tp: metrics.tp, fp: metrics.fp, tn: metrics.tn, fn: metrics.fn, precision: round(metrics.precision, 3), recall: round(metrics.recall, 3), f1: round(metrics.f1, 3) }])),
  },
  threshold_sweep_selected: thresholdSweep,
  category: { method: "leave-one-out on 14 grievance posts", class_support: categorySupport, models: categoryResults },
  oof_predictions_selected: rows.map((row, index) => ({
    index: row.index, id: row.id, is_problem: row.is_problem, category: row.category, confidence: row.confidence, needs_review: row.needs_review,
    prior_keyword: row.prior.keyword_match, prior_semantic: row.prior.screening_status,
    p_selected: round(selected.oof[index], 4),
    p_word_char: round(scored["word-char-tfidf-logreg"].oof[index], 4),
    p_embedding_logreg: round(scored["embedding-logreg"].oof[index], 4),
    p_embedding_knn: round(scored["embedding-knn"].oof[index], 4),
    p_hybrid: round(scored["hybrid-word0.8-embed0.2"].oof[index], 4),
    text_preview: row.text.replace(/\s+/g, " ").trim().slice(0, 100),
  })),
};
mkdirSync(resolve(ROOT, "artifacts"), { recursive: true });
writeFileSync(resolve(ROOT, "artifacts/evaluation.json"), JSON.stringify(out, null, 2) + "\n");
console.log("Wrote artifacts/evaluation.json");
