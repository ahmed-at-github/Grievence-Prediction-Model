import { binaryMetrics } from "../linear.mjs";
import { scoreCategories } from "./metrics.mjs";
import { trainCategoryModel, predictCategories } from "../category/model.mjs";
import { SCREENING_CANDIDATES, scoreGrievance, trainScreeningModel } from "../screening/model.mjs";
import { duplicateGroups, groupedStratifiedFolds } from "./splits.mjs";

function f2(metrics) {
  const p = metrics.precision, r = metrics.recall;
  return p + r ? 5 * p * r / (4 * p + r) : 0;
}

function thresholdCandidates() {
  return Array.from({ length: 17 }, (_, index) => Number((0.1 + index * 0.05).toFixed(2)));
}

function bestThreshold(labels, scores) {
  return thresholdCandidates().map((threshold) => {
    const metrics = binaryMetrics(labels, scores.map((score) => Number(score >= threshold)), scores);
    return { threshold, f2: f2(metrics), metrics };
  }).sort((a, b) => b.f2 - a.f2 || b.metrics.precision - a.metrics.precision || b.threshold - a.threshold)[0];
}

/** Select feature mode, class weighting and threshold using only these rows. */
export function selectScreening(rows, count = 2, seed = 3107) {
  const folds = groupedStratifiedFolds(rows, count, seed);
  const labels = rows.map((row) => row.is_problem);
  const candidates = SCREENING_CANDIDATES.map((variant) => {
    const scores = new Array(rows.length);
    for (const testIndices of folds) {
      const testSet = new Set(testIndices);
      const model = trainScreeningModel(rows.filter((_, index) => !testSet.has(index)), variant);
      testIndices.forEach((index) => { scores[index] = scoreGrievance(model, rows[index].text); });
    }
    const chosen = bestThreshold(labels, scores);
    return { variant, threshold: chosen.threshold, f2: chosen.f2, metrics: chosen.metrics };
  });
  candidates.sort((a, b) => b.f2 - a.f2 || b.metrics.average_precision - a.metrics.average_precision ||
    Number(a.variant.class_weighted) - Number(b.variant.class_weighted));
  return { ...candidates[0], candidates };
}

export function evaluatePipeline(data, onFold = () => {}) {
  const { rows, positives, classes, source_sha256 } = data;
  const eligibleClasses = classes.filter((name) => positives.filter((row) => row.categories.includes(name)).length >= 2);
  const manualReviewClasses = classes.filter((name) => !eligibleClasses.includes(name));
  const folds = groupedStratifiedFolds(rows, 5);
  const screeningScores = new Array(rows.length);
  const screeningPredictions = new Array(rows.length);
  const conditionalCategories = new Array(rows.length).fill(null);
  const gatedCategories = new Array(rows.length).fill(null);
  const foldSelections = [];
  for (const [foldIndex, testIndices] of folds.entries()) {
    const testSet = new Set(testIndices);
    const trainRows = rows.filter((_, index) => !testSet.has(index));
    const chosen = selectScreening(trainRows, 2, 3107 + foldIndex);
    const screener = trainScreeningModel(trainRows, chosen.variant);
    const categoryModel = trainCategoryModel(trainRows.filter((row) => row.is_problem === 1), eligibleClasses);
    for (const index of testIndices) {
      const row = rows[index];
      const score = scoreGrievance(screener, row.text);
      const predicted = score >= chosen.threshold;
      screeningScores[index] = score;
      screeningPredictions[index] = Number(predicted);
      conditionalCategories[index] = row.is_problem === 1 ? predictCategories(categoryModel, row.text).suggested : [];
      gatedCategories[index] = predicted ? predictCategories(categoryModel, row.text).suggested : [];
    }
    foldSelections.push({ fold: foldIndex + 1, train_rows: trainRows.length, test_rows: testIndices.length,
      test_positives: testIndices.filter((index) => rows[index].is_problem === 1).length,
      variant: chosen.variant, threshold: chosen.threshold, inner_f2: chosen.f2 });
    onFold(foldIndex + 1, folds.length);
  }
  const binary = binaryMetrics(rows.map((row) => row.is_problem), screeningPredictions, screeningScores);
  const positiveIndices = rows.flatMap((row, index) => row.is_problem === 1 ? [index] : []);
  const positiveRows = positiveIndices.map((index) => rows[index]);
  const conditional = scoreCategories(positiveRows, positiveIndices.map((index) => conditionalCategories[index]), eligibleClasses);
  const gated = scoreCategories(positiveRows, positiveIndices.map((index) => gatedCategories[index]), eligibleClasses);
  const falsePositiveCategories = rows.reduce((sum, row, index) => sum + (row.is_problem === 0 ? gatedCategories[index].length : 0), 0);
  return { generated_at: new Date().toISOString(), source_sha256, method: "nested grouped 5-fold evaluation; 2-fold inner screening selection",
    rows: rows.length, positives: positives.length, negatives: rows.length - positives.length,
    independent_groups: duplicateGroups(rows).length, classes, eligible_classes: eligibleClasses,
    manual_review_classes: manualReviewClasses, folds: foldSelections,
    screening: binary, category_conditional_on_true_grievance: conditional,
    category_end_to_end_on_true_grievance: gated, false_positive_category_suggestions_on_negatives: falsePositiveCategories,
    warning: "Scores measure agreement with source labels, which have not been independently human-reviewed." };
}
