import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { ROOT } from "../paths.mjs";
import { deserializeCategoryModel, predictCategories, serializeCategoryModel, trainCategoryModel } from "../category/model.mjs";
import { deserializeScreeningModel, scoreGrievance, serializeScreeningModel, trainScreeningModel } from "../screening/model.mjs";

export const PIPELINE_MODEL_PATH = resolve(ROOT, "artifacts/pipeline-model.json");

export function trainPipeline(data, selection, evaluation) {
  const eligibleClasses = evaluation.eligible_classes;
  const screening = trainScreeningModel(data.rows, selection.variant);
  const category = trainCategoryModel(data.positives, eligibleClasses);
  return { screening, category, threshold: selection.threshold, classes: data.classes,
    manualReviewClasses: evaluation.manual_review_classes,
    meta: { name: "CampusCare grievance and category pipeline", version: "1.0.0-provisional",
      trained_at: new Date().toISOString(), source_sha256: data.source_sha256,
      training_rows: data.rows.length, positive_rows: data.positives.length,
      labels: "Source screening and category fields; not independently human-reviewed",
      selection: { variant: selection.variant, threshold: selection.threshold, inner_f2: selection.f2 },
      evaluation: { screening: evaluation.screening, category_conditional_on_true_grievance: evaluation.category_conditional_on_true_grievance,
        category_end_to_end_on_true_grievance: evaluation.category_end_to_end_on_true_grievance } } };
}

export function predictPipeline(model, text) {
  if (typeof text !== "string" || !text.trim() || text.length > 20000) throw new Error("text must be a nonempty string of at most 20000 characters");
  const rawScore = scoreGrievance(model.screening, text);
  const isGrievance = rawScore >= model.threshold;
  const categoryResult = isGrievance ? predictCategories(model.category, text) : null;
  return { is_grievance: isGrievance, grievance_score: Number(rawScore.toFixed(4)), grievance_threshold: model.threshold,
    categories: categoryResult?.suggested ?? [], ranked_categories: categoryResult?.ranked ?? [],
    manual_review_categories: isGrievance ? model.manualReviewClasses : [],
    review_required: isGrievance || Math.abs(rawScore - model.threshold) <= 0.1,
    notice: "Source labels are provisional. Human review is required before case routing; scores are not calibrated probabilities." };
}

export function serializePipeline(model) {
  return { format: "grievance-pipeline@1", meta: model.meta, classes: model.classes,
    manual_review_classes: model.manualReviewClasses,
    screening: serializeScreeningModel(model.screening, model.threshold),
    category: serializeCategoryModel(model.category, { name: "multi-label category suggester", version: model.meta.version }) };
}

export function deserializePipeline(raw) {
  if (raw?.format !== "grievance-pipeline@1") throw new Error("Unsupported pipeline model format");
  if (!Array.isArray(raw.classes) || !Array.isArray(raw.manual_review_classes)) throw new Error("Invalid category taxonomy");
  const screening = deserializeScreeningModel(raw.screening);
  const category = deserializeCategoryModel(raw.category);
  return { meta: raw.meta, classes: raw.classes, manualReviewClasses: raw.manual_review_classes,
    screening, category, threshold: screening.threshold };
}

export function loadPipeline(path = PIPELINE_MODEL_PATH) {
  return deserializePipeline(JSON.parse(readFileSync(path, "utf8")));
}
