import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { ROOT } from "../paths.mjs";

export { ROOT };
export const CATEGORIES = ["Academic", "Administration", "Campus facilities", "Financial", "IT infrastructure", "Transportation"];
export const NON_GRIEVANCE_CATEGORIES = ["Lost and found"];

function readJsonl(path) {
  return readFileSync(path, "utf8").split(/\r?\n/).filter((line) => line.trim().length > 0).map((line) => JSON.parse(line));
}

export function sha256(value) {
  return createHash("sha256").update(value).digest("hex");
}

export function loadDataset(root = ROOT) {
  const candidates = readJsonl(resolve(root, "data/source/candidates.jsonl"));
  const ranked = readJsonl(resolve(root, "data/source/ranked_candidates.jsonl"));
  const labels = readJsonl(resolve(root, "data/labels.jsonl"));
  const keywordProblems = readJsonl(resolve(root, "data/source/problems.jsonl"));

  if (candidates.length !== 90) throw new Error(`Expected 90 candidates, found ${candidates.length}`);
  if (labels.length !== 90) throw new Error(`Expected 90 labels, found ${labels.length}`);

  const rankedById = new Map(ranked.map((row) => [row.id, row]));
  const keywordIds = new Set(keywordProblems.map((row) => row.id));
  const labelById = new Map(labels.map((row) => [row.id, row]));
  const seen = new Set();

  const rows = candidates.map((candidate) => {
    const label = labelById.get(candidate.id);
    if (!label) throw new Error(`Missing label for ${candidate.id}`);
    if (seen.has(candidate.id)) throw new Error(`Duplicate candidate id ${candidate.id}`);
    seen.add(candidate.id);
    if (label.content_hash !== candidate.content_hash) throw new Error(`Hash mismatch for ${candidate.id}`);
    if (label.is_problem && !CATEGORIES.includes(label.category)) throw new Error(`Invalid category for ${candidate.id}: ${label.category}`);
    if (!label.is_problem && label.category !== null && !NON_GRIEVANCE_CATEGORIES.includes(label.category)) {
      throw new Error(`Non-grievance row has unexpected category for ${candidate.id}: ${label.category}`);
    }
    const prior = rankedById.get(candidate.id) ?? {};
    return {
      id: candidate.id,
      index: label.index,
      text: candidate.text ?? "",
      rawCategories: candidate.categories ?? [],
      is_problem: label.is_problem === true,
      category: label.is_problem ? label.category : null,
      confidence: label.confidence,
      needs_review: label.needs_review === true,
      note: label.reviewer_note,
      prior: {
        keyword_match: keywordIds.has(candidate.id) || Boolean(prior.keyword_match),
        keyword_categories: candidate.categories ?? [],
        semantic_category: prior.semantic_category ?? null,
        semantic_score: prior.semantic_score ?? null,
        non_problem_score: prior.non_problem_score ?? null,
        screening_status: prior.screening_status ?? null,
      },
    };
  });

  for (const label of labels) if (!seen.has(label.id)) throw new Error(`Label without a candidate: ${label.id}`);
  return rows;
}

export function datasetSummary(rows) {
  const byCategory = {};
  const byConfidence = {};
  const byPriorStatus = {};
  let positives = 0;
  for (const row of rows) {
    if (row.is_problem) {
      positives += 1;
      byCategory[row.category] = (byCategory[row.category] ?? 0) + 1;
    }
    byConfidence[row.confidence] = (byConfidence[row.confidence] ?? 0) + 1;
    byPriorStatus[row.prior.screening_status] = (byPriorStatus[row.prior.screening_status] ?? 0) + 1;
  }
  return {
    total: rows.length,
    positives,
    negatives: rows.length - positives,
    base_rate: positives / rows.length,
    by_category: byCategory,
    by_confidence: byConfidence,
    by_prior_status: byPriorStatus,
    needs_review: rows.filter((row) => row.needs_review).length,
    text_sha256: sha256(rows.map((row) => `${row.id}:${row.text}`).join("\n")),
  };
}
