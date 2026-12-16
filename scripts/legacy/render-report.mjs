// Render artifacts/evaluation-report.md from artifacts/evaluation.json.
import { readFileSync, writeFileSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const e = JSON.parse(readFileSync(resolve(root, "artifacts/evaluation.json"), "utf8"));
const pct = (value) => `${(value * 100).toFixed(1)}%`;
const f3 = (value) => Number(value).toFixed(3);

const lines = [];
lines.push("# Grievance screener: evaluation report", "");
lines.push(`Generated: ${e.generated_at}`, "");
lines.push("## Dataset", "");
lines.push(`- ${e.dataset.total} candidate posts; ${e.dataset.positives} labeled grievance (positive), ${e.dataset.negatives} negative. Base rate ${pct(e.dataset.base_rate)}.`);
lines.push(`- Labels: ${e.dataset.labels ?? "agent_review_v1"} (assistant review, pending human confirmation). ${e.dataset.needs_review} rows flagged for human review.`);
lines.push(`- Category support among positives: ${Object.entries(e.dataset.by_category).map(([k, v]) => `${k} ${v}`).join(", ")}.`);
lines.push(`- Text hash: \`${e.dataset.text_sha256}\`.`, "");
lines.push("## Binary screening: 10x repeated stratified 5-fold CV (n=90)", "");
lines.push("| Model | F1 @0.5 | ROC-AUC | Avg. precision | Accuracy | Balanced accuracy |", "| --- | --- | --- | --- | --- | --- |");
lines.push(`| Majority / prior: keyword screen (11 flagged) | ${f3(e.binary.priors.keyword.f1)} | - | - | - | - |`);
lines.push(`| Prior: semantic screen (19 flagged) | ${f3(e.binary.priors.semantic.f1)} | - | - | - | - |`);
for (const [name, data] of Object.entries(e.binary.models)) {
  const s = data.summary;
  lines.push(`| ${name} | ${f3(s.f1.mean)} ± ${f3(s.f1.std)} | ${f3(s.roc_auc.mean)} | ${f3(s.average_precision.mean)} | ${f3(s.accuracy.mean)} | ${f3(s.balanced_accuracy.mean)} |`);
}
lines.push("", "Prior screeners (keyword and semantic) are evaluated once against the new labels; they were not trained on them.", "");
lines.push("### Selected model: `word-tfidf-logreg` (word unigram + bigram TF-IDF, class-weighted L2 logistic regression)", "");
lines.push("Threshold sweep on mean out-of-fold scores:", "", "| Threshold | TP | FP | FN | Precision | Recall | F1 |", "| --- | --- | --- | --- | --- | --- | --- |");
for (const row of e.threshold_sweep_selected) lines.push(`| ${row.threshold} | ${row.tp} | ${row.fp} | ${row.fn} | ${row.precision} | ${row.recall} | ${row.f1} |`);
lines.push("", "Chosen thresholds: **review = 0.15** (flag candidate for human screening; higher recall), **likely = 0.25** (stronger flag; best F1 region). Both are class-weighted scores, not calibrated probabilities. Every decision remains a human decision.");
lines.push("", "## Category routing: leave-one-out on 14 grievance posts", "");
lines.push(`Classes and support: ${Object.entries(e.category.class_support).map(([k, v]) => `${k} ${v}`).join(", ")}.`, "");
lines.push("| Model | LOO accuracy | Macro-F1 |", "| --- | --- | --- |");
lines.push(`| majority-class (${e.category.models["majority-class"].prediction}) | ${f3(e.category.models["majority-class"].metrics.accuracy)} | ${f3(e.category.models["majority-class"].metrics.macro_f1)} |`);
for (const name of ["tfidf-softmax", "embedding-softmax", "hybrid-softmax"]) lines.push(`| ${name} | ${f3(e.category.models[name].metrics.accuracy)} | ${f3(e.category.models[name].metrics.macro_f1)} |`);
lines.push("", "**Finding:** no learned router beats predicting the majority class. With 14 positives and 1-2 examples for three categories, the category model is shipped only as an experimental suggestion and must not drive routing. Collect more labeled grievances per category (at least 10-20 each) before treating it as a router.", "");
lines.push("## Comparison with the earlier screen fields in the source data", "");
lines.push("- The keyword screen flagged 11 posts; 2 match the new positive labels (9 false positives, 12 missed positives).");
lines.push("- The hybrid/semantic screen flagged 19 posts; 4 match the new positive labels (15 false positives, 10 missed positives).");
lines.push("- Both earlier screens labeled most posts \"uncertain\" and left `is_problem` null; the 90 reviewed labels here are a new supervision signal.", "");
lines.push("## Caveats", "");
lines.push("- Labels are an assistant review of all 90 posts, not gold-standard human annotation. Five rows carry `needs_review`.");
lines.push("- The sample is 90 posts from one university community, mostly Bengali with English and romanized Bengali; it is not a random sample of complaints.");
lines.push("- CV variance is large because there are only 14 positives; treat metrics as rough.");
lines.push("- The model rewards words that happen to appear in the labeled positives and can miss out-of-vocabulary complaints; use the review threshold and human review.");
lines.push("- Embedding comparison uses `" + e.config.embedding_model + "`; embeddings underperformed word TF-IDF on this small labeled set and are not needed at inference.");

writeFileSync(resolve(root, "artifacts/evaluation-report.md"), lines.join("\n") + "\n");
console.log("Wrote artifacts/evaluation-report.md");
