import { mkdirSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { ROOT } from "../src/paths.mjs";
import { loadDataset } from "../src/category/data.mjs";
import { evaluatePipeline, selectScreening } from "../src/evaluation/pipeline.mjs";
import { PIPELINE_MODEL_PATH, serializePipeline, trainPipeline } from "../src/pipeline/model.mjs";

const data = loadDataset();
const evaluation = evaluatePipeline(data, (fold, total) => console.log(`Evaluated fold ${fold}/${total}`));
const evaluationPath = resolve(ROOT, "artifacts/pipeline-evaluation.json");
mkdirSync(resolve(ROOT, "artifacts"), { recursive: true });
writeFileSync(evaluationPath, JSON.stringify(evaluation, null, 2) + "\n");

const evalOnly = process.argv.includes("--eval-only");
let selection = null;
if (!evalOnly) {
  selection = selectScreening(data.rows, 3, 91207);
  const model = trainPipeline(data, selection, evaluation);
  writeFileSync(PIPELINE_MODEL_PATH, JSON.stringify(serializePipeline(model)) + "\n");
}
console.log(JSON.stringify({ evaluation: evaluationPath, artifact: evalOnly ? null : PIPELINE_MODEL_PATH,
  source_sha256: data.source_sha256, screening: evaluation.screening,
  category_conditional_on_true_grievance: evaluation.category_conditional_on_true_grievance,
  category_end_to_end_on_true_grievance: evaluation.category_end_to_end_on_true_grievance,
  final_selection: selection && { variant: selection.variant, threshold: selection.threshold, inner_f2: selection.f2 } }, null, 2));
