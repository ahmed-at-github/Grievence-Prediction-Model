import test from "node:test";
import assert from "node:assert/strict";
import { categoryNames, loadDataset, parseDataset } from "../src/category/data.mjs";
import { duplicateGroups, groupedStratifiedFolds } from "../src/evaluation/splits.mjs";
import { loadPipeline, predictPipeline } from "../src/pipeline/model.mjs";
import { createPipelineServer } from "../src/pipeline/server.mjs";

const row = (id, hash, isProblem, categories = []) => ({ id, content_hash: hash, text: `Post ${id} about campus services`, is_problem: isProblem, categories });
const source = (rows) => rows.map((item) => JSON.stringify(item)).join("\n") + "\n";

test("full dataset accepts negatives without categories and cleans positive category arrays", () => {
  assert.deepEqual(categoryNames(["Academic", null, "Academic", " Administration "]), ["Academic", "Administration"]);
  const data = parseDataset(source([row("p", "hp", 1, ["Academic", null, "Academic"]), row("n", "hn", 0)]));
  assert.equal(data.rows.length, 2);
  assert.deepEqual(data.positives[0].categories, ["Academic"]);
  assert.deepEqual(data.rows[1].categories, []);
  assert.throws(() => parseDataset(source([row("p", "hp", 1), row("n", "hn", 0)])), /no category/);
  assert.throws(() => parseDataset(source([row("p", "hp", 1, ["Academic"]), row("n", "hn", 0, ["Financial"])])), /Non-grievance has categories/);
  assert.throws(() => parseDataset(source([row("p", "h", 1, ["Academic"]), row("n", "h", 0)])), /Conflicting labels/);
});

test("the uploaded dataset has two classes and group splits keep connected duplicates together", () => {
  const data = loadDataset();
  assert.equal(data.rows.length, 306);
  assert.equal(data.positives.length, 82);
  assert.equal(duplicateGroups(data.rows).length, 298);
  const folds = groupedStratifiedFolds(data.rows);
  const foldOf = new Map(folds.flatMap((fold, index) => fold.map((rowIndex) => [rowIndex, index])));
  for (const group of duplicateGroups(data.rows)) assert.ok(group.every((index) => foldOf.get(index) === foldOf.get(group[0])));
  assert.ok(folds.every((fold) => fold.some((index) => data.rows[index].is_problem === 1) && fold.some((index) => data.rows[index].is_problem === 0)));
});

test("pipeline gates category inference and rejects invalid text", () => {
  const model = loadPipeline();
  assert.equal(model.meta.training_rows, 306);
  assert.equal(model.meta.positive_rows, 82);
  assert.ok(model.manualReviewClasses.includes("IT Division"));
  const text = "The student portal does not show my courses";
  const originalBias = model.screening.linear.bias;
  model.screening.linear.bias = -100;
  const negative = predictPipeline(model, text);
  assert.equal(negative.is_grievance, false);
  assert.deepEqual(negative.categories, []);
  assert.deepEqual(negative.ranked_categories, []);
  model.screening.linear.bias = 100;
  const positive = predictPipeline(model, text);
  assert.equal(positive.is_grievance, true);
  assert.equal(positive.ranked_categories.length, model.category.classes.length);
  assert.ok(positive.categories.every((name) => model.category.classes.includes(name)));
  model.screening.linear.bias = originalBias;
  assert.throws(() => predictPipeline(model, ""), /nonempty/);
});

test("API returns pipeline health and predictions", async () => {
  const server = createPipelineServer(loadPipeline());
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  try {
    const health = await (await fetch(`http://127.0.0.1:${port}/health`)).json();
    assert.equal(health.binary_screener_trained, true);
    assert.equal(health.categories.length, 6);
    const response = await fetch(`http://127.0.0.1:${port}/predict`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: "The buses are late" }) });
    const body = await response.json();
    assert.equal(response.status, 200);
    assert.equal(typeof body.is_grievance, "boolean");
    assert.equal(typeof body.grievance_score, "number");
    if (!body.is_grievance) assert.deepEqual(body.categories, []);
    const oversized = await fetch(`http://127.0.0.1:${port}/predict`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: "x".repeat(66000) }) });
    assert.equal(oversized.status, 413);
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
});
