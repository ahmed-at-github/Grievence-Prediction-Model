import test from "node:test";
import assert from "node:assert/strict";
import { loadDataset, datasetSummary, CATEGORIES } from "../../src/legacy/dataset.mjs";
import { normalizeText, tokenize, extractFeatures, featureLabel } from "../../src/text.mjs";
import { fitTfidf, vectorize, serializeTfidf, deserializeTfidf } from "../../src/tfidf.mjs";
import { toDense, trainBinaryLogReg, predictBinary, trainMulticlassLogReg, predictMulticlass, binaryMetrics, multiclassMetrics, stratifiedFolds, rocAuc, averagePrecision } from "../../src/linear.mjs";
import { loadModel, screenText } from "../../src/legacy/screen.mjs";
import { createScreenServer } from "../../src/legacy/server.mjs";

test("dataset: 90 rows, 14 grievances, valid categories, matching hashes", () => {
  const rows = loadDataset();
  const summary = datasetSummary(rows);
  assert.equal(rows.length, 90);
  assert.equal(summary.positives, 14);
  assert.equal(summary.negatives, 76);
  for (const row of rows) {
    if (row.is_problem) assert.ok(CATEGORIES.includes(row.category), `bad category ${row.category}`);
    else assert.equal(row.category, null);
    assert.ok(["high", "medium", "low"].includes(row.confidence));
  }
  assert.ok(summary.needs_review >= 1);
});

test("text: normalization removes scrape noise and unifies digits", () => {
  assert.equal(normalizeText("  Hello\u200B  WORLD See less https://x.test [redacted]  "), "hello world");
  assert.equal(normalizeText("ফি ১৫০০ টাকা"), "ফি 1500 টাকা");
  assert.equal(normalizeText(""), "");
});

test("text: Bengali combining marks stay inside their word", () => {
  const tokens = tokenize(normalizeText("ল্যাবের কম্পিউটারগুলো কাজ করছে না"));
  assert.deepEqual(tokens, ["ল্যাবের", "কম্পিউটারগুলো", "কাজ", "করছে", "না"]);
  const { counts } = extractFeatures("ল্যাবের কম্পিউটারগুলো কাজ করছে না", "word");
  assert.ok(counts.has("w:ল্যাবের"));
  assert.ok(counts.has("b:কাজ_করছে"));
  assert.equal(featureLabel("b:কাজ_করছে"), "কাজ করছে");
});

test("tfidf: vector is L2-normalized, round-trips through serialization, ignores unseen words", () => {
  const texts = ["ল্যাবের কম্পিউটার কাজ করছে না", "অভিনন্দন নতুন চেয়ারম্যান", "ফি পেমেন্ট কাজ করছে না", "ক্রিকেট টুর্নামেন্ট আজ"];
  const tfidf = fitTfidf(texts, { minDf: 1 });
  const vector = vectorize(tfidf, "ফি পেমেন্ট কাজ করছে না");
  const dense = toDense(vector, tfidf.vocabulary.size);
  const norm = Math.sqrt(dense.reduce((sum, value) => sum + value * value, 0));
  assert.ok(Math.abs(norm - 1) < 1e-9);
  const restored = deserializeTfidf(serializeTfidf(tfidf));
  const restoredVector = vectorize(restored, "ফি পেমেন্ট কাজ করছে না");
  assert.equal(restoredVector.length, vector.length);
  vector.forEach(([index, value], position) => {
    assert.equal(restoredVector[position][0], index);
    assert.ok(Math.abs(restoredVector[position][1] - value) < 1e-5);
  });
  assert.deepEqual(vectorize(tfidf, "zzzz qqqq"), []);
});

test("linear: binary logistic regression learns a separable toy problem", () => {
  const X = [[2, 0], [1.5, 0.2], [0, 2], [0.2, 1.5]].map((row) => Float64Array.from(row));
  const y = [1, 1, 0, 0];
  const model = trainBinaryLogReg(X, y, { l2: 0.001, iterations: 500, lr: 0.1 });
  assert.ok(predictBinary(model, X[0]) > 0.8);
  assert.ok(predictBinary(model, X[2]) < 0.2);
  const metrics = binaryMetrics(y, [1, 1, 0, 0], [0.9, 0.8, 0.1, 0.05]);
  assert.equal(metrics.f1, 1);
  assert.equal(metrics.roc_auc, 1);
  assert.equal(averagePrecision(y, [0.9, 0.8, 0.1, 0.05]), 1);
  assert.equal(rocAuc([1, 0], [0.5, 0.5]), 0.5);
});

test("linear: multiclass softmax learns three toy classes and reports metrics", () => {
  const X = [[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9], [1, 1], [0.9, 0.8]].map((row) => Float64Array.from(row));
  const y = [0, 0, 1, 1, 2, 2];
  const model = trainMulticlassLogReg(X, y, ["a", "b", "c"], { l2: 0.001, iterations: 500, lr: 0.05 });
  const predicted = X.map((x) => predictMulticlass(model, x).indexOf(Math.max(...predictMulticlass(model, x))));
  assert.deepEqual(predicted, y);
  const metrics = multiclassMetrics(y, predicted, 3);
  assert.equal(metrics.accuracy, 1);
  assert.equal(metrics.macro_f1, 1);
});

test("cv: stratified folds cover every row exactly once per repeat", () => {
  const labels = [1, 0, 0, 1, 0, 0, 0, 1, 0, 0];
  const folds = stratifiedFolds(labels, 5, 42);
  const flat = folds.flat().sort((a, b) => a - b);
  assert.deepEqual(flat, labels.map((_, index) => index));
  const positiveFolds = folds.map((fold) => fold.filter((index) => labels[index] === 1).length);
  assert.ok(Math.max(...positiveFolds) - Math.min(...positiveFolds) <= 1);
});

test("screen: trained artifact yields deterministic decisions with honest shape", () => {
  const model = loadModel();
  assert.equal(model.meta.training_rows, 90);
  const grievance = screenText(model, "ল্যাবের কম্পিউটারগুলো কাজ করছে না, ক্লাসের সময় ল্যাব খোলা থাকে না");
  assert.ok(["likely_grievance", "uncertain", "likely_not_grievance"].includes(grievance.screening));
  assert.equal(grievance.screening, "likely_grievance");
  assert.ok(grievance.grievance_score >= model.thresholds.likely);
  assert.equal(grievance.category.status, "experimental_low_data");
  assert.ok(Array.isArray(grievance.signals));
  const congrats = screenText(model, "Heartiest congratulations to the new chairman!");
  assert.equal(congrats.screening, "likely_not_grievance");
  assert.equal(congrats.category, null);
  assert.deepEqual(screenText(model, "ফি পেমেন্ট কাজ করছে না"), screenText(model, "ফি পেমেন্ট কাজ করছে না"));
  assert.throws(() => screenText(model, "   See less https://example.test "), /empty/i);
  assert.throws(() => screenText(model, 42), /string/i);
});

test("server: /health and /screen respond with JSON and validate input", async () => {
  const model = loadModel();
  const server = createScreenServer(model);
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  try {
    const health = await (await fetch(`http://127.0.0.1:${port}/health`)).json();
    assert.equal(health.status, "ok");
    assert.equal(health.labels.startsWith("agent_review_v1"), true);
    const response = await fetch(`http://127.0.0.1:${port}/screen`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: "অফিসে গিয়ে কোনো সাড়া পাচ্ছি না, সার্টিফিকেট এখনো পাইনি" }) });
    const body = await response.json();
    assert.equal(response.status, 200);
    assert.ok(typeof body.grievance_score === "number");
    assert.ok(["likely_grievance", "uncertain", "likely_not_grievance"].includes(body.screening));
    const bad = await fetch(`http://127.0.0.1:${port}/screen`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: 42 }) });
    assert.equal(bad.status, 400);
    const missing = await fetch(`http://127.0.0.1:${port}/nope`);
    assert.equal(missing.status, 404);
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
});
