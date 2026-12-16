#!/usr/bin/env node
import { readFileSync } from "node:fs";
import { loadPipeline, predictPipeline } from "../src/pipeline/model.mjs";

const args = process.argv.slice(2);
const pretty = args.includes("--pretty");
const stdin = args.includes("--stdin");
const text = stdin ? readFileSync(0, "utf8") : args.filter((arg) => arg !== "--pretty").join(" ");
if (!text.trim()) {
  console.error('Usage: npm run predict -- "post text" [--pretty]');
  console.error('   or: npm run predict -- --stdin [--pretty]');
  process.exit(2);
}
const model = loadPipeline();
const result = predictPipeline(model, text);
process.stdout.write(JSON.stringify({ ...result, model: { name: model.meta.name, version: model.meta.version,
  source_sha256: model.meta.source_sha256 } }, null, pretty ? 2 : 0) + "\n");
