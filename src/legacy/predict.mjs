#!/usr/bin/env node
import { readFileSync } from "node:fs";
import { loadModel, screenText, DEFAULT_MODEL_PATH } from "./screen.mjs";

const USAGE = `Usage:
  node src/legacy/predict.mjs "text to screen" [--pretty]
  node src/legacy/predict.mjs --jsonl path/to/input.jsonl [--pretty]
  node src/legacy/predict.mjs --stdin [--pretty]
Options:
  --model <path>            Model artifact (default: ${DEFAULT_MODEL_PATH})
  --review-threshold <n>    Override the review threshold (default from artifact)
  --likely-threshold <n>    Override the likely-grievance threshold
  --pretty                  Indent JSON output`;

function parseArgs(argv) {
  const options = { pretty: false, jsonl: null, stdin: false, model: DEFAULT_MODEL_PATH, reviewThreshold: undefined, likelyThreshold: undefined, textParts: [] };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--pretty") options.pretty = true;
    else if (arg === "--stdin") options.stdin = true;
    else if (arg === "--help" || arg === "-h") { console.log(USAGE); process.exit(0); }
    else if (arg === "--jsonl") options.jsonl = argv[++i];
    else if (arg === "--model") options.model = argv[++i];
    else if (arg === "--review-threshold") options.reviewThreshold = Number(argv[++i]);
    else if (arg === "--likely-threshold") options.likelyThreshold = Number(argv[++i]);
    else if (arg.startsWith("--")) { console.error(`Unknown option: ${arg}\n${USAGE}`); process.exit(2); }
    else options.textParts.push(arg);
  }
  if (options.reviewThreshold !== undefined && !Number.isFinite(options.reviewThreshold)) { console.error("Invalid --review-threshold"); process.exit(2); }
  if (options.likelyThreshold !== undefined && !Number.isFinite(options.likelyThreshold)) { console.error("Invalid --likely-threshold"); process.exit(2); }
  return options;
}

const options = parseArgs(process.argv.slice(2));
const model = loadModel(options.model);
const screenOptions = { reviewThreshold: options.reviewThreshold, likelyThreshold: options.likelyThreshold };
const format = (value) => JSON.stringify(value, null, options.pretty ? 2 : 0);

if (options.jsonl) {
  const lines = readFileSync(options.jsonl, "utf8").split(/\r?\n/).filter((line) => line.trim().length > 0);
  lines.forEach((line, index) => {
    const input = JSON.parse(line);
    if (typeof input.text !== "string") throw new Error(`Line ${index + 1} has no text field`);
    const result = screenText(model, input.text, screenOptions);
    process.stdout.write(format({ index: input.id ?? index + 1, ...result }) + "\n");
  });
} else {
  const text = options.stdin ? readFileSync(0, "utf8") : options.textParts.join(" ");
  if (!text.trim()) { console.error(USAGE); process.exit(2); }
  process.stdout.write(format(screenText(model, text, screenOptions)) + "\n");
}
