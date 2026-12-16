import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { ROOT } from "../paths.mjs";

export const CATEGORY_SOURCE = resolve(ROOT, "data/source/candidates.jsonl");

export function categoryNames(value) {
  const values = Array.isArray(value) ? value : [value];
  return [...new Set(values.filter((item) => typeof item === "string" && item.trim()).map((item) => item.trim()))];
}

export function parseDataset(source) {
  const rows = source.split(/\r?\n/).filter((line) => line.trim()).map((line, index) => {
    let raw;
    try { raw = JSON.parse(line); } catch (error) { throw new Error(`Invalid JSON at source row ${index + 1}`, { cause: error }); }
    const rowNumber = index + 1;
    if (typeof raw.id !== "string" || !raw.id.trim()) throw new Error(`Missing id at source row ${rowNumber}`);
    if (typeof raw.content_hash !== "string" || !raw.content_hash.trim()) throw new Error(`Missing content_hash at source row ${rowNumber}`);
    if (typeof raw.text !== "string" || !raw.text.trim()) throw new Error(`Missing text at source row ${rowNumber}`);
    if (raw.is_problem !== 0 && raw.is_problem !== 1) throw new Error(`is_problem must be 0 or 1 at source row ${rowNumber}`);
    if (!Array.isArray(raw.categories) && typeof raw.categories !== "string") throw new Error(`Invalid categories at source row ${rowNumber}`);
    const categories = categoryNames(raw.categories);
    if (raw.is_problem === 1 && !categories.length) throw new Error(`Grievance has no category at source row ${rowNumber}`);
    if (raw.is_problem === 0 && categories.length) throw new Error(`Non-grievance has categories at source row ${rowNumber}`);
    return { source_row: rowNumber, id: raw.id.trim(), content_hash: raw.content_hash.trim(), text: raw.text,
      is_problem: raw.is_problem, categories, screening_status: raw.screening_status ?? null,
      label_source: raw.label_source ?? null, mode: raw.mode ?? null };
  });
  if (!rows.length) throw new Error("No candidate rows");
  if (!rows.some((row) => row.is_problem === 1) || !rows.some((row) => row.is_problem === 0)) throw new Error("Binary training requires both classes");
  for (const field of ["id", "content_hash"]) {
    const first = new Map();
    for (const row of rows) {
      const prior = first.get(row[field]);
      if (prior && (prior.is_problem !== row.is_problem ||
        JSON.stringify(prior.categories.slice().sort()) !== JSON.stringify(row.categories.slice().sort()))) {
        throw new Error(`Conflicting labels for duplicate ${field} at source rows ${prior.source_row} and ${row.source_row}`);
      }
      if (!prior) first.set(row[field], row);
    }
  }
  const positives = rows.filter((row) => row.is_problem === 1);
  return { rows, positives, classes: [...new Set(positives.flatMap((row) => row.categories))].sort(),
    source_sha256: createHash("sha256").update(source).digest("hex") };
}

export function loadDataset(path = CATEGORY_SOURCE) {
  return parseDataset(readFileSync(path, "utf8"));
}
