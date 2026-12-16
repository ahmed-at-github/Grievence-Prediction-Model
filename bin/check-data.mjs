import { duplicateGroups } from "../src/evaluation/splits.mjs";
import { loadDataset } from "../src/category/data.mjs";

const { rows, positives, classes, source_sha256 } = loadDataset();
const counts = (field) => Object.fromEntries([...new Set(rows.map((row) => row[field]))].map((value) =>
  [String(value), rows.filter((row) => row[field] === value).length]));
const groups = duplicateGroups(rows);
console.log(JSON.stringify({ rows: rows.length, unique_ids: new Set(rows.map((row) => row.id)).size,
  unique_content_hashes: new Set(rows.map((row) => row.content_hash)).size,
  independent_groups: groups.length, duplicate_groups: groups.filter((group) => group.length > 1).length,
  positives: positives.length, negatives: rows.length - positives.length,
  category_support: Object.fromEntries(classes.map((name) => [name, positives.filter((row) => row.categories.includes(name)).length])),
  screening_status: counts("screening_status"), label_source: counts("label_source"), mode: counts("mode"),
  source_sha256 }, null, 2));
