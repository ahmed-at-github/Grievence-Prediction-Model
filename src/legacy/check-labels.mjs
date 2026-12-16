import { loadDataset, datasetSummary, CATEGORIES } from "./dataset.mjs";

const rows = loadDataset();
const summary = datasetSummary(rows);
console.log(JSON.stringify({ ...summary, allowed_categories: CATEGORIES, review_rows: rows.filter((row) => row.needs_review).map((row) => ({ index: row.index, id: row.id.slice(0, 8), is_problem: row.is_problem, category: row.category, note: row.note })) }, null, 2));
