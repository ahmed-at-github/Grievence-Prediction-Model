import { rng, shuffle } from "../linear.mjs";

/** Keep rows connected by either ID or content hash in the same fold. */
export function duplicateGroups(rows) {
  const parent = rows.map((_, index) => index);
  const find = (index) => {
    while (parent[index] !== index) { parent[index] = parent[parent[index]]; index = parent[index]; }
    return index;
  };
  const join = (a, b) => { parent[find(a)] = find(b); };
  for (const field of ["id", "content_hash"]) {
    const seen = new Map();
    rows.forEach((row, index) => {
      if (seen.has(row[field])) join(index, seen.get(row[field]));
      else seen.set(row[field], index);
    });
  }
  const groups = new Map();
  rows.forEach((_, index) => {
    const key = find(index);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(index);
  });
  return [...groups.values()];
}

export function groupedStratifiedFolds(rows, count = 5, seed = 20261215) {
  if (count < 2) throw new Error("At least two folds are required");
  const groups = duplicateGroups(rows);
  const byLabel = [[], []];
  for (const group of groups) {
    const label = rows[group[0]].is_problem;
    if (!group.every((index) => rows[index].is_problem === label)) throw new Error("Duplicate group has conflicting binary labels");
    byLabel[label].push(group);
  }
  if (byLabel.some((groupsForLabel) => groupsForLabel.length < count)) throw new Error("Not enough independent groups of each class for requested folds");
  const folds = Array.from({ length: count }, () => []);
  const random = rng(seed);
  for (const labeledGroups of byLabel) {
    const ordered = shuffle(labeledGroups, random).sort((a, b) => b.length - a.length);
    ordered.forEach((group, position) => folds[position % count].push(...group));
  }
  return folds.map((fold) => fold.sort((a, b) => a - b));
}
