import { dot } from "../linear.mjs";

/** Cosine k-nearest-neighbour over embeddings (k=5 by default, similarity-weighted vote). */
export function fitKnn(rows, embeddings, k = 5) {
  return { k, items: rows.map((row) => ({ id: row.id, is_problem: row.is_problem, category: row.category, vector: Float64Array.from(embeddings.get(row.id)) })) };
}

export function predictKnnBinary(model, vector) {
  const neighbours = model.items
    .map((item) => ({ item, similarity: dot(item.vector, vector) }))
    .sort((a, b) => b.similarity - a.similarity)
    .slice(0, model.k);
  const weightSum = neighbours.reduce((sum, { similarity }) => sum + Math.max(0, similarity), 0);
  if (weightSum <= 0) return neighbours.filter(({ item }) => item.is_problem).length / Math.max(1, neighbours.length);
  return neighbours.reduce((sum, { item, similarity }) => sum + Math.max(0, similarity) * (item.is_problem ? 1 : 0), 0) / weightSum;
}

export function blendProbabilities(primary, secondary, primaryWeight = 0.8) {
  return primaryWeight * primary + (1 - primaryWeight) * secondary;
}
