import { extractFeatures } from "./text.mjs";

/**
 * Sparse TF-IDF vectorizer.
 * mode "word": word unigrams + bigrams (the production configuration).
 * mode "word+char": adds character 2-5 grams for the comparison experiments.
 */
export function fitTfidf(texts, { minDf = 2, maxFeatures = 20000, mode = "word" } = {}) {
  const docFreq = new Map();
  const docCount = texts.length;
  const perDoc = texts.map((text) => extractFeatures(text, mode).counts);
  for (const counts of perDoc) {
    for (const feature of counts.keys()) docFreq.set(feature, (docFreq.get(feature) ?? 0) + 1);
  }
  const kept = [...docFreq.entries()]
    .filter(([, df]) => df >= minDf && df < docCount)
    .sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1))
    .slice(0, maxFeatures)
    .map(([feature]) => feature);
  kept.sort((a, b) => (a < b ? -1 : 1));
  const vocabulary = new Map(kept.map((feature, index) => [feature, index]));
  const idf = kept.map((feature) => Math.log((1 + docCount) / (1 + docFreq.get(feature))) + 1);
  return { kind: "tfidf", mode, minDf, maxFeatures, vocabulary, idf, docCount };
}

export function vectorize(tfidf, text) {
  const { counts } = extractFeatures(text, tfidf.mode);
  const entries = [];
  let norm = 0;
  for (const [feature, count] of counts) {
    const index = tfidf.vocabulary.get(feature);
    if (index === undefined) continue;
    // Sublinear term frequency damps long posts and repeated slogans.
    const value = (1 + Math.log(count)) * tfidf.idf[index];
    entries.push([index, value]);
    norm += value * value;
  }
  if (norm === 0) return [];
  const inv = 1 / Math.sqrt(norm);
  entries.sort((a, b) => a[0] - b[0]);
  return entries.map(([index, value]) => [index, value * inv]);
}

export function serializeTfidf(tfidf) {
  return {
    kind: tfidf.kind,
    mode: tfidf.mode,
    minDf: tfidf.minDf,
    maxFeatures: tfidf.maxFeatures,
    docCount: tfidf.docCount,
    features: [...tfidf.vocabulary.keys()],
    idf: tfidf.idf.map((value) => Number(value.toFixed(6))),
  };
}

export function deserializeTfidf(payload) {
  if (payload?.kind !== "tfidf") throw new Error("Unsupported vectorizer payload");
  const vocabulary = new Map(payload.features.map((feature, index) => [feature, index]));
  return { kind: payload.kind, mode: payload.mode, minDf: payload.minDf, maxFeatures: payload.maxFeatures, docCount: payload.docCount, vocabulary, idf: payload.idf };
}
