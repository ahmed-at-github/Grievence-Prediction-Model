const BENGALI_DIGITS = "০১২৩৪৫৬৭৮৯";

/**
 * Normalize noisy social-post text while keeping Bengali, Arabic and Latin scripts.
 * Handles the artifacts present in the scrape: "See less", redacted links, zero-width joiners.
 */
export function normalizeText(input) {
  let text = String(input ?? "");
  text = text.normalize("NFKC");
  text = text.replace(/\bSee less\b/gi, " ");
  text = text.replace(/https?:\/\/\S+|www\.\S+/gi, " ");
  text = text.replace(/\[redacted\]/gi, " ");
  text = text.replace(/[\u200B-\u200F\u202A-\u202E\u2060\uFEFF]/g, "");
  text = text.replace(/[\u064B-\u0652\u0670]/g, ""); // Arabic diacritics
  text = text.replace(/[০-৯]/g, (digit) =>
    String(BENGALI_DIGITS.indexOf(digit)),
  );
  text = text.toLowerCase();
  text = text.replace(/\s+/g, " ").trim();
  return text;
}

/**
 * Word tokens in any script. \p{M} keeps combining marks (Bengali vowel signs, hasanta, Arabic harakat)
 * attached to their word, so "ল্যাবের" stays one token instead of splitting at every vowel sign.
 */
export function tokenize(normalizedText) {
  return normalizedText.match(/[\p{L}\p{N}\p{M}]+/gu) ?? [];
}

/** Unigram and bigram count map for word tokens. */
export function wordFeatures(tokens) {
  const features = new Map();
  for (const token of tokens) {
    if (token.length > 1)
      features.set(`w:${token}`, (features.get(`w:${token}`) ?? 0) + 1);
  }
  for (let i = 0; i < tokens.length - 1; i += 1) {
    const key = `b:${tokens[i]}_${tokens[i + 1]}`;
    features.set(key, (features.get(key) ?? 0) + 1);
  }
  return features;
}

/** Character n-grams inside word boundaries (2-5). Used only by comparison experiments. */
export function charFeatures(tokens, minN = 2, maxN = 5) {
  const features = new Map();
  for (const token of tokens) {
    if (token.length < 2) continue;
    const padded = ` ${token} `;
    for (let n = minN; n <= maxN; n += 1) {
      if (padded.length < n) continue;
      for (let i = 0; i + n <= padded.length; i += 1) {
        const gram = padded.slice(i, i + n);
        if (gram.startsWith(" ") && gram.length === 2) continue;
        const key = `c:${gram}`;
        features.set(key, (features.get(key) ?? 0) + 1);
      }
    }
  }
  return features;
}

/**
 * Extract feature counts. mode: "word" (production model: unigrams + bigrams) or
 * "word+char" (comparison configuration used in evaluation).
 */
export function extractFeatures(text, mode = "word") {
  const normalized = normalizeText(text);
  const tokens = tokenize(normalized);
  const counts = wordFeatures(tokens);
  if (mode === "word+char") {
    for (const [key, value] of charFeatures(tokens))
      counts.set(key, (counts.get(key) ?? 0) + value);
  }
  return { normalized, tokens, counts };
}

/** Human-readable feature label for explanations. */
export function featureLabel(feature) {
  if (feature.startsWith("w:")) return feature.slice(2);
  if (feature.startsWith("b:")) return feature.slice(2).replaceAll("_", " ");
  if (feature.startsWith("c:")) return feature.slice(2).trim();
  return feature;
}

/** Top positive-weight features present in a sparse vector, for lightweight explanations. */
export function explainContributions(
  weights,
  vocabulary,
  sparseVector,
  limit = 5,
) {
  const features = [...vocabulary.keys()];
  const contributions = [];
  for (const [index, value] of sparseVector) {
    const weight = weights[index] ?? 0;
    if (weight <= 0.5) continue;
    contributions.push({
      label: featureLabel(features[index]),
      contribution: weight * value,
    });
  }
  contributions.sort((a, b) => b.contribution - a.contribution);
  return contributions.slice(0, limit).map((item) => item.label);
}
