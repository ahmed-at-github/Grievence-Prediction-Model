import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { ROOT } from "../paths.mjs";
import { sha256 } from "./dataset.mjs";

export const EMBEDDING_MODEL = process.env.SCREENER_EMBEDDING_MODEL ?? "Xenova/paraphrase-multilingual-MiniLM-L12-v2";
export const EMBEDDING_REVISION = "main";
const cacheDir = process.env.SCREENER_CACHE_DIR ? resolve(process.env.SCREENER_CACHE_DIR) : resolve(ROOT, ".cache");
const vectorsDir = resolve(ROOT, "artifacts/embeddings");
export const EMBEDDING_CACHE_FILE = resolve(vectorsDir, `${EMBEDDING_MODEL.replaceAll("/", "__")}.json`);

let extractorPromise;

async function getExtractor() {
  if (!extractorPromise) {
    extractorPromise = (async () => {
      const { pipeline, env } = await import("@huggingface/transformers");
      env.cacheDir = cacheDir;
      env.allowLocalModels = false;
      return pipeline("feature-extraction", EMBEDDING_MODEL, { dtype: "q8" });
    })();
  }
  return extractorPromise;
}

/** Mean-pooled, L2-normalized sentence embeddings. Identical inputs share a disk cache keyed by content hash. */
export async function embedTexts(texts, { cacheFile = true } = {}) {
  const hash = sha256(JSON.stringify({ model: EMBEDDING_MODEL, texts }));
  if (cacheFile && existsSync(EMBEDDING_CACHE_FILE)) {
    try {
      const cached = JSON.parse(readFileSync(EMBEDDING_CACHE_FILE, "utf8"));
      if (cached.model === EMBEDDING_MODEL && cached.hash === hash) return cached.vectors;
    } catch { /* rebuild cache below */ }
  }
  const extractor = await getExtractor();
  const output = await extractor(texts, { pooling: "mean", normalize: true });
  const [count, dim] = output.dims;
  const vectors = [];
  for (let i = 0; i < count; i += 1) {
    vectors.push(Array.from(output.data.slice(i * dim, (i + 1) * dim), (value) => Number(Number(value).toFixed(6))));
  }
  if (cacheFile) {
    mkdirSync(vectorsDir, { recursive: true });
    writeFileSync(EMBEDDING_CACHE_FILE, JSON.stringify({ model: EMBEDDING_MODEL, hash, dim, vectors }));
  }
  return vectors;
}
