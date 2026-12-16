import { loadPipeline } from "../src/pipeline/model.mjs";

let model;

export default function handler(request, response) {
  response.setHeader("Cache-Control", "no-store");

  if (request.method !== "GET") {
    return response.status(405).json({ error: { code: "METHOD_NOT_ALLOWED", message: "Use GET" } });
  }

  model ??= loadPipeline();
  return response.status(200).json({
    status: "ok",
    model: model.meta.name,
    version: model.meta.version,
    source_sha256: model.meta.source_sha256,
    categories: model.classes,
    manual_review_categories: model.manualReviewClasses,
    binary_screener_trained: true,
  });
}
