import http from "node:http";
import { predictPipeline } from "./model.mjs";

const MAX_BODY_BYTES = 64 * 1024;

function send(response, status, body) {
  const payload = JSON.stringify(body);
  response.writeHead(status, { "Content-Type": "application/json; charset=utf-8", "Content-Length": Buffer.byteLength(payload), "Cache-Control": "no-store" });
  response.end(payload);
}

export function createPipelineServer(model) {
  return http.createServer((request, response) => {
    const url = new URL(request.url ?? "/", "http://localhost");
    if (request.method === "GET" && url.pathname === "/health") {
      send(response, 200, { status: "ok", model: model.meta.name, version: model.meta.version,
        source_sha256: model.meta.source_sha256, categories: model.classes,
        manual_review_categories: model.manualReviewClasses, binary_screener_trained: true });
      return;
    }
    if (request.method !== "POST" || url.pathname !== "/predict") {
      send(response, 404, { error: { code: "NOT_FOUND", message: "Route not found" } });
      return;
    }
    let size = 0;
    const chunks = [];
    request.on("data", (chunk) => {
      size += chunk.length;
      if (size > MAX_BODY_BYTES) {
        if (!response.headersSent) send(response, 413, { error: { code: "PAYLOAD_TOO_LARGE", message: "Request body is too large" } });
        return;
      }
      chunks.push(chunk);
    });
    request.on("end", () => {
      if (size > MAX_BODY_BYTES) return;
      let body;
      try { body = JSON.parse(Buffer.concat(chunks).toString("utf8")); } catch {
        send(response, 400, { error: { code: "INVALID_JSON", message: "Send a JSON object with a text field" } });
        return;
      }
      try { send(response, 200, predictPipeline(model, body?.text)); } catch (error) {
        send(response, 400, { error: { code: "INVALID_TEXT", message: error instanceof Error ? error.message : "Invalid text" } });
      }
    });
  });
}
