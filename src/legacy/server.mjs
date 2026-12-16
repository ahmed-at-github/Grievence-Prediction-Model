import http from "node:http";
import { pathToFileURL } from "node:url";
import { loadModel, screenText, DEFAULT_MODEL_PATH, MAX_TEXT_LENGTH } from "./screen.mjs";

const MAX_BODY_BYTES = 64 * 1024;

function json(response, status, body) {
  const payload = JSON.stringify(body);
  response.writeHead(status, { "Content-Type": "application/json; charset=utf-8", "Content-Length": Buffer.byteLength(payload), "Cache-Control": "no-store" });
  response.end(payload);
}

/** Minimal JSON API: GET /health, POST /screen { text }. Screening aid only; no data is stored. */
export function createScreenServer(model) {
  return http.createServer((request, response) => {
    const url = new URL(request.url ?? "/", "http://localhost");
    if (request.method === "GET" && url.pathname === "/health") {
      json(response, 200, { status: "ok", model: model.meta.name, version: model.meta.version, labels: model.meta.labels });
      return;
    }
    if (request.method === "POST" && url.pathname === "/screen") {
      let size = 0;
      const chunks = [];
      request.on("data", (chunk) => {
        size += chunk.length;
        if (size > MAX_BODY_BYTES) { json(response, 413, { error: { code: "PAYLOAD_TOO_LARGE", message: "Request body is too large" } }); request.destroy(); return; }
        chunks.push(chunk);
      });
      request.on("end", () => {
        if (size > MAX_BODY_BYTES) return;
        let body;
        try { body = JSON.parse(Buffer.concat(chunks).toString("utf8")); } catch { json(response, 400, { error: { code: "INVALID_JSON", message: "Send a JSON object with a text field" } }); return; }
        if (!body || typeof body.text !== "string" || body.text.length > MAX_TEXT_LENGTH) { json(response, 400, { error: { code: "INVALID_TEXT", message: `text must be a string of 1 to ${MAX_TEXT_LENGTH} characters` } }); return; }
        try { json(response, 200, screenText(model, body.text)); } catch (error) { json(response, 422, { error: { code: "UNSCREENABLE_TEXT", message: error instanceof Error ? error.message : "Text could not be screened" } }); }
      });
      return;
    }
    json(response, 404, { error: { code: "NOT_FOUND", message: "Route not found" } });
  });
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const port = Number(process.env.SCREENER_PORT ?? 8787);
  const host = process.env.SCREENER_HOST ?? "127.0.0.1";
  const model = loadModel(process.env.SCREENER_MODEL_PATH ?? DEFAULT_MODEL_PATH);
  const server = createScreenServer(model);
  server.listen(port, host, () => console.log(`grievance-screener listening on http://${host}:${port} (model ${model.meta.version}, labels ${model.meta.labels})`));
  const shutdown = () => server.close(() => process.exit(0));
  process.on("SIGINT", shutdown);
  process.on("SIGTERM", shutdown);
}
