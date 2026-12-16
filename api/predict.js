import { loadPipeline, predictPipeline } from "../src/pipeline/model.mjs";

const MAX_BODY_BYTES = 64 * 1024;
let model;

function parseBody(body) {
  if (typeof body === "string") return JSON.parse(body);
  if (body && typeof body === "object" && !Array.isArray(body)) return body;
  throw new Error("Send a JSON object with a text field");
}

export default function handler(request, response) {
  response.setHeader("Cache-Control", "no-store");

  if (request.method !== "POST") {
    return response.status(405).json({ error: { code: "METHOD_NOT_ALLOWED", message: "Use POST" } });
  }

  let body;
  try {
    body = parseBody(request.body);
  } catch {
    return response.status(400).json({ error: { code: "INVALID_JSON", message: "Send a JSON object with a text field" } });
  }

  const contentLength = Number(request.headers["content-length"] ?? 0);
  const parsedLength = Buffer.byteLength(JSON.stringify(body));
  if (contentLength > MAX_BODY_BYTES || parsedLength > MAX_BODY_BYTES) {
    return response.status(413).json({ error: { code: "PAYLOAD_TOO_LARGE", message: "Request body is too large" } });
  }

  model ??= loadPipeline();
  try {
    return response.status(200).json(predictPipeline(model, body.text));
  } catch (error) {
    return response.status(400).json({
      error: { code: "INVALID_TEXT", message: error instanceof Error ? error.message : "Invalid text" },
    });
  }
}
