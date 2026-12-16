import { loadPipeline } from "../src/pipeline/model.mjs";
import { createPipelineServer } from "../src/pipeline/server.mjs";

const port = Number(process.env.SCREENER_PORT ?? 8787);
const host = process.env.SCREENER_HOST ?? "127.0.0.1";
const model = loadPipeline();
const server = createPipelineServer(model);
server.listen(port, host, () => console.log(`grievance pipeline listening on http://${host}:${port}`));
const shutdown = () => server.close(() => process.exit(0));
process.on("SIGINT", shutdown);
process.on("SIGTERM", shutdown);
