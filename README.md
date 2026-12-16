# CampusCare grievance pipeline (provisional)

This standalone Node.js project first predicts whether a post is a grievance. Only posts predicted as grievances receive multi-label category suggestions. Source labels have not been independently human-reviewed, so all results require review before any case routing.

The active dataset is `data/source/candidates.jsonl`: 306 rows, including 82 grievances and 224 non-grievances. The category model trains on the 82 grievance rows. IT Division has one labeled example and is listed for manual review rather than auto-suggested.

## Run

Requires Node.js 22 or later. The active pipeline uses Node.js built-ins; the optional Hugging Face dependency belongs to archived comparison experiments.

```bash
npm run label:check
npm run eval
npm run train
npm test
npm run predict -- "The buses are late and students miss class" --pretty
npm run serve
```

`npm run eval` writes `artifacts/pipeline-evaluation.json`. `npm run train` evaluates again, selects the final screening configuration, and writes `artifacts/pipeline-model.json`. Training compares word and word-plus-character TF-IDF logistic models, with and without class weighting. Grouped cross-validation keeps posts connected by ID or content hash in the same fold.

The local API binds to `127.0.0.1:8787` by default; set `SCREENER_HOST` or `SCREENER_PORT` to change it. `POST /predict` accepts `{"text":"..."}` and returns the binary decision, score, and category suggestions if positive. `GET /health` reports the model version, source hash, and category taxonomy. The service has no authentication or rate limiting and is intended for local use.

See [WORKFLOW.md](WORKFLOW.md) for dataset rules, preprocessing, model selection, evaluation, and response details. See [MODEL_CARD.md](MODEL_CARD.md) for limits. `README_LEGACY.md` and `MODEL_CARD_LEGACY.md` describe the older 90-post binary experiment. Earlier `category-model.json` and `category-evaluation.json` artifacts are also historical; the active CLI and API load only `pipeline-model.json`.
