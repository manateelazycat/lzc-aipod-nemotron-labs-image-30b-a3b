# Nemotron-Labs-Image-30B-A3B API Contract

- **Inference Engine**: vLLM (`NemotronHForCausalLM`) + `Nemotron-Labs-Image-Tokenizer` (`l24sq_vit`)
- **Default Port**: `18490` (`AIPOD_METRICS_PORT=18490`)
- **Public Model ID**: `Nemotron-Labs-Image-30B-A3B`

## Endpoints

1. `GET /health` & `GET /ready`
   - Returns HTTP 200 `{"status": "ok", "model": "Nemotron-Labs-Image-30B-A3B"}` only after both the vLLM generator and `l24sq_vit` decoder are loaded.
   - Returns HTTP 503 while loading.

2. `GET /v1/models`
   - Returns HTTP 200 OpenAI model list containing `id: "Nemotron-Labs-Image-30B-A3B"`.

3. `POST /v1/images/generations`
   - Request JSON: `{"model": "Nemotron-Labs-Image-30B-A3B", "prompt": "...", "size": "1024x1024", "seed": 42, "response_format": "b64_json"}`
   - Supports resolutions with width/height multiples of 16 between 64 and 2048 (recommended: `1024x1024`, `1184x880`, `1248x832`, `880x1184`).
   - Serial execution (`429` if busy, `400` on invalid input, `503` if not ready, `500` on runtime error).
   - Response JSON: `{"created": <unix_ts>, "data": [{"b64_json": "<png_base64>"}], "timings": {...}}`.

4. `GET /metrics`
   - Prometheus text (`text/plain; version=0.0.4`), zero GPU sync:
     - `aipod:requests_total`: monotonic integer count of successful `/v1/images/generations` requests.
     - `aipod:work_total`: monotonic integer count of generated images (`unit: images`).
