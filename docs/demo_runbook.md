# Local demo runbook

A repeatable walkthrough of the M0–M7 prototype, including a fallback if the local vision-language model is unavailable. This guide is for demonstrating the existing system; it does not introduce a newly trained model or new benchmark results.

## Before the demo

1. Start Ollama and check `ollama list` for `qwen3-vl:2b`. Pull it in advance if missing (approximately 1.9 GB).
2. From the repository root, start the backend in one terminal:

   ```bash
   cd backend && uv run uvicorn satquery.main:app --port 8000
   ```

3. In a second terminal, from the repository root, start the frontend:

   ```bash
   cd frontend && npm run dev
   ```

4. Check `curl -fsS http://127.0.0.1:8000/api/health` and open `http://localhost:5173`. Sign in to a local account.
5. Download sample images in advance if needed, using the instructions in the [README](../README.md#get-sample-images). Keep data, local accounts and private academic documents off GitHub.

## Suggested walkthrough

Use the recorded Hyderabad sample filenames below (the sample-fetch script may select different dates on later runs). The files are under `data/samples/m1/`.

| Step | Upload mode and input | Example query | Evidence to show |
| --- | --- | --- | --- |
| 1 | One image: `s2_hyd_lake_2025-12-13.tif` | Is there a large water body in this image? | Language-model answer and execution trace; distinguish description from measurement. |
| 2 | Two dates: `s2_periurban_2019-03-30.tif` and `s2_periurban_2025-12-28.tif` | How much changed? | Change map, measured percentage, area and seasonal warning. |
| 3 | Optical + radar: `s2_hyd_lake_2025-12-13.tif` and `s1_hyd_lake_2026-01-11.tif` | Is there water? | Optical and radar water maps, agreement map, area estimates and sensor limitations. |
| 4 | Same optical + radar pair | Is the area flooded? | Show the refusal/rephrase response: one date cannot establish flooding. |

For step 3, the [recorded real-pair results](milestones/M7.4_report.md#4-second-real-pair-brahmaputra-assam-2016-08-12) report water agreement (IoU) of 0.917 in Hyderabad and 0.683 in Assam. These are agreement between sensor-derived maps, not ground-truth accuracy. The radar vegetation map remains experimental.

## If something goes wrong

- **Model unavailable:** confirm Ollama is running. If necessary, continue with the deterministic two-date measurement and optical + radar comparison; these do not require the model.
- **Upload rejected:** check that files are valid GeoTIFFs, the pair overlaps, and the input mode matches the sensor types. For optical + radar, use the named optical bands and calibrated VV (optionally VH) radar data. See the [sample input guidance](../README.md#get-sample-images).
- **Frontend cannot reach backend:** check the health endpoint and confirm ports. If another app uses port 8000, follow the alternative-port instructions in the [setup guide](../README.md#set-it-up).
- **Unexpected numbers:** check dates, alignment and warnings. Do not interpret seasonal changes as construction or single-date water as flooding.

## Explain the design

The rule-based interpreter selects a route, input validation checks the data, and the registry chooses an appropriate tool. The measuring tools produce maps and numeric evidence; Qwen3-VL provides visual descriptions. The system reports its chosen path and avoids silent fallback. M8 (learned remote-sensing classification) is still planned. See the [architecture](01_architecture.md) and [evaluation report](../results/EVALUATION_REPORT.md) for details.
