# M4 Report — Web UI connected to the orchestrator

Date: 2026-11-28 · Status: **implemented and checked in the browser against the real backend and model; not yet committed.**

## 1. What was built

| File | Purpose |
|---|---|
| `frontend/src/lib/api.ts` (new) | The only backend client: `getHealth`, `validateImage` (`POST /api/validate`), `analyzeImage` (`POST /api/analyze`). Types mirror the backend schemas. Errors become readable messages (network down, proxy 502–504, FastAPI 422 details, unreadable replies). `VITE_API_BASE` is optional; by default it uses the Vite proxy. |
| `frontend/src/vite-env.d.ts` (new) | Type for `VITE_API_BASE` |
| `frontend/src/components/HealthBadge.tsx` (new) | Backend status, checked on load and every 30 s (replaces the M0 health card) |
| `frontend/src/components/ImagePanel.tsx` (new) | File picker / drop zone; benchmark-mode and image-type options; the backend's validation result (modality, size, bands, pixel size, date, notes, errors) and the **backend-rendered preview** (browsers cannot display GeoTIFF) |
| `frontend/src/components/ResultPanel.tsx` (new) | Status (plain-language label per backend status; unknown statuses shown without crashing), answer or message, model (zero-shot / adapted, MOCK badge), caveats, and the trace: step timeline with timings, interpretation rule + matched words, image check, model candidates with reasons, model time and tokens |
| `frontend/src/App.tsx` (rewritten) | Layout and flow: choose image → automatic validation → question + task (auto / question / description) → Analyse (with a running seconds counter) → result; Reset; stale requests are cancelled |

No new dependencies. No backend, M0–M3 or evaluation files were changed. Validation, interpretation, routing and model choice stay entirely in the backend; the UI only blocks *Analyse* while the backend's own validation reports the image unusable.

**Not shown in the UI, by design:** model reasoning (never sent by the backend), the reasoning length, the prompt text, server paths (none exist in the reply) and the full validation JSON.

## 2. Checks performed

| Check | Result |
|---|---|
| `npm run build` (TypeScript type-check + production build) | passes |
| `npm run lint` (oxlint) | no findings in the M4 files. Two existing warnings remain in the shadcn-generated `ui/badge.tsx` and `ui/button.tsx` (unchanged since M0). |
| Backend tests | not re-run: no backend file changed |

**End-to-end in the browser** (real backend, real Qwen3-VL-2B, real Sentinel-1/2 files; the files were served from a temporary `frontend/public/__e2e_tmp/` folder, deleted afterwards, and loaded into the real file input):

| Case | Result in the UI |
|---|---|
| S2 GeoTIFF upload | "image ok", Multispectral, 509×508 px · 4 bands · uint16 · 10 m · 2025-12-13, true-colour preview |
| "Is there a large water body in this image?" | loading counter; **Answer: Yes** (model 12.1 s); model + zero-shot note; 2 caveats; 6 trace steps all ✓; rule `question_mark`; candidates (Qwen ✓, mock ✗ disabled); 1,103 / 44 tokens |
| Description (task "Describe the image", empty text) | real caption in 7.5 s |
| "What changed since 2019?" | "Not supported yet" + "planned for M5" |
| "roads" | "Please rephrase" + hint |
| S1 radar GeoTIFF | validates with preview; analysis → "Not supported yet … planned for M7" |
| PNG without benchmark mode | "image not usable" + error; Analyse disabled |
| Same PNG, benchmark mode ticked | "image ok" + note; analysis → **Yes** (7.8 s) |
| Corrupt `.tif` | "image not usable: could not be read"; Analyse disabled; no preview |
| Backend stopped during validation | "Cannot reach the backend (HTTP 502)…" (the first message was unclear and was fixed); badge "unreachable" |
| Backend stopped before Analyse | Result card: same message; button back to "Analyse" |
| Reset | file, preview, query and result cleared |
| Browser console | only the 502s from the deliberate backend-down tests; no JavaScript/React errors |

**Review fixes (after the run above):**
1. A validation reply that finished just as a newer file or option was chosen could still be applied. Replies from superseded requests are now ignored.
2. A request cancelled while its reply body was arriving was reported as an "unreadable reply" error; it is now treated as a cancellation. The same guard applies to analysis replies arriving after Reset.

Both were re-checked by type-check, build and lint, and the page loads cleanly; the browser scenarios were not repeated. The leftover test images that the earlier build had copied into the gitignored `frontend/dist/` were removed by rebuilding.

## 3. Limitations
- **Not built from the original M4 plan:** a zoom/pan image viewer and a chat history. The UI shows a static preview and one request/answer at a time. Follow-ups re-upload the image (the backend is stateless; ADR-018).
- No automated frontend tests (no test framework in the project, and none was added). Verification was by type-check, lint and the browser run above.
- The health badge refreshes every 30 s, so it can briefly show "ok" after the backend stops; request errors are still shown immediately.
- With the backend down, the Vite proxy takes a few seconds to answer 502.
- `VITE_API_BASE` pointing at another host would also need CORS on the backend (not configured; out of scope).
- Each upload is sent twice (once to validate, once to analyse). That's fine for small crops; large GeoTIFFs mean double the upload time.
