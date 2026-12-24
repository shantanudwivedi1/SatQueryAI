# Frontend User Experience

> **Design document.** Built: login, three modes (one image, two dates, optical + radar), validation messages, result
> with maps in tabs, caveats and trace. **Not built:** chat history, zoom viewer, swipe view, live steps, example gallery,
> downloads. What exists is described in the M4, M5.3 and M7.3 reports.

Stack: React + TypeScript + Vite + Tailwind CSS + shadcn/ui.

**MVP (revision 2):** one plain canvas/zoom viewer for all inputs. When a CRS
exists, coordinates and footprint are shown as text. The map view (MapLibre GL)
is deferred. Grounding overlays are deferred along with grounding.

Deferred map: **MapLibre GL** (BSD-3) for georeferenced inputs. The backend renders display PNGs and
overlays, so the browser never has to decode GeoTIFF.

## 1. Layout (single page, three columns on desktop)

```
┌───────────────┬──────────────────────────────────┬────────────────────┐
│ INPUTS        │ VIEWER                           │ ASSISTANT          │
│ Mode (auto):  │ ┌──────────────────────────────┐ │ chat messages      │
│ • Single      │ │ image / map                  │ │ answer + caveats   │
│ • Bi-temporal │ │ + overlay toggles            │ │ evidence chips     │
│ • Optical+SAR │ │ (boxes, mask, change map)    │ │ (click → highlights│
│ File slots    │ └──────────────────────────────┘ │  in viewer)        │
│ Validation    │ Swipe / side-by-side / blink for │                    │
│ badges ✓ ⚠ ✗  │ pairs · band composite picker   │ query box          │
├───────────────┴──────────────────────────────────┴────────────────────┤
│ EXECUTION TRACE  ▸ validate ✓ 40ms ▸ interpret (rules, 0.91) ▸ plan  │
│ ▸ change_detect ✓ 410ms ▸ vlm_vqa ✓ 2.1s ▸ integrate ✓ (1 caveat)    │
│ click a step → its inputs/outputs/model version/reason               │
└───────────────────────────────────────────────────────────────────────┘
```

## 2. Key flows

1. **Upload** → file slots fill → validation badges appear at once with plain-language
   messages ("These two images overlap by 34 %; only the overlap will be analysed").
2. **Mode** is detected from the inputs and can be changed by the user.
3. **Ask** → while the request runs, trace steps appear as they complete.
4. **Answer** → text + evidence chips. Clicking a chip shows the matching overlay.
5. **Inspect** → expand any trace step; download the trace JSON and evidence (PNG/GeoJSON).
6. **Example gallery** → preloaded real benchmark samples, so a demo works without hunting for data.

## 3. Honesty in the UI
- Each answer shows which models produced it and whether each one was adapted.
- Mock responses show a red **MOCK** badge.
- Caveats (e.g. "SAR rendered as RGB for the VLM; the VLM was not trained on SAR") are shown, not hidden.

## 4. Implementation order
M4: upload + validation + viewer + chat + trace (against the real backend with
light models). Later milestones add overlays for each evidence type.
