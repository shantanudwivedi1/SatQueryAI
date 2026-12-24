# Mandatory Compliance Checklist — PS 26167 (revision 2)

Source: the project brief. **The official PS 26167 text has still not been
checked** (see [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md) Q1).

All original requirements stay listed, including deferred ones.

**Status** (current, true today):
- ✅ **Implemented**: built, tested, evidence exists.
- 🟡 **Partial**: some of it is built, or it is built with a known limitation (stated).
- ❌ **Not implemented**.

**MVP target** = what this item should be once the MVP plan
([07_milestones.md](07_milestones.md)) is finished. Where the target is not ✅,
the gap is stated honestly.

> As of 2026-12-24 (M0–M7, incl. M4.5 authentication): the web UI analyses one image (question or description) or two images of the same area from different dates (change detected by a classical detector, optionally described by the VLM), and shows the answer, caveats, change map and trace ([M5.3 report](milestones/M5.3_report.md), [M5.4 report](milestones/M5.4_report.md)). It also answers water and vegetation questions about one optical and one radar image from measured maps, without a language model ([M7.3 report](milestones/M7.3_report.md)); zero-shot benchmark subsets measured in M6, with weak results ([evaluation report](../results/EVALUATION_REPORT.md)).

## R1. Remote-sensing adaptation

| ID | Requirement | MVP approach | Milestone | Current | MVP target | Gap at MVP end |
|---|---|---|---|---|---|---|
| R1.1 | ≥ 1 visual or VL component fine-tuned/adapted on BigEarthNet or open RS data | ResNet-18 fused S1+S2 classifier fine-tuned on a BigEarthNet subset | M8 | ❌ | ✅ | Subset, not full BigEarthNet |
| R1.2 | Adaptation shown to be real | Training log + checkpoint hash + before/after table | M8 | ❌ | ✅ | — |
| R1.3 | (Stretch) VLM itself adapted to RS | LoRA on RS VQA data | Deferred | ❌ | ❌ | The VLM stays zero-shot in the MVP; said openly in the UI and docs |

## R2. Single-image understanding

| ID | Requirement | MVP approach | Milestone | Current | MVP target | Gap |
|---|---|---|---|---|---|---|
| R2.1 | RS visual question answering | Qwen3-VL-2B (zero-shot) via orchestrator | M2–M4 | 🟡 (end to end in the web UI on real images; M6 subsets: RSVQA-LR 50.7 %, n=300, below the 56.7 % majority-answer baseline; VRSBench VQA 66.5 %, n=200) | ✅ | General VLM, not RS-specialised |
| R2.2a | Captioning / scene description | Same VLM, caption mode | M2–M4 | 🟡 (end to end in the web UI on real images; M6 VRSBench subset, n=100: BLEU-4 2.21, ROUGE-L 20.73, CIDEr-D 0.0796 on a 0–10 scale) | ✅ | — |
| R2.2b | Text-guided region grounding | Qwen3-VL box output | Deferred (cheap add-on after M5) | ❌ | ❌ | Not required, since R2.2 needs only one of 2.2a/2.2b |

## R3. Bi-temporal analysis

| ID | Requirement | MVP approach | Milestone | Current | MVP target | Gap |
|---|---|---|---|---|---|---|
| R3.1 | Accept two spatially corresponding images from different dates | Pair validator + `align_pair` (tested on a real 2019/2025 Sentinel-2 pair) | M1 | ✅ | ✅ | — |
| R3.2 | Change understanding / change VQA | CVA + Otsu change map → statistics + region crops → VLM answer | M5 | 🟡 (end to end in the web UI: change_detect from the map, change_describe with the VLM; tested on a real Sentinel-2 pair and 3 real CDVQA pairs, where agreement with expert labels was poor: IoU 0.19–0.34, 0/3 ratio buckets (M5.4); CDVQA subset, n=300: 8.3 % for the pipeline, below the model alone at 26.7 %, mainly because yes/no change questions are routed wrongly (M6)) | ✅ | Classical change detector: sensitive to seasonal/lighting change; no semantic "from-to" classes except via the VLM |
| R3.3 | Visual evidence | Change-map overlay, swipe view, region list | M5 | ✅ (change-map overlay, Before/After views and largest-regions table in the web UI, M5.3; tabs instead of a swipe view) | ✅ | — |

## R4. Cross-modal (optical/MS + SAR)

| ID | Requirement | MVP approach | Milestone | Current | MVP target | Gap |
|---|---|---|---|---|---|---|
| R4.1 | Accept co-registered optical + SAR | Pair validator + `align_pair` (real S1/S2 pair across UTM zones; water-mask IoU 0.90) | M1 | ✅ | ✅ | Tested on Sentinel-1/2 only |
| R4.2 | Extract complementary information | NDVI/NDWI + SAR dB/Lee/water mask; agreement map | M7 | 🟡 (works in the web UI; run on two real pairs, water overlap 0.92 and 0.68, radar vegetation map experimental and weak ([M7.4 report](milestones/M7.4_report.md)); [M7.1 report](milestones/M7.1_report.md), [M7.2 report](milestones/M7.2_report.md)) | ✅ | — |
| R4.3 | Genuine multimodal processing, contribution of each shown | Fused classifier + S2/S1/fused ablation | M8 | ❌ | ✅ | Classifier trained on 120×120 BigEarthNet-style patches; other sensors are out of scope |

## R5. Agentic orchestration

| ID | Requirement | MVP approach | Milestone | Current | MVP target | Gap |
|---|---|---|---|---|---|---|
| R5.1 | Interpret query | Rule-based interpreter (LLM fallback deferred, ADR-016) | M3 | ✅ (unclear requests get `needs_clarification`, never a guess) | ✅ | — |
| R5.2 | Classify task | Same; routing accuracy measured | M3 | ✅ (81.7 % initial/untuned; 86.7 % tuned after review fix; 60 author-written frozen examples) | ✅ | Small query set (≈60) |
| R5.3 | Validate inputs | Validation module, called by the orchestrator's `validate` step | M1, M3 | ✅ | ✅ | — |
| R5.4 | Select specialist tools | Router: registry lookup by capability + modality, every candidate with a reason | M3 | ✅ (three real entries: one language model, two classical tools) | ✅ | Few tools to choose between (one per capability) |
| R5.5 | Structured execution | Executor: ordered steps, required/optional, skipped steps, statuses | M3 | ✅ | ✅ | Sequential only |
| R5.6 | Integrate results | Integrator + consistency caveats | M3, M5, M7 | 🟡 (two-image analysis combines the change detector's measurements with the VLM's description and adds consistency caveats, M5; optical–SAR answers are built from the measured maps, [M7.2 report](milestones/M7.2_report.md)) | ✅ | — |
| R5.7 | Visual + textual evidence | Overlays + answer text | M4, M5, M7 | 🟡 (answer text + image preview; change-map overlay and largest-regions table for two images, M5.3; optical–SAR maps with legend and area tables, [M7.3 report](milestones/M7.3_report.md)) | ✅ | — |
| R5.8 | Observable execution trace | Trace JSON + UI timeline | M3, M4 | ✅ (trace in every reply; step timeline, decisions and timings shown in the UI) | ✅ | — |

## R6. Supported inputs

| ID | Requirement | Milestone | Current | MVP target | Gap |
|---|---|---|---|---|---|
| R6.1 | GeoTIFF/TIFF | M1 | ✅ | ✅ | — |
| R6.2 | PNG/JPEG only where benchmarks permit | M1 | ✅ | ✅ | — |
| R6.3 | Single optical or SAR | M1, M7 | 🟡 (a single optical image is analysed; a single SAR image is validated only, and analysed only together with an optical one) | 🟡 | Single SAR image: not analysed; the VLM misreads SAR (M2), so it is never sent to it |
| R6.4 | Optical–SAR pairs | M1, M7 | 🟡 (validated and analysed end to end in the web UI, for water and vegetation; two real pairs; [M7.2 report](milestones/M7.2_report.md)) | ✅ | — |
| R6.5 | Bi-temporal pairs | M1, M5 | ✅ (validated, aligned and analysed end to end: GeoTIFF pairs, and same-size PNG pairs in benchmark mode with areas in pixels; run on 3 real CDVQA pairs, M5.4) | ✅ | — |

## R7. Evaluation

| ID | Requirement | MVP approach | Milestone | Current | MVP target | Gap |
|---|---|---|---|---|---|---|
| R7.1 | VRSBench | 100 captions + 200 closed-form QA, zero-shot | M6 | 🟡 (done on the subset, [report](../results/EVALUATION_REPORT.md)) | 🟡 | Subset only; no grounding; no open-ended VQA judge |
| R7.2 | RSVQA | RSVQA-LR, 300 questions | M6 | 🟡 (done on the subset, [report](../results/EVALUATION_REPORT.md)) | 🟡 | Subset; HR not evaluated |
| R7.3 | CDVQA | Test-1, 300 questions + ablation | M6 | 🟡 (done on the subset, with ablation, [report](../results/EVALUATION_REPORT.md)) | 🟡 | Subset; test-2 not evaluated |
| R7.4 | Task-specific metrics | Routing accuracy; BigEarthNet mAP/F1; latency | M3, M6, M8 | 🟡 (routing accuracy M3, benchmark metrics and latency M6; BigEarthNet waits for M8) | ✅ | — |
| R7.5 | Honest methodology | Run records, n always shown, zero-shot labels | M6 | ✅ ([report](../results/EVALUATION_REPORT.md)) | ✅ | No confidence intervals (scope decision) |

## Summary of expected gaps at MVP end
1. VLM is not RS-adapted (R1.3 deferred). R1.1 is met through the fusion classifier.
2. Benchmarks are evaluated on subsets (R7.1–R7.3 partial).
3. No grounding (allowed, since captioning covers R2.2).
4. A single SAR image is not analysed on its own (R6.3 partial).
