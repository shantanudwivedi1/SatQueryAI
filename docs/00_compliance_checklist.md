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

> As of 2026-11-28 (after M2): input validation is implemented ([M1 report](milestones/M1_report.md)); the VLM answers questions and writes captions through the registry/adapter, tested on real images ([M2 report](milestones/M2_report.md)), but is not yet reachable through an orchestrator or the UI. No change or fusion analysis yet.

## R1. Remote-sensing adaptation

| ID | Requirement | MVP approach | Milestone | Current | MVP target | Gap at MVP end |
|---|---|---|---|---|---|---|
| R1.1 | ≥ 1 visual or VL component fine-tuned/adapted on BigEarthNet or open RS data | ResNet-18 fused S1+S2 classifier fine-tuned on a BigEarthNet subset | M8 | ❌ | ✅ | Subset, not full BigEarthNet |
| R1.2 | Adaptation shown to be real | Training log + checkpoint hash + before/after table | M8 | ❌ | ✅ | — |
| R1.3 | (Stretch) VLM itself adapted to RS | LoRA on RS VQA data | Deferred | ❌ | ❌ | The VLM stays zero-shot in the MVP; said openly in the UI and docs |

## R2. Single-image understanding

| ID | Requirement | MVP approach | Milestone | Current | MVP target | Gap |
|---|---|---|---|---|---|---|
| R2.1 | RS visual question answering | Qwen3-VL-2B (zero-shot) via orchestrator | M2–M4 | 🟡 (adapter works on real images; no orchestrator/UI yet) | ✅ | General VLM, not RS-specialised |
| R2.2a | Captioning / scene description | Same VLM, caption mode | M2–M4 | 🟡 (adapter works on real images; no orchestrator/UI yet) | ✅ | — |
| R2.2b | Text-guided region grounding | Qwen3-VL box output | Deferred (cheap add-on after M5) | ❌ | ❌ | Not required, since R2.2 needs only one of 2.2a/2.2b |

## R3. Bi-temporal analysis

| ID | Requirement | MVP approach | Milestone | Current | MVP target | Gap |
|---|---|---|---|---|---|---|
| R3.1 | Accept two spatially corresponding images from different dates | Pair validator + `align_pair` (tested on a real 2019/2025 Sentinel-2 pair) | M1 | ✅ | ✅ | — |
| R3.2 | Change understanding / change VQA | CVA + Otsu change map → statistics + region crops → VLM answer | M5 | ❌ | ✅ | Classical change detector: sensitive to seasonal/lighting change; no semantic "from-to" classes except via the VLM |
| R3.3 | Visual evidence | Change-map overlay, swipe view, region list | M5 | ❌ | ✅ | — |

## R4. Cross-modal (optical/MS + SAR)

| ID | Requirement | MVP approach | Milestone | Current | MVP target | Gap |
|---|---|---|---|---|---|---|
| R4.1 | Accept co-registered optical + SAR | Pair validator + `align_pair` (real S1/S2 pair across UTM zones; water-mask IoU 0.90) | M1 | ✅ | ✅ | Tested on Sentinel-1/2 only |
| R4.2 | Extract complementary information | NDVI/NDWI + SAR dB/Lee/water mask; agreement map | M7 | ❌ | ✅ | — |
| R4.3 | Genuine multimodal processing, contribution of each shown | Fused classifier + S2/S1/fused ablation | M8 | ❌ | ✅ | Classifier trained on 120×120 BigEarthNet-style patches; other sensors are out of scope |

## R5. Agentic orchestration

| ID | Requirement | MVP approach | Milestone | Current | MVP target | Gap |
|---|---|---|---|---|---|---|
| R5.1 | Interpret query | Rules + VLM JSON fallback → TaskSpec | M3 | ❌ | ✅ | — |
| R5.2 | Classify task | Same; routing accuracy measured | M3 | ❌ | ✅ | Small query set (≈60) |
| R5.3 | Validate inputs | Validation module + `POST /api/validate` (not yet called by an orchestrator: M3) | M1 | 🟡 | ✅ | — |
| R5.4 | Select specialist tools | Planner templates + registry lookup, with reasons | M3 | ❌ | ✅ | Few tools to choose between (one per capability) |
| R5.5 | Structured execution | Executor with step records and failure handling | M3 | ❌ | ✅ | Sequential only |
| R5.6 | Integrate results | Integrator + consistency caveats | M3, M5, M7 | ❌ | ✅ | — |
| R5.7 | Visual + textual evidence | Overlays + answer text | M4, M5, M7 | ❌ | ✅ | — |
| R5.8 | Observable execution trace | Trace JSON + UI timeline | M3, M4 | ❌ | ✅ | — |

## R6. Supported inputs

| ID | Requirement | Milestone | Current | MVP target | Gap |
|---|---|---|---|---|---|
| R6.1 | GeoTIFF/TIFF | M1 | ✅ | ✅ | — |
| R6.2 | PNG/JPEG only where benchmarks permit | M1 | ✅ | ✅ | — |
| R6.3 | Single optical or SAR | M1, M7 | 🟡 (accepted and validated; no analysis yet) | 🟡 | Single SAR image: tools only (dB, water mask); the VLM is not trained on SAR and its SAR answers carry a caveat |
| R6.4 | Optical–SAR pairs | M1, M7 | 🟡 (accepted and validated; no analysis yet) | ✅ | — |
| R6.5 | Bi-temporal pairs | M1, M5 | 🟡 (accepted and validated; no analysis yet) | ✅ | — |

## R7. Evaluation

| ID | Requirement | MVP approach | Milestone | Current | MVP target | Gap |
|---|---|---|---|---|---|---|
| R7.1 | VRSBench | 100 captions + 200 closed-form QA, zero-shot | M6 | ❌ | 🟡 | Subset only; no grounding; no open-ended VQA judge |
| R7.2 | RSVQA | RSVQA-LR, 300 questions | M6 | ❌ | 🟡 | Subset; HR not evaluated |
| R7.3 | CDVQA | Test-1, 300 questions + ablation | M6 | ❌ | 🟡 | Subset; test-2 not evaluated |
| R7.4 | Task-specific metrics | Routing accuracy; BigEarthNet mAP/F1; latency | M3, M6, M8 | ❌ | ✅ | — |
| R7.5 | Honest methodology | Run records, n always shown, zero-shot labels | M6 | ❌ | ✅ | No confidence intervals (scope decision) |

## Summary of expected gaps at MVP end
1. VLM is not RS-adapted (R1.3 deferred). R1.1 is met through the fusion classifier.
2. Benchmarks are evaluated on subsets (R7.1–R7.3 partial).
3. No grounding (allowed, since captioning covers R2.2).
4. Single-SAR understanding is tool-based only (R6.3 partial).
