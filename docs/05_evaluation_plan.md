# Evaluation Plan (revision 2 — MVP)

The MVP runs **small, honest subset evaluations** on the Mac, not full
benchmarks. The full plan is kept below in §5 as the target if time and the
college GPU allow.

## 1. Principles (unchanged)
1. Official splits only. Test data is never used for tuning prompts or rules.
2. Every number has a run record: config, git commit, model name + version tag,
   split, **sample size n**, seed. Stored in `results/<run_id>/`.
3. Subsets are always labelled "subset, n=…". No full-benchmark claims from subsets.
4. Zero-shot results are labelled zero-shot. Only the M8 model is labelled "fine-tuned".
5. Mocks cannot be evaluated (the runner refuses).
6. Published numbers are shown only as context, never as a head-to-head comparison unless the protocol matches.

Confidence intervals are dropped for the MVP (scope decision). Instead, we
always show n, so readers can judge the uncertainty. With n=300 the uncertainty
on an accuracy number is roughly ±5 points.

## 2. MVP evaluations (M6, M8)

| Benchmark | Subset | Metric | What it tests |
|---|---|---|---|
| RSVQA-LR test | 300 questions, stratified by type (presence, comparison, rural/urban, count) | Accuracy per type + overall | Capability 1 VQA |
| VRSBench (test split) | 100 images, detailed captions | BLEU-4, ROUGE-L, CIDEr (pycocoevalcap; METEOR only if Java is installed) | Capability 1 captioning |
| VRSBench VQA | 200 closed-form questions (yes/no, numbers) | Exact-match accuracy, no LLM judge | Capability 1 VQA |
| CDVQA test-1 | 300 questions, stratified by type | Accuracy per type + overall; ablation: VLM only vs full pipeline (change map + VLM) | Capability 2 + value of orchestration |
| Routing query set | ≈ 60 hand-written queries (M3) | Routing accuracy + confusion table | Capability 3 |
| BigEarthNet subset test | ~2k patches | mAP (micro/macro), F1; S2 vs S1 vs fused vs head-only baseline | Capabilities 4 and 5 |

Answer normalisation (lowercase, number words → digits, yes/no mapping) is
implemented as a tested function and used for every benchmark.

## 3. Leakage notes
- CDVQA images come from SECOND. Our MVP change detector is classical and is not
  trained, so there is no leakage there. This must be revisited if a learned change model is added.
- The BigEarthNet subset split must keep patches from the same tile out of both train and test where possible (patches next to each other look alike). We use the dataset's official split if present.

## 4. Report
`results/EVALUATION_REPORT.md` is generated from the run JSONs, never typed by
hand. It includes failure examples as text only. *(Amended 2026-12-24: the plan said
"with images", but the benchmark images may not be redistributed.)*

## 5. Deferred: full evaluation plan (from revision 1)
- RSVQA-LR and HR full test sets, overall and average accuracy.
- VRSBench: full captioning; grounding Acc@0.5/0.7 (after grounding is built); open-ended VQA with a documented LLM judge.
- CDVQA test-1 and test-2 full.
- 95 % bootstrap confidence intervals.
- Baseline vs LoRA-adapted VLM.
