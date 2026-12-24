# Models and Datasets

## 0. MVP selection (revision 2, 2026-11-28)

One model per capability, chosen for: runs free on an 8 GB M1, permissive
license, mainstream tooling, available today. §1 onward is the earlier research,
kept as **deferred alternatives**.

| Capability | MVP choice | Type | Runs on | License (status) | Why this one |
|---|---|---|---|---|---|
| 1. VQA + captioning | **Qwen3-VL-2B** via **Ollama**. Using the `qwen3-vl:2b` tag, which is the *Thinking* variant (kept by decision ADR-013; the Instruct variant `qwen3-vl:2b-instruct` is the fallback; see [M0 report](milestones/M0_report.md)) | General VLM, zero-shot (not RS-adapted) | Mac | Weights **Apache-2.0, confirmed** (license text in the Ollama model); Ollama MIT | Only credible VLM that fits 8 GB; Ollama gives a free local HTTP API, handles Apple Silicon and quantisation; same adapter can later point at a bigger Qwen3-VL on the college GPU |
| 2. Change analysis | **Change vector analysis + Otsu threshold** (our own code, NumPy and rasterio), with the same VLM for semantic answers | Classical unsupervised algorithm + VLM | Mac CPU | Our code; NumPy and rasterio BSD-3 | No downloads, no license doubt, explainable, real. A learned change model needs checkpoints with unclear licenses and an MMSeg install that is hard on M1 |
| 3. Query interpretation | **Rule-based classifier**, with the same Qwen3-VL-2B returning JSON as fallback | Rules + VLM | Mac | — | No extra model; rules are testable |
| 4. Optical–SAR | **Deterministic tools** (NDVI, NDWI; SAR dB, Lee filter, VV/VH, Otsu water mask) + agreement map; then the **M8 fused classifier** | Classical + fine-tuned CNN | Mac | Our code | Shows each modality's contribution in a way that can be checked |
| 5. RS adaptation | **ResNet-18 (torchvision, ImageNet weights) fine-tuned on a BigEarthNet subset**, 6 input channels (S2 B2/B3/B4/B8 + S1 VV/VH), 19 classes | Fine-tuned visual model | Mac (MPS) or college GPU | torchvision BSD-3; dataset license to check | Cheapest genuine adaptation that fits on the Mac; also gives the S2 vs S1 vs fused ablation for Capability 4 |

What the UI and docs will say plainly: the VLM is a **general model used
zero-shot**. The fine-tuned component is the **BigEarthNet fusion classifier**.

### Memory and speed caveats (to be measured, not assumed)
- Qwen3-VL-2B latency on an M1 per image question is **unknown until M0/M2**.
  Images are downscaled (default max side 768 px) to limit image tokens.
- Multi-image input under Ollama for this model is **not yet verified**. The
  change pipeline does not depend on it: regions are cropped and either sent
  as two images or tiled side by side into one image. Decided in M5 after testing.
- A 2B model will make mistakes, especially on counting. M6 measures how many.

### Removed from the MVP (and why)
RemoteCLIP / GeoRSCLIP (redundant scene prior; unclear weight licenses) ·
GeoChat, EarthDial, Qwen3-VL-4B bake-off (need a GPU) · Open-CD / ChangeFormer
(checkpoint licenses unknown, heavy install) · DOFA / TerraMind (larger than
needed for a subset fine-tune).

## 0.1 Minimum datasets

| Dataset | Used for | Amount we download | License status |
|---|---|---|---|
| A few real Sentinel-1/2 scenes (from the BigEarthNet subset or Copernicus Browser, free) | Demo inputs, integration tests | < 100 MB | Copernicus data: free and open |
| RSVQA-LR (Zenodo 6344334) | M6: 300 test questions | `Images_LR.zip` (95 MB) + `LR_split_test_{questions,answers,images}.json` (4.8 MB) | **CC-BY-4.0** ✅ (Zenodo record metadata, checked 2026-12-10; authors Lobry, Marcos, Murray, Tuia). Images are Sentinel-2 (Copernicus, open); answers derived from OpenStreetMap (ODbL). Cite the RSVQA paper |
| CDVQA (GitHub YZHJessica/CDVQA) | M5 demo pairs, M6: 300 test questions | Test split only if separable | Questions/answers (JSON): **Apache-2.0** (LICENSE read 2026-12-10). **Images are not in the repo**: they come from SECOND, **no licence stated**; used for evaluation on the basis in the SECOND row |
| VRSBench (HF xiang709/VRSBench) | M6: 100 captions + 200 closed-form QA | `VRSBench_EVAL_Cap.json` (4.8 MB), `VRSBench_EVAL_vqa.json` (9.4 MB), and only the needed images from `Images_val.zip` (4.0 GB) | **Non-commercial use permitted** (checked 2026-12-10). Sources disagree on the annotation licence: Hugging Face metadata and the GitHub README say **CC-BY-4.0**; the Hugging Face README text says **CC BY-NC 4.0**. The GitHub README adds that some images come from **DOTA: academic use only, no commercial use**. Our use (non-commercial evaluation, images not redistributed) fits all of these |
| M7 pair 2: Sentinel-2 L2A + Sentinel-1 RTC, Assam, 2016-08-12 | M7.4 check | 3.2 MB crop (Microsoft Planetary Computer) | Sentinel-2: Copernicus Sentinel data, free and open. Sentinel-1 RTC: **CC-BY-4.0** (catalogue, checked 2026-12-24). Place and date from the Sen1Floods11 test list; none of its data was downloaded (**no licence stated**) |
| BigEarthNet subset: **GFM-Bench/BigEarthNet** on Hugging Face (S1 VV/VH + 12 S2 bands, 19 classes) | M7 demo pairs, M8 training | ~14k patches via streaming, stored as float16 ≈ 2–4 GB | **Unknown**, check card. Fallback: GEO-Bench m-bigearthnet (6.5 GB, CDLA-P-1.0, **S2 only**, which would break the fusion study) or selected tiles of BigEarthNet v2 |

---

**Below: research from revision 1. Not chosen for good yet.** Each candidate must pass the
compatibility check in §4 (repo, docs, architecture, dependencies, input format,
license) in a small spike before we build on it.

License status key: **Confirmed** (read on the official model card or LICENSE),
**Reported** (seen on a secondary source or metadata tag, needs a direct check),
**Unknown**.

Local machine: Apple Silicon (arm64), **8 GB RAM**. That rules out running
7B-class VLMs locally in a usable way. See [09_cloud_gpu_plan.md](09_cloud_gpu_plan.md).

## 1. Models by capability

### 1.1 Single-image VQA, captioning, grounding (vision-language model)

| Candidate | Why | Size / hardware | License | Risks |
|---|---|---|---|---|
| **Qwen3-VL-4B-Instruct** (primary candidate) | Modern general VLM; multi-image input (needed for change VQA); outputs boxes for grounding; HF `transformers` support; good LoRA target | ~4B; cloud GPU (16–24 GB) for fp16 / LoRA; possibly 4-bit locally but slow | Apache-2.0 **reported** for 2B/4B family | Not RS-specific until we adapt it; need a newer `transformers` |
| Qwen3-VL-2B-Instruct | Lighter fallback; may run quantised on the Mac for UI development | ~2B | Apache-2.0 **reported** (2B card) | Lower accuracy |
| GeoChat-7B (MBZUAI) | RS-specialist, LLaVA-1.5 based; supports VQA, captioning, grounding; a strong RS baseline to compare against | 7B; cloud GPU only | Apache-2.0 **reported** on HF card; built on LLaVA/Vicuna, whose terms also apply | Old LLaVA code stack, pinned old dependencies |
| EarthDial (MBZUAI/IBM, CVPR 2025) | RS VLM covering RGB, SAR, multispectral and bi-temporal input; strong fit for this brief | ~4B (InternVL-based); cloud GPU | MIT **reported** (Gitee mirror only) | Release completeness and dependency stack unverified |
| Qwen2.5-VL-3B | Was a common choice | 3B | **Qwen Research license** reported: non-commercial | Avoid unless the license is acceptable |

Plan: run a **model bake-off spike** (M5) on a fixed small subset of RSVQA and
VRSBench with Qwen3-VL-4B, GeoChat and EarthDial (if it runs). Pick on measured
accuracy, license and how hard each is to run. Record the decision in
[DECISIONS.md](DECISIONS.md).

### 1.2 Zero-shot scene prior / retrieval (CLIP-style)

| Candidate | License | Notes |
|---|---|---|
| RemoteCLIP | Code Apache-2.0 **reported**; weights license **unknown** | Small, runs on CPU/MPS locally |
| GeoRSCLIP (RS5M) | HF tag "cc", variant **unknown** | Same |
| OpenCLIP ViT-B/32 (LAION) | MIT code; weights generally permissive (verify) | Generic fallback if the RS weights' licenses are unclear |

Use: cheap scene-type prior and a sanity check on VLM answers. This is the
first real model we integrate (M2), because it runs locally.

### 1.3 Bi-temporal change detection

| Candidate | License | Notes |
|---|---|---|
| **Open-CD toolbox** (BIT, ChangeFormer, Changer, etc.) | Toolbox Apache-2.0 **reported**; checkpoint licenses **unknown** | Built on MMSegmentation; check it installs with current PyTorch |
| Original ChangeFormer / BIT repos | Check each | Simpler dependencies |
| Training data: LEVIR-CD (building change), SECOND (semantic change) | **Unknown**, check each | **Leakage risk:** CDVQA is built from SECOND images. A change model trained on SECOND must not have seen CDVQA test images. |

### 1.4 Optical + SAR (cross-modal) — the planned BigEarthNet fine-tune

| Candidate encoder | License | Notes |
|---|---|---|
| **DOFA** (zhu-xlab) | CC-BY-4.0 **reported** (HF card) | One encoder that accepts any band set (S1, S2, RGB); ViT-B is small enough to fine-tune cheaply |
| TerraMind-1.0-base (IBM/ESA) | Apache-2.0 **reported** (official HF card) | Natively S1 + S2; larger |
| Two-stream ResNet-50 from TorchGeo / SSL4EO-S12 weights | Verify | Lightest fallback, easy to explain |

Task: multi-label land-cover classification (19 classes) on **BigEarthNet v2 /
reBEN** with S1 + S2 input, plus S1-only and S2-only variants for the ablation.

### 1.5 Deterministic geospatial tools (not ML, but real specialist tools)

NDVI, NDWI/MNDWI, NDBI; SAR dB conversion, Lee speckle filter, VV/VH ratio,
Otsu water threshold; pixel-difference / CVA change baseline. These give
explainable evidence and a baseline to check the learned models against.

### 1.6 Query interpretation

Step 1: rules + keyword/regex classifier (fully testable, no model).
Step 2: the VLM (or a small text LLM) as a fallback that returns JSON constrained
to the `TaskSpec` schema, used when the rules are not confident.

## 2. Datasets

| Dataset | Use | License | Notes |
|---|---|---|---|
| BigEarthNet v2 / reBEN (S1 + S2, 549,488 pairs) | Fusion fine-tune, R1 + R4 | **Unknown**, check Zenodo/bigearth.net; CORINE label terms may also apply | Very large; start with a subset |
| RSVQA-LR (Sentinel-2, NL) / RSVQA-HR (15 cm aerial, USA) | VQA eval + optional LoRA training | **CC-BY-4.0** for both (Zenodo 6344334 and 6344367, checked 2026-12-10) | HR images are 13.5 GB (`Images.tar`); not planned |
| VRSBench (29,614 images, captions, 52k refs, 123k QA) | Caption / grounding / VQA eval + LoRA training | Annotations CC-BY-4.0 (GitHub, HF metadata) or CC BY-NC 4.0 (HF README text); DOTA-derived images academic use only. **Non-commercial use only, to be safe** | Open VQA uses a GPT-based judge in the paper |
| CDVQA (2,968 pairs, ~122k QA) | Change-VQA eval + LoRA training | Q/A JSON: **Apache-2.0** (read 2026-12-10); images from SECOND: **not verified** | Aerial RGB PNG pairs, no georeference |
| LEVIR-CD / SECOND | Change-detection model | LEVIR-CD: **unknown**. SECOND: **not verified**. The official page https://captain-whu.github.io/SCD/ states no licence or terms (checked 2026-12-10); its GitHub repo `CAPTAIN-WHU/SCD` has an unfilled Apache-2.0 template covering the web page and code, and the data is on Google Drive outside the repo. **Used anyway for non-commercial evaluation** (decision 2026-12-10): CDVQA is prescribed by ISRO PS 26167; images kept outside the repo, never committed or redistributed; authors' permission requested by e-mail 2026-12-10, pending | See leakage note |

## 3. About "BigEarthNet.txt"

The brief mentions `BigEarthNet.txt`. No such file is in the project folder. We
are treating this as the BigEarthNet dataset; see
[OPEN_QUESTIONS.md](OPEN_QUESTIONS.md) Q2.

## 4. Compatibility check (done for every model before we adopt it)

1. Official repo and model card read; last commit date noted.
2. License file read for **code, weights and training data**.
3. Architecture and parameter count; memory estimate for inference and training.
4. Dependency pins checked against our Python / PyTorch / transformers versions.
5. Expected input: bands, value range, normalisation, size, GSD.
6. Minimal inference on 3 real samples, outputs saved and inspected.
7. Result written up in `docs/model_spikes/<model>.md`.

## Sources consulted (planning stage)

- VRSBench: https://github.com/lx709/VRSBench · https://papers.neurips.cc/paper_files/paper/2024/file/05b7f821234f66b78f99e7803fffa78a-Supplemental-Datasets_and_Benchmarks_Track.pdf
- CDVQA: https://github.com/YZHJessica/CDVQA · https://arxiv.org/abs/2112.06343
- RSVQA: https://zenodo.org/records/6344334 · https://zenodo.org/records/6344367
- BigEarthNet v2 / reBEN: https://zenodo.org/records/10891137 · https://arxiv.org/abs/2407.03653
- GeoChat: https://huggingface.co/MBZUAI/geochat-7B · https://arxiv.org/abs/2311.15826
- EarthDial: https://arxiv.org/abs/2412.15190
- Qwen: https://huggingface.co/Qwen/Qwen3-VL-2B-Thinking · https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/LICENSE
- TerraMind: https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-base
- DOFA: https://huggingface.co/XShadow/DOFA
- RemoteCLIP / GeoRSCLIP: https://huggingface.co/chendelong/RemoteCLIP · https://huggingface.co/Zilun/GeoRSCLIP
- Open-CD: https://github.com/likyoo/open-cd · https://arxiv.org/abs/2407.15317
- Ollama qwen3-vl:2b: https://ollama.com/library/qwen3-vl:2b-instruct · https://registry.ollama.ai/library/qwen3-vl:2b
- BigEarthNet subsets: https://huggingface.co/datasets/GFM-Bench/BigEarthNet · https://zenodo.org/records/8008685 · https://arxiv.org/pdf/2306.03831
