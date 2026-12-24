# Test data

## m3_routing_queries.jsonl — frozen routing evaluation set

60 labelled user requests used to measure how well the M3 interpreter
classifies requests. **Frozen on 2026-11-28 and committed before any
classification rule was written.** Do not edit the labels to match the rules;
add new examples in a separate file instead (see "held-out" below).

Fields: `id`, `files` (number of uploaded images), `query`, `expected`
(`vqa_single` | `caption` | `unsupported` | `needs_clarification`) and, for
`unsupported`, `reason` (`change` | `sar` | `grounding` | `measurement` | `two_images`).

Label distribution (60): 18 vqa_single, 14 caption, 21 unsupported
(change 6, grounding 5, measurement 4, sar 3, two_images 3), 7 needs_clarification.

Known limitations:
- Written by the same developer who designs the rules (the rule list in the
  approved M3 plan predates this file, but the author knew it). Scores on this
  set are optimistic; a held-out set written by someone else is needed for an
  unbiased number.
- Includes deliberately hard cases the planned rules are unlikely to catch
  (implicit change wording, imperative "count ...", Hinglish, Hindi), so
  failures are expected and will be reported, not hidden.
- 60 examples: each error moves accuracy by ~1.7 points.

## m5_routing_queries.jsonl — frozen two-image routing set (M5.2)

40 labelled requests for the two-image (change) routing added in M5.2. **Frozen on
2026-12-05 and committed before the M5.2 rules were written.** Same rules as above:
do not edit labels to match the rules.

Labels: `change_detect` (has anything changed / how much / where, answered from the
change map), `change_describe` (what changed / compare / what's new, map + VLM),
`needs_clarification` (two images but not a change question), `unsupported` (+ `reason`),
and single-image `caption` / `vqa_single` regression cases.
Distribution (40): 14 change_detect, 15 change_describe, 5 needs_clarification,
4 unsupported (sar 2, change with one image 2), 1 caption, 1 vqa_single.

Known limitations: written by the same developer who designs the rules (the label
definitions were set in the M5 plan); includes hard cases on purpose (no "change"
word, e.g. "Is the area the same in both images?", "Which areas were built up?").
40 examples: one error ≈ 2.5 points.

## m7_routing_queries.jsonl — frozen optical + radar question set (M7.2)

68 labelled requests. **Labels approved and frozen on 2026-12-24, before any optical + radar rule exists.** Same rules as above: do not
edit labels to match the code; put new examples in a separate file.

**New field `pair`:** what was uploaded (`optical_sar`, `sar_sar`, `optical_optical`, `optical`, `sar`).
The right answer depends on it: "Is there water?" is `needs_clarification` for two optical images (as in
the M5 set) but a real task for optical + radar. The interpreter does not see sensor types today.

`expected`:
- `cross_modal`: run the M7.1 comparison. No language model: it cannot read radar (M2 finding), so
  the answer is built from the measured maps.
- `needs_clarification`: the request is unclear, or could mean something the tool cannot decide.
- `unsupported` with `reason`: `change` (two sensors cannot show change over time), `not_measured` (new:
  something these tools do not measure), `grounding`, `sar`.
- `change_detect`, `change_describe`, `vqa_single`: existing behaviour that must not break.

Fields on `cross_modal` rows:

| Field | Meaning |
|---|---|
| `topic` | `water`, `vegetation` or `overview` (both) |
| `form` | what the reply must give: `yes_no` (starts with yes or no), `amount`, `where`, `agreement`, `describe` |
| `answer` | the correct yes or no, for the sample pair below |
| `evidence` | maps the reply must include or draw its numbers from |
| `caveats` | warnings the reply must contain; others are allowed |

Questions assume the local sample pair, uploaded optical first (`s2_hyd_lake_2025-12-13.tif`,
`s1_hyd_lake_2026-01-11.tif`). On that pair a `cross_modal` reply must also
carry `no_cloud_mask` when optical maps are used, `fixed_threshold` when radar water is used, and `date_gap`
(29 days) and `missing_data` when both sensors are used.

Distribution (68): 37 cross_modal (water 23, vegetation 7, overview 7), 8 needs_clarification,
19 unsupported (not_measured 9, change 5, sar 4, grounding 1), 2 change_describe, 1 change_detect, 1 vqa_single.

Scoring: a row is right when `expected` matches, and also `reason` (unsupported) or `topic`
(cross_modal). `form`, `answer`, `evidence` and `caveats` are reported separately.

## m7_input_cases.jsonl — frozen optical + radar input cases (M7.2)

30 synthetic uploads: 18 usable (`ok`) and 12 refused. Each says how to build the files and what must
happen. Only differences from this default are listed:

- Both: 100 × 100 pixels of 10 m, EPSG:32644, top-left corner at (220000, 1930000). A lake covers
  rows and columns 30–69 of that area; it stays at the same place on the ground.
- Optical: bands B02 B03 B04 B08, `uint16`, no-data 0, dated 2026-01-01. Lake 700/900/500/300, land
  600/800/750/3000, with 5 % noise.
- Radar: bands VV VH, linear `float32`, no-data −32768, dated 2026-01-05. Lake 0.01/0.002, land 0.158/0.04,
  with 4.4-look speckle. HH and HV use the VV and VH values.
- Defaults for settings: `size` 100, `pixel_m` 10, `shift_px` 0 (image moved right), `lake` true, `offset` 0 (added to
  optical values), `scale` 1 (multiplies radar values), `units` linear. `no_data`: `lake` blanks rows and columns
  25–74; `almost all` keeps only 20 rows × 50 columns. `damaged` keeps only the first 200 bytes.
- Upload order is optical, radar unless `upload_order` says otherwise.

Expectations: `expected_status`; `water` (which sensor shows water, `null` = no data there); `caveats` that must
appear; `absent_caveats` that must not; `mentions` (words the refusal must contain); `area_unit`.

Caveat names: `date_gap`, `dates_unknown`, `smooth_surface`, `radar_vegetation_experimental`, `no_cloud_mask`,
`fixed_threshold`, `offset_suspected`, `missing_data` (all exist in `tools/optical_sar.py`); `partial_overlap`,
`pixel_size_differs` (exist in the pair validator); `no_radar_vegetation`, `agreement_not_accuracy` (**to be
written in M7.2**).

Known limitations of both files: written by the same developer who will write the rules and who knows the M7.1
tool, so scores will be optimistic. The input cases were built once and run through the existing M7.1 tool and
validator to check that the labels are physically right, which corrected two draft cases; no routing rule was involved. 68 questions: one error ≈ 1.5 points.
