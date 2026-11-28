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
