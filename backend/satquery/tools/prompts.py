"""Prompt templates for the VLM, kept in one place.

Evaluation (M6) reports which prompts were used, so they must not be scattered
through the code. Change them here, and the change shows up in every trace.
"""

CAPTION = (
    "Describe this satellite image in 3-4 sentences: the main land-cover types, visible "
    "structures, and how they are laid out. Describe only what is visible; do not guess "
    "place names."
)

VQA = (
    "This is a satellite image. Answer the question using only what is visible in the "
    "image. Keep the answer short.\nQuestion: {question}"
)


def build_prompt(task: str, question: str | None) -> str:
    if task == "caption":
        return CAPTION
    if task == "vqa":
        return VQA.format(question=(question or "").strip())
    raise ValueError(f"Unknown VLM task: {task}")
