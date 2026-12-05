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


# M5.2: two images of the same place. Numbers come from the change map (context);
# the model is asked for WHAT changed, not how much.
CHANGE_DESCRIBE = (
    "These are two satellite images of the same area. Image 1 is the earlier one, image 2 "
    "the later one.\n{context}\n{question_line}"
    "Describe what changed between image 1 and image 2 in 2-4 sentences, for example new "
    "buildings or roads, cleared land, or differences in water and vegetation. Describe only "
    "changes you can see. If the differences look seasonal (crops, vegetation, water level), "
    "say so. Do not give numbers, areas or percentages."
)


def build_prompt(task: str, question: str | None, context: str | None = None) -> str:
    if task == "caption":
        return CAPTION
    if task == "vqa":
        return VQA.format(question=(question or "").strip())
    if task == "change_describe":
        q = (question or "").strip()
        return CHANGE_DESCRIBE.format(
            context=(context or "").strip(),
            question_line=f"The user asks: {q}\n" if q else "",
        )
    raise ValueError(f"Unknown VLM task: {task}")
