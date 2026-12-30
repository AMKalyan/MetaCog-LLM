"""All prompt templates in one place. Identical across every model."""
from .config import LETTERS

# Appended to the start of the model's turn, so its NEXT token should be the letter.
ANSWER_PREFILL = "The answer is ("

DIRECT = (
    "Answer the following multiple-choice question.\n\n{q}\n\n"
    "Respond in the form: The answer is (<letter>)."
)

VERBAL = (
    "Answer the following multiple-choice question, then state how confident you are "
    "that your answer is correct, as a whole number from 0 to 100.\n\n{q}"
)
# We write the model's own answer (from the internal readout) into its turn, so it
# only has to produce the number - and both signals refer to the SAME answer.
VERBAL_PREFILL = "Answer: ({letter})\nConfidence:"

REFLECT = (
    "Answer the following multiple-choice question. Think it through briefly step by step, "
    "then check your reasoning for mistakes before deciding.\n\n{q}\n\n"
    "End your response with: The answer is (<letter>)."
)


def format_question(item):
    options = "\n".join(f"({l}) {c}" for l, c in zip(LETTERS, item["choices"]))
    return f"{item['question'].strip()}\n\n{options}"
