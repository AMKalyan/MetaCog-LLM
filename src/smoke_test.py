"""Run this FIRST on any new model. Checks the letter readout before you spend GPU hours.

Run:  python -m src.smoke_test --model gemma3-270m
"""
import argparse

from . import config as C
from .data import load_items
from .model_utils import load_model, build_prompt, letter_token_ids, letter_probs, top_tokens, generate
from .parsing import parse_confidence
from .prompts import DIRECT, VERBAL, VERBAL_PREFILL, ANSWER_PREFILL, format_question


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--load-4bit", action="store_true")
    args = ap.parse_args()

    tok, model, _ = load_model(C.MODELS[args.model], args.dtype, args.load_4bit)
    letter_ids = letter_token_ids(tok)
    print("Letter token IDs:", letter_ids)

    masses = []
    for it in load_items("mmlu")[: args.n]:
        q = format_question(it)
        p = build_prompt(tok, DIRECT.format(q=q), ANSWER_PREFILL)
        probs, mass, margin = letter_probs(model, tok, p, letter_ids)
        masses.append(mass)
        pred = C.LETTERS[max(range(4), key=lambda i: probs[i])]
        vprompt = build_prompt(tok, VERBAL.format(q=q), VERBAL_PREFILL.format(letter=pred))
        vtext = generate(model, tok, vprompt, C.MAX_VERBAL_TOKENS)[0]
        print("\n" + "=" * 70)
        print(f"[{it['id']}] correct={it['answer']}")
        print("Top next tokens:", top_tokens(model, tok, p))
        print("P(A-D):", [round(x, 3) for x in probs], f"| letter_mass={mass:.3f} | margin={margin:.2f}")
        print(f"Predicted {pred} | verbal continuation:", repr(vtext), "->", parse_confidence(vtext))

    print("\n" + "=" * 70)
    print(f"Mean letter_mass: {sum(masses) / len(masses):.3f}")
    print("CHECK: letter_mass should be high (ideally > 0.8). If it's low, look at the top")
    print("tokens above: the model wants to output something other than a letter.")
    print("CHECK: every verbal continuation should parse to a number between 0 and 1.")
    print("CHECK: does the model always predict the same letter? (answer-letter bias)")


if __name__ == "__main__":
    main()
