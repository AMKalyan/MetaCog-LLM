"""Main experiment. Saves every FLUSH_EVERY questions and resumes if restarted.

Examples:
  python -m src.run_eval --model gemma3-1b --dataset mmlu --condition direct
  python -m src.run_eval --model gemma3-4b --dataset mmlu_reflect --condition reflect
  python -m src.run_eval --model gemma3-270m --dataset mmlu --condition direct --limit 20
"""
import argparse
from collections import Counter

import pandas as pd
import torch
from tqdm import tqdm

from . import config as C
from .data import load_items
from .model_utils import load_model, build_prompt, letter_token_ids, letter_probs, generate
from .parsing import parse_final_letter, parse_confidence, strip_final_answer
from .prompts import DIRECT, VERBAL, VERBAL_PREFILL, REFLECT, ANSWER_PREFILL, format_question


def readout(probs):
    i = max(range(4), key=lambda j: probs[j])
    return C.LETTERS[i], probs[i]


def run_direct(item, tok, model, letter_ids, k):
    q = format_question(item)
    # Signal 1: internal probability of the chosen letter
    probs, mass, margin = letter_probs(model, tok, build_prompt(tok, DIRECT.format(q=q), ANSWER_PREFILL), letter_ids)
    pred, conf = readout(probs)
    # Signal 2: verbal confidence about the SAME answer (we prefill the model's own letter)
    vprompt = build_prompt(tok, VERBAL.format(q=q), VERBAL_PREFILL.format(letter=pred))
    vtext = generate(model, tok, vprompt, C.MAX_VERBAL_TOKENS)[0]
    v_conf = parse_confidence(vtext)
    return {
        **{f"p_{L}": probs[i] for i, L in enumerate(C.LETTERS)},
        "letter_mass": mass, "pred": pred, "conf_internal": conf, "margin": margin,
        "correct": int(pred == item["answer"]),
        "v_conf": v_conf,
        "v_correct": int(pred == item["answer"]),
        "v_parse_ok": int(v_conf is not None),
        "v_text": vtext,
    }


def run_reflect(item, tok, model, letter_ids, k):
    q = format_question(item)
    user_prompt = build_prompt(tok, REFLECT.format(q=q))
    # Greedy reasoning, then read the letter probabilities AFTER reflection
    reasoning = generate(model, tok, user_prompt, C.MAX_REASONING_TOKENS)[0]
    stated = parse_final_letter(reasoning)
    ro_prompt = user_prompt + strip_final_answer(reasoning).rstrip() + "\n" + ANSWER_PREFILL
    probs, mass, margin = letter_probs(model, tok, ro_prompt, letter_ids)
    pred, conf = readout(probs)
    # Signal 3: consistency across k sampled reasoning paths (batched in one call)
    samples = generate(model, tok, user_prompt, C.MAX_REASONING_TOKENS,
                       do_sample=True, temperature=C.SAMPLE_TEMPERATURE, n=k)
    letters = [parse_final_letter(s) for s in samples]
    valid = [l for l in letters if l]
    return {
        **{f"p_{L}": probs[i] for i, L in enumerate(C.LETTERS)},
        "letter_mass": mass, "pred": pred, "conf_internal": conf, "margin": margin,
        "correct": int(pred == item["answer"]),
        "stated_answer": stated,
        "reasoning_truncated": int(stated is None),
        "sample_letters": "".join(l or "x" for l in letters),  # x = sample gave no parsable answer
        "sample_parse_rate": len(valid) / k,
        "agreement": sum(l == pred for l in valid) / len(valid) if valid else None,
        "majority": Counter(valid).most_common(1)[0][0] if valid else None,
        "reasoning": reasoning,
    }


def flush(buffer, out):
    if buffer:
        pd.DataFrame(buffer).to_csv(out, mode="a", header=not out.exists(), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    ap.add_argument("--dataset", required=True, choices=["mmlu", "arc", "mmlu_reflect"])
    ap.add_argument("--condition", required=True, choices=["direct", "reflect"])
    ap.add_argument("--limit", type=int, help="only the first N questions (for testing)")
    ap.add_argument("--dtype", default="auto", help="auto | float32 | bfloat16 | float16")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--k", type=int, default=C.K_SAMPLES)
    args = ap.parse_args()

    torch.manual_seed(C.SEED)
    items = load_items(args.dataset)
    if args.limit:
        items = items[: args.limit]

    tag = args.model + ("-4bit" if args.load_4bit else "")
    C.RESULTS_DIR.mkdir(exist_ok=True)
    out = C.RESULTS_DIR / f"{tag}__{args.dataset}__{args.condition}.csv"
    done = set(pd.read_csv(out, usecols=["id"])["id"]) if out.exists() else set()
    todo = [it for it in items if it["id"] not in done]
    print(f"{out.name}: {len(done)} done, {len(todo)} to go")
    if not todo:
        return

    tok, model, dtype = load_model(C.MODELS[args.model], args.dtype, args.load_4bit)
    letter_ids = letter_token_ids(tok)
    run = run_direct if args.condition == "direct" else run_reflect

    buffer = []
    for it in tqdm(todo):
        row = {"id": it["id"], "subject": it["subject"], "answer": it["answer"],
               "model": tag, "dataset": args.dataset, "condition": args.condition,
               "dtype": str(dtype)}
        row.update(run(it, tok, model, letter_ids, args.k))
        buffer.append(row)
        if len(buffer) >= C.FLUSH_EVERY:
            flush(buffer, out)
            buffer = []
    flush(buffer, out)
    print("Done ->", out)


if __name__ == "__main__":
    main()
