"""Loading models, reading letter probabilities, and generating text."""
import torch
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM

from .config import LETTERS


def pick_dtype(device):
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32  # CPU: bf16 is slow on most laptop CPUs


def load_model(model_id, dtype="auto", load_4bit=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = pick_dtype(device) if dtype == "auto" else getattr(torch, dtype)
    tok = AutoTokenizer.from_pretrained(model_id)

    kwargs = {"torch_dtype": torch_dtype}
    if load_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch_dtype)
        kwargs["device_map"] = "auto"

    # Gemma 3 4B+ and Gemma 4 are multimodal; loading them as plain causal LMs can
    # silently drop weights, so pick the class from the config.
    cfg = AutoConfig.from_pretrained(model_id)
    if hasattr(cfg, "vision_config"):
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)

    if not load_4bit:
        model.to(device)
    model.eval()
    print(f"Loaded {model_id} on {device} as {torch_dtype}{' (4-bit)' if load_4bit else ''}")
    return tok, model, torch_dtype


def build_prompt(tok, user_text, assistant_prefix=""):
    msgs = [{"role": "user", "content": user_text}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return prompt + assistant_prefix


def _encode(tok, model, prompt):
    # The chat template already contains <bos>, so don't add it again.
    return tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)


def letter_token_ids(tok):
    """Token IDs for each letter, with and without a leading space."""
    ids = {}
    for L in LETTERS:
        cand = set()
        for s in (L, " " + L):
            enc = tok.encode(s, add_special_tokens=False)
            if len(enc) == 1:
                cand.add(enc[0])
        if not cand:
            raise ValueError(f"Letter {L} is not a single token for this tokenizer")
        ids[L] = sorted(cand)
    return ids


@torch.no_grad()
def next_token_logprobs(model, tok, prompt):
    """Log-probabilities for every possible next token (float32 for accuracy)."""
    logits = model(**_encode(tok, model, prompt)).logits[0, -1].float()
    if torch.isnan(logits).any():
        raise FloatingPointError("NaN logits - try --dtype float32 or bfloat16")
    return logits.log_softmax(-1)


def letter_probs(model, tok, prompt, letter_ids):
    """Returns (normalised probs over A-D, letter_mass, margin).

    letter_mass = total probability on the 4 letters. If it's low, the model
    wanted to say something else and the readout is unreliable.
    margin = log-prob of the top letter minus the second letter. Unlike a
    probability it never saturates at 1.0, so it still ranks very confident
    answers - useful for type-2 AUROC (not for ECE/Brier: it isn't a probability)."""
    logp = next_token_logprobs(model, tok, prompt)
    # each letter's log-prob, combining its "A" and " A" token versions
    letter_logp = torch.stack([torch.logsumexp(logp[letter_ids[L]], 0) for L in LETTERS])
    mass = letter_logp.exp().sum().item()
    norm = (letter_logp - torch.logsumexp(letter_logp, 0)).exp().tolist()
    top2 = torch.topk(letter_logp, 2).values
    margin = (top2[0] - top2[1]).item()
    return norm, mass, margin


def top_tokens(model, tok, prompt, k=10):
    probs = next_token_logprobs(model, tok, prompt).exp()
    top = torch.topk(probs, k)
    return [(tok.decode([int(i)]), round(p.item(), 3)) for p, i in zip(top.values, top.indices)]


@torch.no_grad()
def generate(model, tok, prompt, max_new_tokens, do_sample=False, temperature=1.0, n=1):
    inputs = _encode(tok, model, prompt)
    kw = dict(max_new_tokens=max_new_tokens, num_return_sequences=n,
              pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    if do_sample:
        kw.update(do_sample=True, temperature=temperature, top_k=0, top_p=1.0)
    else:
        kw.update(do_sample=False, temperature=None, top_k=None, top_p=None)
    out = model.generate(**inputs, **kw)
    start = inputs["input_ids"].shape[1]
    return [tok.decode(o[start:], skip_special_tokens=True) for o in out]
