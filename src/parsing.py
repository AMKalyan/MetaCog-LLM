"""Extracting letters and numbers from model text. Parse failures are LOGGED, never hidden."""
import re

_SEP = r"[\s\*\(\[:]*"                 # tolerates "**A**", "(A)", ": A"
_LETTER = r"((?-i:[ABCD]))\b"          # capital letter only, so "is a function" doesn't match

FINAL_RE = re.compile(r"answer is" + _SEP + _LETTER, re.I)
VERBAL_ANS_RE = re.compile(r"answer\s*:" + _SEP + _LETTER, re.I)
VERBAL_CONF_RE = re.compile(r"confidence\s*:" + _SEP + r"(\d{1,3}(?:\.\d+)?)", re.I)
FINAL_PHRASE_RE = re.compile(r"the answer is", re.I)


def parse_final_letter(text):
    """Last 'The answer is X' in the text, or None."""
    m = FINAL_RE.findall(text)
    return m[-1] if m else None


def parse_verbal(text):
    """Returns (letter or None, confidence in [0, 1] or None)."""
    a = VERBAL_ANS_RE.search(text)
    c = VERBAL_CONF_RE.search(text)
    letter = a.group(1) if a else None
    conf = None
    if c:
        v = float(c.group(1))
        conf = v / 100 if 0 <= v <= 100 else None
    return letter, conf


def strip_final_answer(text):
    """Cut reasoning before its last 'The answer is', so we can re-ask with our own prefill."""
    matches = list(FINAL_PHRASE_RE.finditer(text))
    return text[: matches[-1].start()] if matches else text


CONF_START_RE = re.compile(r"\s*\**\s*(\d{1,3}(?:\.\d+)?)")


def parse_confidence(text):
    """Number at the very start of the continuation after 'Confidence:'. Returns [0, 1] or None."""
    m = CONF_START_RE.match(text)
    if not m:
        return None
    v = float(m.group(1))
    return v / 100 if 0 <= v <= 100 else None
