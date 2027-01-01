"""Central settings. Change things here, not inside the other files."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

SEED = 1234
LETTERS = "ABCD"

# Question sets
MMLU_PER_SUBJECT = 25      # 57 subjects x 25 = ~1,425 questions
ARC_N = 500                # ARC-Challenge questions (4-option only)
REFLECT_N = 500            # MMLU subset for the (expensive) reflection condition

# Generation settings
MAX_VERBAL_TOKENS = 4      # only the number after "Confidence:" is needed
MAX_REASONING_TOKENS = 512 # reasoning budget; generation stops early when the model finishes
K_SAMPLES = 5              # samples for the consistency signal
SAMPLE_TEMPERATURE = 0.7   # pure temperature sampling (top-k/top-p disabled)
FLUSH_EVERY = 25           # save results to disk every N questions

# Short name -> Hugging Face ID. Order = order on plots (smallest to largest).
MODELS = {
    "gemma3-270m": "google/gemma-3-270m-it",
    "gemma3-1b": "google/gemma-3-1b-it",
    "gemma3-4b": "google/gemma-3-4b-it",
    "gemma3-12b": "google/gemma-3-12b-it",   # only with --load-4bit on a T4; report separately
    "gemma4-e4b": "google/gemma-4-E4B-it",   # VERIFY the exact ID on Hugging Face before running
}
