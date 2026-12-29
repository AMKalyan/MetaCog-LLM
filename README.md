# Do language models know when they're wrong?
Measuring metacognition in LLMs with tools from cognitive science.

## Question
Does a model's confidence (a) match its accuracy (**calibration**) and
(b) separate its correct from incorrect answers (**metacognitive sensitivity**,
type-2 AUROC; Fleming & Lau, 2014)? How do these change with model scale and with
prompted self-reflection?

## Design
- **Models:** Gemma 3 (270M, 1B, 4B; 12B 4-bit as a separate condition) + Gemma 4 E4B, all instruction-tuned.
- **Data:** MMLU (25 per subject, fixed seed), ARC-Challenge (500, 4-option only).
- **Signals:**
  - *internal*: probability of the chosen letter (direct condition)
  - *verbal*: self-reported 0-100 confidence (direct condition)
  - *internal after reflection*: letter probability after brief reasoning (reflect condition)
  - *consistency*: agreement across 5 sampled reasoning paths (reflect condition)
- **Metrics:** accuracy, ECE, Brier, type-2 AUROC, all with 95% bootstrap CIs.

## Structure
```
src/config.py      all settings (models, sample sizes, seeds)
src/data.py        builds fixed question sets -> data/*.jsonl
src/prompts.py     prompt templates
src/parsing.py     extracting letters / confidences from text
src/model_utils.py loading models, letter probabilities, generation
src/smoke_test.py  sanity check for a new model
src/run_eval.py    main experiment -> results/*.csv
src/metrics.py     ECE, Brier, type-2 AUROC, bootstrap
src/analyze.py     summary table + figures
```

## Run order
```
python -m src.data
python -m src.smoke_test --model gemma3-270m
python -m src.run_eval --model gemma3-270m --dataset mmlu --condition direct --limit 20
# then on GPU, see KAGGLE.md
python -m src.analyze
```

## Results
_To be filled in._

## Limitations
_To be filled in (e.g. possible benchmark contamination; "metacognition" here
means a functional analogue, not a claim about model minds)._
