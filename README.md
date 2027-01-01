# Do language models know when they're wrong?
Measuring metacognition in LLMs with tools from cognitive science.

## Question
Does a model's confidence (a) match its accuracy (**calibration**) and
(b) separate its correct from incorrect answers (**metacognitive sensitivity**,
type-2 AUROC; Fleming & Lau, 2014)? How do these change with model scale and with
prompted self-reflection?

## Design
- **Models:** Gemma 3 (270M, 1B, 4B; 12B 4-bit as a separate condition) + Gemma 4 E4B as a robustness check, all instruction-tuned. All scale-comparison models run in bfloat16.
- **Data:** MMLU (25 per subject across 57 subjects = 1,425 questions, fixed seed), ARC-Challenge (500, 4-option only).
- **Signals:**
  - *internal*: probability of the chosen letter, read right after the prefill `The answer is (` (direct condition)
  - *internal margin*: log-probability gap between the top two letters. It doesn't saturate near 1.0, so it still ranks very confident answers; used for AUROC only (direct condition)
  - *verbal*: the model's own answer is prefilled (`Answer: (X)` / `Confidence:`) and it writes a 0-100 number, so both signals refer to the same answer (direct condition)
  - *internal after reflection*: letter probability after brief reasoning (reflect condition)
  - *consistency*: agreement across 5 sampled reasoning paths (reflect condition)
- **Metrics:** accuracy, ECE, Brier, type-2 AUROC, all with 95% bootstrap CIs.

## Status
- [x] MMLU, direct: Gemma 3 270M, 1B, 4B
- [x] ARC-Challenge, direct: Gemma 3 270M, 1B, 4B
- [ ] Reflect condition (500-question MMLU subset)
- [ ] Gemma 4 E4B (robustness check)
- [ ] 1B in float32 (numeric-precision check)
- [ ] 12B in 4-bit (separate condition)

## Results so far: direct condition
Brackets are 95% bootstrap intervals. ECE is for internal confidence.

**MMLU (1,425 questions per model)**

| Model | Accuracy | Mean confidence | ECE | AUROC internal | AUROC margin | AUROC verbal |
|---|---|---|---|---|---|---|
| Gemma 3 270M | 0.228 | 0.725 | 0.498 | 0.509 [0.471, 0.542] | 0.512 [0.477, 0.545] | 0.489 [0.461, 0.519] |
| Gemma 3 1B | 0.399 | 0.978 | 0.580 | 0.600 [0.570, 0.631] | 0.601 [0.571, 0.631] | 0.485 [0.459, 0.513] |
| Gemma 3 4B | 0.596 | 0.991 | 0.396 | 0.704 [0.678, 0.731] | 0.743 [0.718, 0.768] | 0.584 [0.559, 0.611] |

**ARC-Challenge (500 questions per model)**

| Model | Accuracy | Mean confidence | ECE | AUROC internal | AUROC margin | AUROC verbal |
|---|---|---|---|---|---|---|
| Gemma 3 270M | 0.230 | 0.756 | 0.526 | 0.480 [0.425, 0.540] | 0.481 [0.425, 0.539] | 0.519 [0.472, 0.564] |
| Gemma 3 1B | 0.466 | 0.986 | 0.520 | 0.583 [0.533, 0.630] | 0.582 [0.531, 0.629] | 0.475 [0.433, 0.517] |
| Gemma 3 4B | 0.766 | 0.996 | 0.230 | 0.775 [0.726, 0.822] | 0.827 [0.788, 0.864] | 0.489 [0.448, 0.535] |

**Gemma 3 4B: accuracy at each stated confidence level**

| Stated confidence | MMLU answers | MMLU accuracy | ARC answers | ARC accuracy |
|---|---|---|---|---|
| 100 | 677 | 68.1% | 368 | 76.1% |
| 95 | 736 | 51.9% | 132 | 78.0% |
| 85 or 90 | 12 | 50.0% | 0 | n/a |

**Observations**
1. **Sensitivity rises with scale on both datasets.** Internal AUROC goes from chance (270M) to about 0.6 (1B) to 0.70 (MMLU) and 0.77 (ARC) for 4B. The 1B and 4B intervals do not overlap on either dataset.
2. **All models are strongly overconfident.** 1B and 4B report about 0.98-1.0 average confidence against 40-77% accuracy.
3. **Stated confidence is coarse and weakly informative.** 4B used essentially two values, 95 and 100. On MMLU, answers rated 100 were more accurate than those rated 95 (68% vs 52%), giving verbal AUROC 0.58; on ARC the two levels did not differ (76% vs 78%), and verbal AUROC was at chance (0.49). 270M and 1B were at chance on both. Internal probabilities were more informative for every model on both datasets.
4. **Probability saturation hides sensitivity in confident models.** For 4B, the margin gives higher AUROC than probabilities (0.74 vs 0.70 on MMLU, 0.83 vs 0.77 on ARC), and the gap is larger on ARC, where confidence is more saturated (mean 0.996).
5. **An easier task can make calibration look better without any change in the model.** 4B's ECE is 0.23 on ARC vs 0.40 on MMLU, because ARC is easier while its confidence stays near 1.
6. **270M performs at or below chance** on both datasets, with a strong answer-letter bias, so its sensitivity is a floor rather than an interpretable estimate.

**Caveats:** type-2 AUROC partly depends on task accuracy (Fleming & Lau, 2014), and accuracy rises with scale; 4B's AUROC is also higher on ARC, where its accuracy is higher. Part of the sensitivity increase may therefore reflect accuracy; meta-d' would separate the two. Comparisons use non-overlapping intervals; a paired bootstrap is the formal test. ARC intervals are wider (n = 500), and the 270M and 1B intervals overlap slightly there.

![Metacognitive sensitivity by model, MMLU](figures/auroc__mmlu.png)
![Metacognitive sensitivity by model, ARC](figures/auroc__arc.png)
![Reliability diagram, internal confidence, MMLU](figures/reliability__mmlu__internal.png)

## Methods notes
- **Smoke test before every model.** The first test (270M) showed probability leaking to formatting tokens (`**`, `(`) and the verbal prompt's placeholder being copied literally. Fixed by ending the prefill with `(` and prefilling the model's own answer before `Confidence:`. Letter mass is now ~1.0 for all models.
- **Numeric precision.** In bfloat16, margins fall in steps of 0.125-0.25, producing some ties; a float32 rerun of 1B checks that conclusions hold.
- **Reproducibility.** All tables and figures regenerate from `results/*.csv` with `python -m src.analyze`.

## Limitations
- MMLU questions may appear in the models' training data (contamination).
- "Metacognition" here means a functional analogue: confidence that behaves like a metacognitive signal, not a claim about model minds or awareness.
- Type-2 AUROC is confounded with task accuracy (see Caveats).
- One prompt template per condition; results may depend on wording.
- 25 questions per subject, so per-subject estimates are noisy.

## Structure
```
MetaCog-LLM/
├── README.md                  project overview, results, limitations
├── KAGGLE.md                  step-by-step guide for running on a Kaggle GPU
├── requirements.txt           Python packages
├── .gitignore                 files Git should not track
│
├── src/                       all code (run as modules: python -m src.<name>)
│   ├── __init__.py            marks src/ as a Python package
│   ├── config.py              all settings (models, sample sizes, seeds)
│   ├── data.py                builds fixed question sets -> data/*.jsonl
│   ├── prompts.py             prompt templates and prefills
│   ├── parsing.py             extracting letters / confidences from text
│   ├── model_utils.py         loading models, letter probabilities, margin, generation
│   ├── smoke_test.py          sanity check for a new model
│   ├── run_eval.py            main experiment -> results/*.csv
│   ├── metrics.py             ECE, Brier, type-2 AUROC, bootstrap
│   └── analyze.py             summary table + figures
│
├── data/                      fixed question sets (created by src.data)
│   ├── mmlu.jsonl             1,425 MMLU questions (25 per subject)
│   ├── mmlu_reflect.jsonl     500-question MMLU subset for the reflect condition
│   └── arc.jsonl              500 ARC-Challenge questions
│
├── results/                   raw data + summaries
│   ├── <model>__<dataset>__<condition>.csv   one row per question (raw data)
│   ├── summary.csv            one row per model x dataset x signal (from src.analyze)
│   └── per_subject_mmlu.csv   accuracy and AUROC per MMLU subject (from src.analyze)
│
└── figures/                   plots (from src.analyze)
    ├── reliability__<dataset>__<signal>.png   reliability diagrams
    └── auroc__<dataset>.png                   sensitivity vs model, with 95% CIs
```
Raw CSVs in `results/` are the source of truth; `summary.csv`, `per_subject_mmlu.csv` and everything in `figures/` are regenerated from them.

## How to run
```
python -m src.data
python -m src.smoke_test --model gemma3-1b
python -m src.run_eval --model gemma3-1b --dataset mmlu --condition direct
python -m src.analyze
```
Full runs use a free Kaggle GPU.
