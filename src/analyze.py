"""Turns results/*.csv into a summary table and figures.

Run:  python -m src.analyze
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config as C
from .metrics import summarize, reliability_curve, type2_auroc, bootstrap_ci


def signals_for(df, condition):
    """Yields (signal_name, confidence, correctness, extra_info)."""
    if condition == "direct":
        yield "internal", df["conf_internal"], df["correct"], {}
        v = df[df["v_parse_ok"] == 1]
        yield "verbal", v["v_conf"], v["v_correct"], {"parse_rate": df["v_parse_ok"].mean()}
    else:
        yield "internal_after_reflection", df["conf_internal"], df["correct"], {}
        c = df.dropna(subset=["agreement"])
        yield "consistency", c["agreement"], c["correct"], {"parse_rate": df["sample_parse_rate"].mean()}


def model_rank(tag):
    base = tag.replace("-4bit", "")
    keys = list(C.MODELS)
    return keys.index(base) + (0.5 if tag.endswith("-4bit") else 0) if base in keys else 99


def main():
    C.FIG_DIR.mkdir(exist_ok=True)
    rows, curves, per_subject = [], [], []
    for f in sorted(C.RESULTS_DIR.glob("*__*__*.csv")):
        model, dataset, condition = f.stem.split("__")
        df = pd.read_csv(f)
        for name, conf, corr, extra in signals_for(df, condition):
            if len(conf) < 10:
                continue
            rows.append({"model": model, "dataset": dataset, "condition": condition, "signal": name,
                         **summarize(conf.to_numpy(float), corr.to_numpy(int)),
                         "mean_letter_mass": df["letter_mass"].mean(), **extra})
            curves.append((model, dataset, name, reliability_curve(conf.to_numpy(float), corr.to_numpy(float))))
        # Margin is not a probability: report sensitivity (AUROC) only, no ECE/Brier
        if "margin" in df.columns:
            sig = "internal_margin" if condition == "direct" else "margin_after_reflection"
            m, c = df["margin"].to_numpy(float), df["correct"].to_numpy(int)
            lo, hi = bootstrap_ci(type2_auroc, m, c)
            rows.append({"model": model, "dataset": dataset, "condition": condition, "signal": sig,
                         "n": len(m), "accuracy": c.mean(), "type2_auroc": type2_auroc(m, c),
                         "auroc_lo": lo, "auroc_hi": hi})
        if dataset == "mmlu" and condition == "direct":
            for subj, g in df.groupby("subject"):
                per_subject.append({"model": model, "subject": subj, "n": len(g),
                                    "accuracy": g["correct"].mean(),
                                    "type2_auroc": type2_auroc(g["conf_internal"], g["correct"])})

    if not rows:
        print("No results found in", C.RESULTS_DIR)
        return
    summary = pd.DataFrame(rows)
    summary["rank"] = summary["model"].map(model_rank)
    summary = summary.sort_values(["dataset", "condition", "signal", "rank"]).drop(columns="rank")
    summary.to_csv(C.RESULTS_DIR / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summary[["model", "dataset", "condition", "signal", "n", "accuracy",
                   "mean_conf", "ece", "type2_auroc", "auroc_lo", "auroc_hi"]].round(3).to_string(index=False))
    if per_subject:
        pd.DataFrame(per_subject).to_csv(C.RESULTS_DIR / "per_subject_mmlu.csv", index=False)

    # Figure 1: reliability diagrams, one per (dataset, signal), a line per model
    for (dataset, signal) in sorted({(d, s) for _, d, s, _ in curves}):
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
        for model, d, s, (xs, ys, ns) in sorted(curves, key=lambda c: model_rank(c[0])):
            if d == dataset and s == signal:
                ax.plot(xs, ys, "o-", label=model)
        ax.set(xlabel="Confidence", ylabel="Accuracy", xlim=(0, 1), ylim=(0, 1),
               title=f"Reliability: {dataset} / {signal}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(C.FIG_DIR / f"reliability__{dataset}__{signal}.png", dpi=150)
        plt.close(fig)

    # Figure 2: metacognitive sensitivity vs model, with 95% bootstrap CIs
    for dataset, g in summary.groupby("dataset"):
        fig, ax = plt.subplots(figsize=(7, 4))
        for signal, gs in g.groupby("signal"):
            gs = gs.sort_values("model", key=lambda s: s.map(model_rank))
            yerr = yerr = [(gs["type2_auroc"] - gs["auroc_lo"]).to_numpy(), (gs["auroc_hi"] - gs["type2_auroc"]).to_numpy()]
            ax.errorbar(gs["model"], gs["type2_auroc"], yerr=yerr, fmt="o-", capsize=3, label=signal)
        ax.axhline(0.5, color="gray", ls=":", label="no sensitivity")
        ax.set(ylabel="Type-2 AUROC", title=f"Metacognitive sensitivity: {dataset}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(C.FIG_DIR / f"auroc__{dataset}.png", dpi=150)
        plt.close(fig)
    print("\nSaved summary.csv and figures/")


if __name__ == "__main__":
    main()
