"""Do our conclusions depend on CSS at the 0.5 cut-off? Reads the saved test_predictions.csv files; no GPU.

1. The teacher and the four student winners under every usual metric.
2. Over all tested runs (teacher + 5 per student group): do runs with a higher CSS also score higher on the other metrics?
3. CSS and model order at cut-offs 0.1 to 0.9.
4. AUC and CSS in each year.
5. Our claims (model A - model B) under every metric, with 95% ranges from resampling whole weeks.

"CSS equal calls": every model calls its own N most flare-like hours, N = number of flare hours, so no cut-off is needed.
Tables are also saved in experiments/results_224/metric_consistency/. From downstream_examples/solar_flare_forcasting:
    /home/rakshyapanta/.conda/envs/suryaenv/bin/python experiments/student/metric_consistency.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("experiments/results_224")
OUT = ROOT / "metric_consistency"
GROUPS = {  # name: (folder of the tested runs, the winner chosen on validation)
    "Teacher": ("sweep_correct_css", "1114-224416"),
    "CNN no KD": ("students/cnn_none", "1126-150626"),
    "CNN KD": ("students/cnn_logit_feature", "1209-214126"),
    "TinyViT no KD": ("students/tinyvit_none", "1128-131141"),
    "TinyViT KD": ("students/tinyvit_logit_feature", "1209-014054"),
}
CLAIMS = [("CNN no KD", "Teacher"), ("TinyViT no KD", "Teacher"), ("CNN KD", "CNN no KD"),
          ("TinyViT KD", "TinyViT no KD"), ("CNN KD", "TinyViT KD")]
CUTOFFS = np.arange(1, 10) / 10
RESAMPLES = 1000


def auc(y, p, w):
    _, group = np.unique(p, return_inverse=True)  # equal probabilities share a rank
    flares, quiet = np.bincount(group, w * y), np.bincount(group, w * (1 - y))
    return (flares * (np.cumsum(quiet) - quiet / 2)).sum() / (flares.sum() * quiet.sum())


def call_scores(y, flare, w):
    """Scores of yes/no forecasts; w: how many times each hour counts."""
    tp, fp = (w * flare * y).sum(), (w * flare * (1 - y)).sum()
    fn, tn = (w * y).sum() - tp, (w * (1 - y)).sum() - fp
    tss = tp / (tp + fn) - fp / (fp + tn)
    hss = 2 * (tp * tn - fn * fp) / ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn))
    return {"CSS": np.sqrt(tss * hss) if tss > 0 and hss > 0 else 0.0, "TSS": tss, "HSS": hss,
            "F1": 2 * tp / (2 * tp + fp + fn), "recall": tp / (tp + fn), "precision": tp / max(tp + fp, 1)}


def top_calls(y, p, w):
    """The most flare-like hours, as many as there are flare hours."""
    order = np.argsort(-p, kind="stable")
    flare = np.zeros(len(p), bool)
    flare[order[np.cumsum(w[order]) <= (w * y).sum()]] = True
    return flare


def all_scores(y, p, w=None):
    w = np.ones(len(y)) if w is None else w
    return {"AUC": auc(y, p, w), "CSS equal calls": call_scores(y, top_calls(y, p, w), w)["CSS"],
            **call_scores(y, p >= 0.5, w)}


def report(title, table, name):
    print(f"\n{title}\n{table.round(3).to_string()}")
    table.round(4).to_csv(OUT / f"{name}.csv")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs, winners = {}, {}
    for name, (folder, winner) in GROUPS.items():
        for path in sorted((ROOT / folder).glob("*/test_predictions.csv")):
            is_winner = path.parent.name.endswith(winner)
            if name == "Teacher" and not is_winner:
                continue
            d = pd.read_csv(path, parse_dates=["timestamp"])
            runs[name, path.parent.name[-11:]] = d.prob.to_numpy()
            if is_winner:
                winners[name] = d.prob.to_numpy()
    time, y = d.timestamp, d.label_max.to_numpy()  # the same hours and labels in every file
    year = time.dt.year.to_numpy()

    # 1. Winners under every metric
    table = pd.DataFrame({m: {**all_scores(y, p), "false alarms": (p >= 0.5)[y == 0].mean(), "calls": (p >= 0.5).sum()}
                          for m, p in winners.items()}).T
    report("1. Winners, test set", table, "1_winners")

    # 2. Rank agreement with CSS over all tested runs: +1 same order, 0 unrelated, -1 opposite order
    table = pd.DataFrame({run: {**all_scores(y, p), "calls": (p >= 0.5).sum()} for run, p in runs.items()}).T
    table.to_csv(OUT / "2_all_runs.csv")
    students = table.drop(index="Teacher", level=0)
    report(f"2. Spearman rank correlation with CSS at 0.5 ({len(table)} runs)", pd.DataFrame(
        {"teacher + students": table.corr(method="spearman")["CSS"], "students only": students.corr(method="spearman")["CSS"],
         "students, with AUC": students.corr(method="spearman")["AUC"]}), "2_rank_agreement")

    # 3. Cut-offs
    table = pd.DataFrame({m: {c: call_scores(y, p >= c, np.ones(len(y)))["CSS"] for c in CUTOFFS} for m, p in winners.items()})
    table["order, best first"] = [" > ".join(row.sort_values(ascending=False).index) for _, row in table.iterrows()]
    report("3. CSS at each cut-off", table, "3_cutoffs")

    # 4. Years
    rows = {}
    for a in np.unique(year):
        in_year = year == a
        for m, p in winners.items():
            s = all_scores(y[in_year], p[in_year])
            rows.update({(k, m, a): s[k] for k in ("AUC", "CSS", "CSS equal calls", "recall", "precision")})
    report(f"4. Each year (flare hours: {dict(zip(*[x.tolist() for x in np.unique(year[y == 1], return_counts=True)]))})",
           pd.Series(rows).unstack(), "4_years")

    # 5. Claims: A - B, on all years and per year. Neighbouring hours are alike, so whole weeks are resampled.
    rng = np.random.default_rng(0)
    week = ((time - time.min()).dt.days // 7).to_numpy()
    rows = []
    for period in ["all", *np.unique(year)]:
        keep = np.ones(len(y), bool) if period == "all" else year == period
        _, w_id = np.unique(week[keep], return_inverse=True)
        n_weeks, samples = w_id.max() + 1, []
        for i in range(RESAMPLES + 1):  # the first one is the real test set
            w = np.ones(n_weeks) if i == 0 else np.bincount(rng.integers(0, n_weeks, n_weeks), minlength=n_weeks)
            w = w[w_id].astype(float)
            if (w * y[keep]).sum() > 0:
                samples.append({m: all_scores(y[keep], p[keep], w) for m, p in winners.items()})
        for a, b in CLAIMS:
            for k in samples[0][a]:
                diff = np.array([s[a][k] - s[b][k] for s in samples])
                low, high = np.percentile(diff[1:], [2.5, 97.5])
                rows.append({"claim": f"{a} - {b}", "period": period, "metric": k, "diff": diff[0], "low": low, "high": high})
    table = pd.DataFrame(rows)
    table.round(4).to_csv(OUT / "5_claims.csv", index=False)
    table["text"] = [f"{r['diff']:+.3f} ({r.low:+.3f} to {r.high:+.3f}){'' if r.low <= 0 <= r.high else ' *'}"
                     for _, r in table.iterrows()]
    print("\n5. Claims, A - B with 95% range; * = the range does not include zero")
    print(table[table.period == "all"].pivot(index="metric", columns="claim", values="text")
          .reindex(list(samples[0][a])).to_string())
    for k in ("AUC", "CSS equal calls", "CSS"):
        print(f"\n   per year, {k}")
        print(table[(table.metric == k) & (table.period != "all")].pivot(index="period", columns="claim", values="text").to_string())
    print(f"\nsaved in {OUT}")


if __name__ == "__main__":
    main()
