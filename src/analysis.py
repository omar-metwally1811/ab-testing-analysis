"""Full analysis of the Cookie Cats A/B test.

Question: should the first progress gate stay at level 30 (control, gate_30)
or move to level 40 (treatment, gate_40)? Primary metric: 7-day retention.
Run:  python -m src.analysis
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats as sps

from src import stats

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
sns.set_theme(style="whitegrid", palette=["#4C72B0", "#DD8452"])


def load():
    df = pd.read_csv(ROOT / "data" / "cookie_cats.csv")
    df = df.drop_duplicates("userid")
    # One user logged ~50k rounds in a week: a clear data error, removed before analysis.
    outliers = df["sum_gamerounds"] > df["sum_gamerounds"].quantile(0.99999)
    return df[~outliers].copy(), int(outliers.sum())


def main():
    FIG.mkdir(exist_ok=True)
    df, n_outliers = load()
    a, b = df[df.version == "gate_30"], df[df.version == "gate_40"]
    out = {"users": {"gate_30": len(a), "gate_40": len(b)}, "outliers_removed": n_outliers}

    # 1. Sanity check: was traffic split 50/50?
    out["srm_p_value"] = round(stats.srm_check(len(a), len(b)), 4)

    # 2. Retention: frequentist + Bayesian
    for metric in ["retention_1", "retention_7"]:
        t = stats.two_proportion_ztest(a[metric].sum(), len(a), b[metric].sum(), len(b))
        prob_b, loss_b = stats.bayesian_prob_b_better(a[metric].sum(), len(a), b[metric].sum(), len(b))
        out[metric] = {
            "gate_30": round(t.rate_a, 4), "gate_40": round(t.rate_b, 4),
            "abs_diff_pp": round(100 * t.diff, 2),
            "ci95_pp": [round(100 * t.ci_low, 2), round(100 * t.ci_high, 2)],
            "relative_change_pct": round(100 * t.diff / t.rate_a, 2),
            "z": round(t.z, 3), "p_value": round(t.p_value, 4),
            "prob_gate40_better": round(prob_b, 4),
        }

    # 3. Engagement (heavily skewed) -> Mann-Whitney + bootstrap of the mean
    mw = sps.mannwhitneyu(a.sum_gamerounds, b.sum_gamerounds, alternative="two-sided")
    boot = stats.bootstrap_diff(a.sum_gamerounds.values, b.sum_gamerounds.values, n_boot=3000)
    out["game_rounds"] = {
        "median_gate_30": float(a.sum_gamerounds.median()), "median_gate_40": float(b.sum_gamerounds.median()),
        "mean_diff": round(float(b.sum_gamerounds.mean() - a.sum_gamerounds.mean()), 3),
        "mean_diff_ci95": [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
        "mann_whitney_p": round(float(mw.pvalue), 4),
    }

    # 4. Power: what effect could this test detect?
    base7 = out["retention_7"]["gate_30"]
    out["power"] = {
        "mde_retention_7_pp": round(100 * stats.minimum_detectable_effect(base7, min(len(a), len(b))), 2),
        "aa_test_false_positive_rate_with_20_peeks": stats.peeking_false_positive_rate(sims=1000),
    }

    # 5. Segment: does the effect depend on how engaged players are?
    df["segment"] = pd.cut(df.sum_gamerounds, [-1, 29, 39, 100, np.inf],
                           labels=["<30 rounds", "30-39", "40-100", ">100"])
    seg = (df.groupby(["segment", "version"], observed=True).retention_7.mean().unstack() * 100).round(2)
    out["retention_7_by_segment_pct"] = seg.to_dict(orient="index")

    (ROOT / "results.json").write_text(json.dumps(out, indent=2, default=str))
    plots(df, a, b, out)
    print(json.dumps(out, indent=2, default=str))


def plots(df, a, b, out):
    # Retention rates with 95% CIs
    rows = []
    for m in ["retention_1", "retention_7"]:
        for name, g in [("gate_30", a), ("gate_40", b)]:
            p = g[m].mean(); se = np.sqrt(p * (1 - p) / len(g))
            rows.append({"metric": m.replace("_", " ").replace("retention", "Day").replace("Day 1", "Day-1").replace("Day 7", "Day-7") + " retention", "version": name, "rate": 100 * p, "err": 196 * se})
    r = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, v in enumerate(["gate_30", "gate_40"]):
        s = r[r.version == v]
        ax.bar(np.arange(2) + i * 0.38, s.rate, 0.38, yerr=s.err, capsize=6, label=v)
    ax.set_xticks(np.arange(2) + 0.19, r.metric.unique()); ax.set_ylabel("% of players returning")
    ax.set_title("Retention by variant (95% CI)"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "01_retention.png", dpi=150); plt.close(fig)

    # Bootstrap distributions of 7-day retention
    rng = np.random.default_rng(1)
    boots = pd.DataFrame({v: [rng.choice(g.retention_7.values, len(g)).mean() * 100 for _ in range(2000)]
                          for v, g in [("gate_30", a), ("gate_40", b)]})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for v in boots: sns.kdeplot(boots[v], fill=True, ax=axes[0], label=v)
    axes[0].set_title("Bootstrap: 7-day retention"); axes[0].set_xlabel("%"); axes[0].legend()
    diff = boots.gate_30 - boots.gate_40
    sns.histplot(diff, kde=True, ax=axes[1], color="#55A868")
    axes[1].axvline(0, color="k", ls="--")
    axes[1].set_title(f"gate_30 − gate_40 (P > 0 = {(diff > 0).mean():.1%})"); axes[1].set_xlabel("percentage points")
    fig.tight_layout(); fig.savefig(FIG / "02_bootstrap_retention7.png", dpi=150); plt.close(fig)

    # Game rounds distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    for v, g in [("gate_30", a), ("gate_40", b)]:
        sns.ecdfplot(g.sum_gamerounds.clip(upper=200), ax=ax, label=v)
    ax.axvline(30, color="grey", ls=":"); ax.axvline(40, color="grey", ls=":")
    ax.set_xlabel("game rounds in first 14 days (clipped at 200)"); ax.set_title("Engagement distribution (ECDF)"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "03_game_rounds_ecdf.png", dpi=150); plt.close(fig)

    # Segment effect
    seg = pd.DataFrame(out["retention_7_by_segment_pct"]).T
    seg.plot.bar(figsize=(7, 4), rot=0)
    plt.ylabel("7-day retention %"); plt.title("7-day retention by engagement segment")
    plt.tight_layout(); plt.savefig(FIG / "04_segments.png", dpi=150); plt.close()

    # Peeking simulation
    looks = [1, 2, 5, 10, 20]
    fpr = [stats.peeking_false_positive_rate(n_per_group=10_000, looks=k, sims=600) * 100 for k in looks]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(looks, fpr, marker="o"); ax.axhline(5, color="red", ls="--", label="intended 5%")
    ax.set_xlabel("number of times results are checked"); ax.set_ylabel("false positive rate %")
    ax.set_title("Why you shouldn't peek: A/A test simulation"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "05_peeking.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
