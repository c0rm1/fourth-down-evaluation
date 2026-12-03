"""Rebuild every number and figure from data/ (run fetch.py once first).   python run.py"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fourth import metrics as M
from fourth.data import FEATURES, LEAKY, load

ROOT = Path(__file__).parent; DATA = ROOT / "data"; FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
NAVY, NIGHT, CHALK, ORANGE, BLUE, GREY, YEL = "#10223a", "#0c1522", "#e8edf5", "#ff5a1f", "#5aa9ff", "#8a97ab", "#ffd23f"
plt.rcParams.update({"figure.facecolor": NIGHT, "axes.facecolor": NAVY, "axes.edgecolor": GREY, "axes.labelcolor": CHALK,
                     "xtick.color": CHALK, "ytick.color": CHALK, "text.color": CHALK, "font.size": 11,
                     "axes.titleweight": "bold", "legend.frameon": False, "savefig.dpi": 160})


def models():
    return {"Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            "Gradient boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0)}


def scores(y, p, thr=0.5):
    s = M.summary(y, p >= thr); a = M.auc(y, p); _, _, ap = M.pr(y, p)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in {**s, "auc": a[1], "average_precision": ap, "brier": M.brier(y, p), "log_loss": M.log_loss(y, p), "threshold": thr}.items()}


def cv_auc(d, feats, splitter, groups=None):
    out = []
    for tr, te in splitter.split(d, groups=groups):
        m = models()["Gradient boosting"].fit(d.iloc[tr][feats], d.iloc[tr].go)
        out.append(M.auc(d.iloc[te].go.to_numpy(), m.predict_proba(d.iloc[te][feats])[:, 1])[1])
    return round(float(np.mean(out)), 4), round(float(np.std(out)), 4)


def main():
    d = load(DATA / "fourth_downs_2019_2025.csv.gz")
    tr, va, te = d[d.season <= 2023], d[d.season == 2024], d[d.season == 2025]
    res = {"plays": int(len(d)), "go_rate_by_season": d.groupby("season").go.mean().round(4).to_dict(),
           "split": {"train": "2019-2023", "validation": "2024", "test": "2025 to date", "n_test": int(len(te))}}
    yte = te.go.to_numpy()

    # 1. the hook: a bot that never goes for it
    never = np.zeros(len(te)); res["always_kick"] = scores(yte, never)
    # 2. two real models
    P = {}
    for name, m in models().items():
        m.fit(tr[FEATURES], tr.go); pv = m.predict_proba(va[FEATURES])[:, 1]
        thr = max(np.linspace(.05, .95, 91), key=lambda t: M.summary(va.go, pv >= t)["f1"])       # threshold chosen on 2024
        P[name] = m.predict_proba(te[FEATURES])[:, 1]
        res[name] = {"at_0.5": scores(yte, P[name]), "at_val_f1_threshold": scores(yte, P[name], round(float(thr), 2))}
    gb, lr = P["Gradient boosting"], P["Logistic regression"]
    # 3. significance
    res["mcnemar_gb_vs_lr"] = M.mcnemar(yte, gb >= .5, lr >= .5)
    res["bootstrap_auc_gb_minus_lr"] = M.bootstrap_auc_diff(yte, gb, lr, n=1000)
    # 4. calibration
    cal = {n: M.calibration(yte, p) for n, p in P.items()}
    res["calibration_ece"] = {n: round(c[3], 4) for n, c in cal.items()}
    res["calibration_in_the_large"] = {"actual_2025_go_rate": round(float(yte.mean()), 4), **{n: round(float(p.mean()), 4) for n, p in P.items()}}
    # 5. CV designs and leakage (2019-2024 pooled)
    pool = d[d.season <= 2024].reset_index(drop=True)
    res["cv"] = {
        "random 5-fold": cv_auc(pool, FEATURES, KFold(5, shuffle=True, random_state=0)),
        "grouped by game 5-fold": cv_auc(pool, FEATURES, GroupKFold(5), pool.game_id),
        "random 5-fold WITH post-snap wpa/epa (leak)": cv_auc(pool, FEATURES + LEAKY, KFold(5, shuffle=True, random_state=0)),
        "forward in time (train <=2023, test 2025)": (round(M.auc(yte, gb)[1], 4), 0.0)}
    # 6. learning curve
    lc = []
    for n in (250, 500, 1000, 2000, 4000, 8000, len(tr)):
        s = tr.sample(min(n, len(tr)), random_state=0)
        m = models()["Gradient boosting"].fit(s[FEATURES], s.go); lc.append((int(len(s)), M.auc(yte, m.predict_proba(te[FEATURES])[:, 1])[1]))
    res["learning_curve"] = lc

    # ---- figures ----
    # headline: same 80%, very different bots
    s0, s1 = res["always_kick"], res["Gradient boosting"]["at_val_f1_threshold"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    for ax, s, title in ((axs[0], s0, "Bot A: never go for it"), (axs[1], s1, f"Bot B: gradient boosting (threshold {s1['threshold']})")):
        cm = np.array([[s["tn"], s["fp"]], [s["fn"], s["tp"]]])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max()); ax.set_xticks([0, 1], ["kicked", "went"]); ax.set_yticks([0, 1], ["kicked", "went"])
        ax.set_xlabel("bot says"); ax.set_ylabel("coach did")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=15, fontweight="bold", color=CHALK if cm[i, j] > cm.max() / 2 else NIGHT)
        ax.set_title(f"{title}\naccuracy {s['accuracy']:.0%} · recall {s['recall']:.0%} · κ {s['kappa']:.2f}", fontsize=11)
    ax = axs[2]
    for n, p, col in (("Gradient boosting", gb, ORANGE), ("Logistic regression", lr, BLUE)):
        f, t = M.roc(yte, p); ax.plot(f, t, color=col, lw=2.4, label=f"{n}: AUC {M.auc(yte, p)[1]:.3f}")
    ax.plot([0, 1], [0, 1], color=GREY, ls=":", label="Bot A: AUC 0.500")
    ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate"); ax.legend(loc="lower right", fontsize=9); ax.set_title("ROC on the 2025 season"); ax.grid(color=GREY, alpha=.15)
    fig.suptitle(f"A bot that never goes for it is {s0['accuracy']:.0%} accurate. It knows nothing.", fontweight="bold", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .93)); fig.savefig(FIG / "accuracy_is_meaningless.png"); plt.close(fig)
    # PR
    fig, ax = plt.subplots(figsize=(7, 5))
    for n, p, col in (("Gradient boosting", gb, ORANGE), ("Logistic regression", lr, BLUE)):
        rc, pc, ap = M.pr(yte, p); ax.plot(rc, pc, color=col, lw=2.2, label=f"{n}: AP {ap:.3f}")
    ax.axhline(yte.mean(), color=GREY, ls=":", label=f"base rate {yte.mean():.2f}"); ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.legend(); ax.grid(color=GREY, alpha=.15)
    ax.set_title("Precision-recall: the honest curve when positives are rare"); fig.tight_layout(); fig.savefig(FIG / "precision_recall.png"); plt.close(fig)
    # calibration
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], color=GREY, ls=":")
    for (n, c), col in zip(cal.items(), (BLUE, ORANGE)):
        ax.plot(c[0], c[1], "o-", color=col, lw=2, label=f"{n} (ECE {c[3]:.3f})")
    ax.set_xlabel("Predicted P(go)"); ax.set_ylabel("Share that actually went"); ax.legend(loc="upper left", fontsize=9); ax.grid(color=GREY, alpha=.15)
    ax.set_title("Reliability diagram, 2025"); fig.tight_layout(); fig.savefig(FIG / "calibration.png"); plt.close(fig)
    # CV designs
    fig, ax = plt.subplots(figsize=(9, 3.8)); names = list(res["cv"]); vals = [res["cv"][k][0] for k in names]
    cols = [CHALK, CHALK, ORANGE, BLUE]; y = np.arange(len(names))[::-1]
    ax.barh(y, vals, color=cols, height=.55); ax.set_yticks(y, names); ax.set_xlim(.5, 1.0)
    for yi, v in zip(y, vals):
        ax.text(v + .004, yi, f"{v:.3f}", va="center")
    ax.set_xlabel("AUC"); ax.set_title("Same model, four ways to test it"); fig.tight_layout(); fig.savefig(FIG / "cv_designs.png"); plt.close(fig)
    # learning curve + base-rate drift
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot([x for x, _ in lc], [v for _, v in lc], "o-", color=ORANGE, lw=2); a1.set_xscale("log"); a1.set_xlabel("Training plays"); a1.set_ylabel("Test AUC (2025)"); a1.set_title("Learning curve"); a1.grid(color=GREY, alpha=.15)
    g = res["go_rate_by_season"]; a2.bar(list(map(str, g)), list(g.values()), color=BLUE); a2.set_title("Coaches keep getting braver"); a2.set_ylabel("Share of fourth downs gone for")
    fig.tight_layout(); fig.savefig(FIG / "learning_and_drift.png"); plt.close(fig)

    (ROOT / "results.json").write_text(json.dumps(res, indent=2, default=float))
    for k in ("always_kick",):
        print(k, {x: res[k][x] for x in ("accuracy", "recall", "kappa", "auc")})
    for n in P:
        print(n, {x: res[n]["at_0.5"][x] for x in ("accuracy", "precision", "recall", "f1", "kappa", "auc", "average_precision", "brier")})
        print("   tuned", {x: res[n]["at_val_f1_threshold"][x] for x in ("threshold", "accuracy", "precision", "recall", "f1", "kappa")})
    for k in ("mcnemar_gb_vs_lr", "bootstrap_auc_gb_minus_lr", "calibration_ece", "calibration_in_the_large", "cv", "learning_curve"):
        print(k, res[k])


if __name__ == "__main__":
    main()
