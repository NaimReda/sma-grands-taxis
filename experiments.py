"""Compare les 3 scénarios sur plusieurs journées simulées et produit des graphiques.

Usage : python experiments.py --jours 30
Résultats : results/resultats.csv, results/resume.csv et results/*.png
"""
import argparse
import csv
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sim import config as C
from sim.qlearning import QLearner
from sim.world import World

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")

METRICS = [
    ("attente_moyenne_min", "Attente moyenne (min)"),
    ("taux_abandon", "Passagers perdus (%)"),
    ("profit_par_taxi_DH", "Profit par taxi et par jour (DH)"),
    ("remplissage_moyen", "Passagers par départ"),
    ("passagers_servis", "Passagers servis par jour"),
    ("trajets_a_vide", "Trajets à vide (Contract Net)"),
]


def load_q():
    path = os.path.join(HERE, "q_table.json")
    q = QLearner(C.Q_ALPHA, C.Q_GAMMA, epsilon=0.0)
    if os.path.exists(path):
        q.load(path)
    else:
        print("q_table.json absent : lancez d'abord train_qlearning.py")
    return q


def run(days=30, seed0=1):
    rows = []
    q = load_q()
    q.alpha = 0.0          # évaluation : la table Q n'est plus modifiée
    for sc in (1, 2, 3):
        for d in range(days):
            # mêmes graines pour les 3 scénarios -> mêmes passagers, comparaison équitable
            w = World(scenario=sc, seed=seed0 + d, q_learner=q)
            rows.append(w.run_day())
    return rows


def summarize(rows):
    out = []
    for sc in (1, 2, 3):
        sub = [r for r in rows if r["scenario"] == sc]
        line = {"scenario": C.SCENARIOS[sc]}
        for key, _ in METRICS:
            vals = [r[key] for r in sub]
            line[key] = round(st.mean(vals), 2)
            line[key + "_ecart_type"] = round(st.stdev(vals), 2) if len(vals) > 1 else 0
        out.append(line)
    return out


def plot(summary):
    colors = ["#9aa5b1", "#2b6cb0", "#0f766e"]
    names = ["Scénario 1\nrègle actuelle", "Scénario 2\nnégociation\n+ Contract Net", "Scénario 3\n+ Q-learning"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, (key, title) in zip(axes.flat, METRICS):
        means = [s[key] for s in summary]
        errs = [s[key + "_ecart_type"] for s in summary]
        bars = ax.bar(names, means, yerr=errs, color=colors, capsize=4)
        ax.set_title(title, fontsize=11)
        ax.tick_params(axis="x", labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        top = max(m + e for m, e in zip(means, errs)) or 1
        for b, m, e in zip(bars, means, errs):
            ax.text(b.get_x() + b.get_width() / 2, m + e + 0.02 * top, f"{m:.1f}", ha="center",
                    va="bottom", fontsize=9, fontweight="bold")
        ax.set_ylim(0, top * 1.15)
    fig.suptitle("Grands taxis Oujda : comparaison des 3 scénarios (moyenne ± écart-type)", fontsize=13)
    fig.tight_layout()
    path = os.path.join(OUT, "comparaison_scenarios.png")
    fig.savefig(path, dpi=150)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jours", type=int, default=30)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rows = run(args.jours)
    with open(os.path.join(OUT, "resultats.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    with open(os.path.join(OUT, "resume.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        print(s["scenario"])
        for key, title in METRICS:
            print(f"   {title:<36} {s[key]:>8} ± {s[key + '_ecart_type']}")
    print("Graphique :", plot(summary))
