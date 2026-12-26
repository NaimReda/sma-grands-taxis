"""Entraîne la politique Q-learning des taxis (scénario 3) sur plusieurs journées simulées.

Usage : python train_qlearning.py --jours 300
Résultat : q_table.json (chargé automatiquement par l'interface et les expériences).
"""
import argparse
import os

from sim import config as C
from sim.qlearning import ACTIONS, QLearner
from sim.world import World

HERE = os.path.dirname(os.path.abspath(__file__))


def train(days=300, seed0=1000, verbose=True):
    learner = QLearner(C.Q_ALPHA, C.Q_GAMMA, epsilon=C.Q_EPSILON_TRAIN, seed=seed0)
    history = []
    for d in range(days):
        learner.epsilon = max(0.02, C.Q_EPSILON_TRAIN * (1 - d / days))   # décroissance de epsilon
        w = World(scenario=3, seed=seed0 + d, q_learner=learner)
        s = w.run_day()
        history.append(s)
        if verbose and (d + 1) % 50 == 0:
            last = history[-50:]
            avg = lambda k: sum(x[k] for x in last) / len(last)
            print(f"jour {d + 1:4d} | eps={learner.epsilon:.2f} | attente={avg('attente_moyenne_min'):.1f} min"
                  f" | abandons={avg('taux_abandon'):.1f} % | profit/taxi={avg('profit_par_taxi_DH'):.0f} DH")
    return learner, history


def describe(learner):
    print("\nPolitique apprise (passagers à bord, attente du 1er passager, demande) -> action")
    labels_w = ["<10 min", "10-20", "20-35", ">35"]
    labels_d = ["faible", "moyenne", "forte"]
    for k in range(C.NEGO_MIN_PASSENGERS, C.SEATS):
        for wb in range(4):
            row = []
            for db in range(3):
                v = learner.q.get((k, wb, db))
                row.append("   ?    " if v is None else f"{ACTIONS[0 if v[0] >= v[1] else 1]:<8}")
            print(f"  {k} passagers, attente {labels_w[wb]:<8}: " + " | ".join(
                f"{labels_d[i]}={row[i]}" for i in range(3)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jours", type=int, default=300)
    args = ap.parse_args()
    learner, _ = train(args.jours)
    learner.epsilon = 0.0
    path = os.path.join(HERE, "q_table.json")
    learner.save(path)
    describe(learner)
    print(f"\nTable Q enregistrée : {path} ({len(learner.q)} états, {learner.updates} mises à jour)")
