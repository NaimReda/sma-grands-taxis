"""Lance l'interface graphique (Flet).

Usage :
    python main.py                 # fenêtre de bureau, scénario 2 par défaut
    python main.py --scenario 3    # avec Q-learning (lancez d'abord train_qlearning.py)
    python main.py --web           # dans le navigateur (pratique pour la présentation)
"""
import argparse

from gui.app import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", type=int, default=2, choices=[1, 2, 3])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--web", action="store_true", help="ouvrir l'interface dans le navigateur")
    ap.add_argument("--port", type=int, default=8550, help="port utilisé avec --web")
    args = ap.parse_args()
    run(scenario=args.scenario, seed=args.seed, web=args.web, port=args.port)
