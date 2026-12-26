"""Q-learning tabulaire partagé par les taxis (scénario 3).

Décision du taxi en tête de file, à chaque minute :
    action 0 = ATTENDRE   (espérer un taxi plein)
    action 1 = NÉGOCIER   (proposer aux passagers de partir maintenant)

État = (passagers à bord 1..5, attente du 1er passager [4 niveaux], demande actuelle [3 niveaux])

La table Q est partagée par tous les taxis : apprentissage centralisé,
exécution décentralisée (chaque taxi décide seul avec sa propre observation).
"""
import json
import random

WAIT, NEGOTIATE = 0, 1
ACTIONS = ["ATTENDRE", "NÉGOCIER"]


def wait_bucket(minutes):
    if minutes < 10:
        return 0
    if minutes < 20:
        return 1
    if minutes < 35:
        return 2
    return 3


def demand_bucket(rate_per_hour):
    if rate_per_hour < 6:
        return 0
    if rate_per_hour < 12:
        return 1
    return 2


class QLearner:
    def __init__(self, alpha=0.1, gamma=0.98, epsilon=0.0, seed=0):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q = {}
        self.rng = random.Random(seed)
        self.updates = 0

    def values(self, state):
        return self.q.setdefault(state, [0.0, 0.0])

    def choose(self, state, allowed=(WAIT, NEGOTIATE)):
        if len(allowed) == 1:
            return allowed[0]
        if self.rng.random() < self.epsilon:
            return self.rng.choice(list(allowed))
        v = self.values(state)
        return max(allowed, key=lambda a: v[a])

    def update(self, s, a, r, s_next=None):
        """Q(s,a) <- Q(s,a) + alpha * (r + gamma * max Q(s',.) - Q(s,a))."""
        v = self.values(s)
        target = r if s_next is None else r + self.gamma * max(self.values(s_next))
        v[a] += self.alpha * (target - v[a])
        self.updates += 1

    def save(self, path):
        data = {"|".join(map(str, k)): v for k, v in self.q.items()}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)

    def load(self, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.q = {tuple(int(x) for x in k.split("|")): v for k, v in data.items()}
        return self
