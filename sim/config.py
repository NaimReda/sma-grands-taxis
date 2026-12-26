"""Paramètres de la simulation.

ATTENTION : les durées, prix et taux de demande sont des valeurs ILLUSTRATIVES
choisies pour la simulation. Ce ne sont pas des données officielles.
Vous pouvez les modifier ici.
"""

SEATS = 6                 # places dans un grand taxi
DAY_START = 6 * 60        # 06:00
DAY_END = 22 * 60         # 22:00

# Positions des villes sur la carte de l'interface (pixels)
CITIES = {
    "Nador":    (150, 150),
    "Berkane":  (450, 120),
    "Oujda":    (690, 360),
    "Taourirt": (200, 450),
}

# Lignes de grands taxis : (ville A, ville B, durée du trajet en minutes,
#                           prix par place en DH, nombre de taxis)
LINES = [
    ("Oujda", "Berkane", 50, 25, 5),
    ("Oujda", "Nador", 95, 50, 5),
    ("Oujda", "Taourirt", 80, 40, 4),
    ("Berkane", "Nador", 55, 30, 2),
]

# Demande de base (passagers par heure) pour chaque sens
BASE_DEMAND = {
    ("Oujda", "Berkane"): 12, ("Berkane", "Oujda"): 12,
    ("Oujda", "Nador"): 8,    ("Nador", "Oujda"): 8,
    ("Oujda", "Taourirt"): 8, ("Taourirt", "Oujda"): 8,
    ("Berkane", "Nador"): 5,  ("Nador", "Berkane"): 5,
}

HUB = "Oujda"


def demand_factor(minute, origin, dest):
    """Profil de la journée : le matin on va vers Oujda, le soir on en repart."""
    h = minute // 60
    if h < 7 or h >= 20:
        return 0.35
    if 7 <= h < 10:
        return 1.7 if dest == HUB else 0.6
    if 16 <= h < 19:
        return 1.7 if origin == HUB else 0.6
    return 0.9


# Comportement des passagers
MAX_WAIT_RANGE = (35, 100)       # patience en minutes avant d'abandonner
WILLINGNESS_RANGE = (0.0, 0.35)  # supplément de prix accepté au départ (0.2 = +20 %)
WILLINGNESS_PER_MIN = 0.004      # la disposition à payer augmente avec l'attente

# Économie des chauffeurs
FUEL_COST_PER_MIN = 0.7          # coût carburant par minute de route (DH)
WAIT_COST_PER_MIN = 0.3          # coût d'opportunité du chauffeur par minute d'attente

# Négociation (scénarios 2 et 3)
NEGO_MIN_PASSENGERS = 3          # pas de négociation sous ce nombre de passagers
NEGO_RESERVATION = 0.80          # le chauffeur accepte de partir s'il touche >= 80 % d'un taxi plein
NEGO_COOLDOWN = 6                # minutes entre deux négociations d'un même taxi
NEGO_RULE_WAIT = 25              # scénario 2 : négocier si le 1er passager attend depuis >= 25 min

# Contract Net (scénarios 2 et 3)
CNET_PERIOD = 10                 # le coordinateur vérifie l'équilibre toutes les 10 min
CNET_MIN_WAITING = 4             # passagers sans taxi pour déclencher un appel d'offres
CNET_MIN_TAXIS_OTHER_SIDE = 2    # taxis en file de l'autre côté

# Pannes (résilience). 0 = pas de panne spontanée : les résultats du rapport restent valables.
# Une panne peut toujours être provoquée avec le bouton « Panne » de l'interface.
PANNE_PROB_PER_MIN = 0.0         # probabilité par minute de route qu'un taxi chargé tombe en panne
REPAIR_TIME = 120                # minutes avant que le taxi en panne soit réparé
SECOURS_RETRY = 10               # le coordinateur relance l'appel d'offres si personne n'a répondu

# Q-learning (scénario 3)
Q_ALPHA = 0.1
Q_GAMMA = 0.98
Q_EPSILON_TRAIN = 0.2

SCENARIOS = {
    1: "1 · Règle actuelle (départ à 6)",
    2: "2 · Négociation + Contract Net",
    3: "3 · + Q-learning (quand négocier)",
}
