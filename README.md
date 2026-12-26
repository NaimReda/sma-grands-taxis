# 🚖 SMA : coordination des grands taxis interurbains (Oujda)

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![Flet](https://img.shields.io/badge/Interface-Flet%201.1-02569B)
![FIPA-ACL](https://img.shields.io/badge/Messages-FIPA--ACL-6B46C1)
![Q-learning](https://img.shields.io/badge/Apprentissage-Q--learning-0F766E)

Simulation multi-agents des grands taxis de la région de l'Oriental (Oujda, Berkane, Nador, Taourirt).
Les taxis, les passagers, les stations et un coordinateur s'échangent des messages FIPA-ACL pour négocier
les départs, rééquilibrer les villes par Contract Net et apprendre quand négocier par Q-learning.

**Résultat principal** (30 journées simulées, scénario 2 comparé à la règle actuelle) :
**46 % de passagers perdus en moins** et **28 % de profit en plus par taxi**.

![Interface : carte des stations, sniffer FIPA-ACL et diagramme de séquence](docs/images/interface.jpg)

Mini-projet du module **Systèmes Multi-Agents**, Master IA & Science des Données (IASD), Faculté des Sciences d'Oujda, 2026–2027.
Réalisé par **Reda Naim**, encadré par **Pr. Asmae Bengag**. 📊 [Présentation (PowerPoint)](docs/presentation.pptx)

## 1. Le problème

Dans une station de grands taxis, le taxi **ne part que lorsque ses 6 places sont vendues**.
Conséquences :
- les passagers attendent longtemps (le soir, ou vers les destinations peu demandées), et beaucoup abandonnent ;
- les taxis s'accumulent dans une ville pendant qu'une autre ville n'en a plus (déséquilibre matin/soir).

**Question :** des agents autonomes qui **négocient** et se **coordonnent** peuvent-ils réduire
les passagers perdus tout en augmentant le revenu des chauffeurs ?

Domaine : véhicules intelligents / smart city.

## 2. Les agents

| Agent | Rôle | Interactions |
|---|---|---|
| **PassagerAgent** | Arrive à la station (loi de Poisson), réserve une place, accepte ou refuse un prix, abandonne s'il attend trop | REQUEST, ACCEPT/REJECT_PROPOSAL, CANCEL |
| **TaxiAgent** | Attend en file, charge des passagers, décide de **négocier un départ anticipé**, répond aux appels d'offres | PROPOSE, ACCEPT/REJECT_PROPOSAL, REFUSE, INFORM |
| **StationAgent** (×4) | Gère la file des taxis et la file des passagers pour chaque destination | AGREE, INFORM |
| **CoordinateurAgent** | Surveille l'équilibre entre les villes et lance un **Contract Net** pour envoyer un taxi à vide là où il manque ; organise le **secours** d'un taxi en panne | CFP, ACCEPT/REJECT_PROPOSAL |

Au total environ 120 agents vivants à un instant donné (16 taxis, 4 stations, 1 coordinateur et ~100 passagers qui naissent et disparaissent).

## 3. Coordination, communication, décision

- **Communication :** messages **FIPA-ACL** (performatif, émetteur, destinataires, protocole, conversation-id), voir `sma/acl.py`.
- **Plateforme :** mini-plateforme inspirée de **JADE** (`sma/platform.py`) : **AMS** (cycle de vie des agents), **DF** (pages jaunes : les stations publient le service `station`, les taxis le service `taxi`), **ACC** (transport des messages + journal = sniffer), **Behaviours** (`CyclicBehaviour` pour les messages, `TickerBehaviour` pour les actions périodiques).
- **Négociation (passagers ↔ taxi) :** le taxi en tête de file propose `prix = prix normal × 6 / k` (k = passagers à bord).
  Chaque passager accepte ou refuse en donnant son prix maximum (qui augmente avec l'attente).
  Le taxi part si le total atteint 80 % d'un taxi plein, sinon il attend.
- **Contract Net (coordinateur ↔ taxis) :** si une ville a ≥ 4 passagers sans taxi et que l'autre bout de la ligne a ≥ 2 taxis en file,
  le coordinateur envoie un **CFP** ; chaque taxi répond **PROPOSE** (coût = carburant − temps d'attente évité) ou **REFUSE** ;
  le coordinateur accepte la proposition au plus faible coût.
- **Décision par apprentissage (Q-learning) :** dans le scénario 3, le taxi apprend **quand** négocier.
  État = (passagers à bord, attente du 1er passager, demande actuelle), actions = ATTENDRE / NÉGOCIER,
  récompense = revenu au départ − coût d'attente − pénalité si un passager abandonne.
  La table Q est partagée par tous les taxis (apprentissage centralisé, exécution décentralisée).
- **Résilience (panne d'un taxi) :** un taxi en panne sur la route prévient ses passagers et le coordinateur (INFORM).
  Le coordinateur lance un **Contract Net de secours** vers les taxis libres de la ligne (aux deux bouts).
  Chaque taxi propose son **temps de livraison** ; le plus rapide gagne, rejoint le taxi en panne,
  récupère les passagers (INFORM transfert) et les emmène à destination.
  Par défaut il n'y a pas de panne spontanée (`PANNE_PROB_PER_MIN = 0` dans `sim/config.py`),
  donc les résultats ci-dessous ne changent pas ; une panne se provoque avec le bouton **Panne**.

## 4. Les trois scénarios

1. **Règle actuelle :** départ uniquement à 6 passagers, pas de coordination.
2. **Négociation + Contract Net :** règle fixe (négocier si ≥ 3 passagers et le 1er attend depuis ≥ 25 min).
3. **+ Q-learning :** même chose, mais le moment de la négociation est appris.

## 5. Installation et lancement

```bash
git clone https://github.com/NaimReda/sma-grands-taxis.git
cd sma-grands-taxis
pip install -r requirements.txt    # installe Flet (interface) et matplotlib
python main.py                     # interface graphique dans une fenêtre (scénario 2)
python main.py --web               # la même interface dans le navigateur
python main.py --scenario 3        # avec Q-learning
python train_qlearning.py --jours 300   # ré-entraîner la table Q (q_table.json fourni)
python experiments.py --jours 30        # comparer les scénarios -> dossier results/
```

> **Interface en Flet** (Python + Flutter) : boutons, cartes et textes nets à toutes les tailles d'écran ;
> l'interface s'agrandit ou se réduit avec la fenêtre. Au tout premier lancement, Flet télécharge
> son lecteur de bureau (connexion internet nécessaire une seule fois). Le mode `--web` fonctionne
> ensuite sans internet (pratique pour une salle de soutenance).
> Le dossier `assets/fonts` contient les polices Geist et Roboto (licence libre SIL OFL 1.1).

**Raccourcis de l'interface :** `ESPACE` lancer/pause · `+`/`-` vitesse · `1` `2` `3` scénario · `R` recommencer · `F` filtre du sniffer
· `S` pas à pas · `G` scénarios guidés · `→` étape suivante · `P` provoquer une panne · `Échap` quitter le pas à pas.
Survolez un taxi avec la souris pour voir son état.

### Mode pas à pas et scénarios guidés (pour la présentation)

- **Pas à pas** : la simulation s'arrête à **chaque message important**. Une carte explique l'étape
  (qui envoie quoi à qui, pourquoi, et quelle notion du cours est illustrée), une flèche animée relie
  l'émetteur et le destinataire sur la carte, et le diagramme de séquence se construit message par message.
  Bouton **Suivant** (ou `→` / `ESPACE`) pour avancer, **Auto** pour avancer seul toutes les 4 s.
  Entre deux étapes, la simulation avance vite (les taxis roulent).
- **Scénarios guidés** : 9 situations préparées, chacune avec une introduction et une conclusion :

| # | Scénario | Notions du cours |
|---|---|---|
| 1 | Démarrage de la plateforme | AMS, DF, REQUEST / AGREE |
| 2 | Arrivée d'un passager | DF, protocole FIPA-Request |
| 3 | Taxi plein → départ → arrivée | décision réactive, cycle de vie |
| 4 | Passager impatient (abandon) | autonomie, CANCEL, doDelete |
| 5 | Négociation réussie | PROPOSE / ACCEPT_PROPOSAL |
| 6 | Négociation échouée | REJECT_PROPOSAL, contre-proposition |
| 7 | Contract Net : rééquilibrage | perception, CFP, PROPOSE, attribution |
| 8 | Q-learning : quand négocier ? | état, valeurs Q, choix, mise à jour |
| 9 | Panne d'un taxi + secours | résilience par Contract Net |

Les étapes répétées (le même message vers 6 passagers) ne sont expliquées qu'une fois.

| Négociation réussie (scénario guidé 5) | Contract Net (scénario guidé 7) |
|---|---|
| ![Négociation réussie](docs/images/negociation.jpg) | ![Contract Net de rééquilibrage](docs/images/contract-net.jpg) |

![Panne d'un taxi et secours](docs/images/panne-secours.jpg)

L'interface montre :
- la **carte** : taxis en file et en route (blanc = vide, orange = en chargement, vert = plein, gris = trajet à vide), cercle jaune = négociation en cours, lignes violettes = messages Contract Net ;
- les **statistiques** en direct et l'état de l'AMS, du DF et de l'ACC ;
- le **sniffer** : les derniers messages FIPA-ACL, colorés par performatif ;
- le **diagramme de séquence** de la dernière négociation ou du dernier Contract Net ;
- un taxi en panne est **rouge** avec l'étiquette PANNE ; le taxi de secours est entouré en **violet**.

## 6. Résultats (30 journées simulées, mêmes passagers dans les 3 scénarios)

Voir `results/resume.csv` et `results/comparaison_scenarios.png`.

| Indicateur (moyenne ± écart-type) | Scénario 1 | Scénario 2 | Scénario 3 |
|---|---|---|---|
| Passagers perdus | 31,6 % ± 3,4 | 17,1 % ± 2,2 | 16,8 % ± 2,0 |
| Passagers servis / jour | 613 ± 35 | 749 ± 33 | 754 ± 32 |
| Profit par taxi / jour | 1 052 DH ± 56 | 1 342 DH ± 66 | 1 355 DH ± 64 |
| Attente moyenne des passagers servis | 26,8 min | 26,6 min | 26,5 min |
| Passagers par départ | 6,0 | 5,25 | 5,17 |

**Lecture :** la négociation et le Contract Net réduisent fortement les passagers perdus et augmentent le profit des chauffeurs
(plus de départs, même avec des taxis un peu moins remplis). Le Q-learning n'apporte qu'un petit gain supplémentaire,
du même ordre que l'écart-type : la règle fixe du scénario 2 est déjà proche de ce que l'agent apprend.

![Comparaison des trois scénarios](results/comparaison_scenarios.png)

## 7. Limites

- Les **paramètres** (demande, prix, durées, patience) sont **illustratifs**, pas mesurés sur le terrain (`sim/config.py`).
- Simulation à temps discret (1 tick = 1 minute) ; pas de trafic routier. Les pannes ne sont pas spontanées par défaut (bouton ou scénario guidé).
- Le passager ne choisit pas entre plusieurs taxis ou le bus ; un abandon est simplement compté comme passager perdu.
- Le Q-learning est tabulaire avec un état simplifié (60 états).

## 8. Structure du code

```
sma/acl.py           messages FIPA-ACL et performatifs
sma/platform.py      AMS, DF, ACC, Agent, Behaviours, Platform
agents/passenger.py  PassagerAgent
agents/taxi.py       TaxiAgent (négociation, Contract Net participant, Q-learning)
agents/station.py    StationAgent
agents/coordinator.py CoordinateurAgent (Contract Net : rééquilibrage et secours)
sim/config.py        paramètres
sim/world.py         création des agents, demande, indicateurs
sim/qlearning.py     Q-learning tabulaire
sim/explain.py       explication de chaque message / événement (mode pas à pas)
sim/guided.py        moteur pas à pas + les 9 scénarios guidés
gui/app.py           interface Flet (carte, sniffer, diagramme, mode pas à pas)
assets/fonts/        polices de l'interface
docs/                présentation et captures d'écran
main.py · train_qlearning.py · experiments.py
```
