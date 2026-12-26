"""Mode pas à pas et scénarios guidés (pour expliquer le SMA étape par étape).

- `Stepper` fait avancer la simulation message par message et s'arrête sur les étapes
  « intéressantes ». Il saute les étapes répétées : le même message vers 6 passagers
  n'est expliqué qu'une fois.
- `GUIDED` : la liste des scénarios guidés. Chacun prépare une situation précise
  (par exemple un taxi avec 4 passagers qui attendent depuis 30 min), puis montre
  seulement les étapes de cette situation.
"""
import copy

from agents.taxi import TaxiAgent
from sim import config as C
from sim.qlearning import QLearner
from sim.world import World
from sma import acl
from sma.platform import Event

GUIDED_START = 11 * 60          # les scénarios guidés commencent à 11:00 (demande « normale »)


# ============================================================================ moteur pas à pas
class Stepper:
    def __init__(self, world, relevant, end=None, once_per_scenario=False):
        self.world = world
        self.platform = world.platform
        self.platform.trace = True
        self.relevant = relevant
        self.end = end or (lambda item: False)
        self.once_per_scenario = once_per_scenario
        self.gen = self.platform.deliver_steps()     # messages déjà en attente (préparation)
        self.current = None
        self.shown = []            # étapes affichées
        self.messages = []         # messages de la séquence (y compris les répétitions sautées)
        self.skipped = 0           # répétitions sautées depuis l'étape courante
        self.done = False
        self.ticks = 0
        self._sigs = {}
        self._sig_time = None

    # -------------------------------------------------------------- répétitions
    def _signature(self, item):
        if isinstance(item, Event):
            if item.kind not in ("ams", "df"):
                return None, None, None               # chaque décision est montrée
            ag = self.platform.ams.get(item.agent)
            cls = type(ag).__name__ if ag else ("PassengerAgent" if "Passager" in item.agent else item.agent)
            return ("ev", item.kind, cls, item.title), item.kind, item.kind
        m = item
        if m.performative == acl.PROPOSE and m.protocol == acl.PROTO_CONTRACT_NET:
            return None, None, None                   # chaque offre est montrée (coûts différents)
        snd = self.platform.ams.get(m.sender)
        rcv = self.platform.ams.get(m.receivers[0]) if m.receivers else None
        sig = ("msg", m.performative, m.protocol, m.content.get("event"), m.conversation_id,
               type(snd).__name__, type(rcv).__name__)
        return sig, m.sender, (m.receivers[0] if m.receivers else None)

    def _is_repeat(self, item):
        if not self.once_per_scenario and self._sig_time != self.platform.time:
            self._sigs, self._sig_time = {}, self.platform.time
        sig, s, r = self._signature(item)
        if sig is None:
            return False
        if sig in self._sigs:
            senders, receivers = self._sigs[sig]
            if self.once_per_scenario or s in senders or r in receivers:
                senders.add(s)
                receivers.add(r)
                return True
        self._sigs[sig] = ({s}, {r})
        return False

    # -------------------------------------------------------------- avancer
    def advance(self, tick_budget=1):
        """Avance jusqu'à la prochaine étape intéressante (renvoyée), ou s'arrête après
        `tick_budget` minutes simulées sans étape intéressante (renvoie None)."""
        if self.done:
            return None
        if self.current is not None and self.end(self.current):
            self.done = True
            self.current = None
            return None
        self.current = None
        self.skipped = 0
        spent = 0
        while True:
            if self.gen is None:
                if spent >= tick_budget or self.world.finished:
                    return None
                self.gen = self.platform.run_tick_steps()
                spent += 1
                self.ticks += 1
            try:
                item = next(self.gen)
            except StopIteration:
                self.gen = None
                continue
            if not self.relevant(item):
                continue
            if isinstance(item, acl.ACLMessage):
                self.messages.append(item)
            if self._is_repeat(item):
                if self.shown:
                    self.skipped += 1
                continue
            self.current = item
            self.shown.append(item)
            return item

    def finish_tick(self):
        """Termine proprement la minute en cours (quand on quitte le mode pas à pas)."""
        if self.gen is not None:
            for _ in self.gen:
                pass
            self.gen = None
        self.platform.trace = False
        self.platform.events.clear()


# ============================================================================ scénarios guidés
def _world(scenario, q=None, start=GUIDED_START):
    w = World(scenario, seed=7, q_learner=q, spawn=False, trace=True, start=start)
    return w


def _silent(w):
    """Délivre en silence les messages de préparation."""
    w.platform.settle()
    w.platform.events.clear()


def _head(w, city, dest):
    q = w.stations[city].taxi_queue[dest]
    return w.platform.ams.get(q[0]) if q else None


def _involves(item, names):
    if isinstance(item, Event):
        return item.agent in names
    return item.sender in names or any(r in names for r in item.receivers)


def _is_etat(item):
    return isinstance(item, acl.ACLMessage) and item.content.get("event") == "etat"


class Guided:
    def __init__(self, key, title, short, scenario, intro, outro, concepts):
        self.key = key
        self.title = title
        self.short = short
        self.scenario = scenario
        self.intro = intro
        self.outro = outro
        self.concepts = concepts

    def build(self, q_learner):
        """Renvoie (world, stepper)."""
        return getattr(self, "_build_" + self.key)(q_learner)

    # ------------------------------------------------------------------ 1. démarrage
    def _build_demarrage(self, q):
        w = _world(self.scenario, q, start=C.DAY_START)
        focus = {"Coordinateur", "Taxi-1"} | set(f"Station-{c}" for c in C.CITIES)

        def relevant(it):
            if isinstance(it, Event):
                return it.kind in ("ams", "df")
            return "Taxi-1" in [it.sender] + it.receivers

        def end(it):
            return isinstance(it, acl.ACLMessage) and it.content.get("event") == "tete-de-file"
        return w, Stepper(w, relevant, end, once_per_scenario=True)

    # ------------------------------------------------------------------ 2. réservation
    def _build_reservation(self, q):
        w = _world(self.scenario, q)
        _silent(w)
        p = w.add_passenger("Oujda", "Berkane", max_wait=90, willingness=0.2)

        def relevant(it):
            if isinstance(it, acl.ACLMessage) and it.content.get("passager") == p.name:
                return True
            return _involves(it, {p.name})

        def end(it):
            return isinstance(it, acl.ACLMessage) and it.content.get("event") == "embarque"
        return w, Stepper(w, relevant, end)

    # ------------------------------------------------------------------ 3. taxi plein
    def _build_plein(self, q):
        w = _world(self.scenario, q)
        _silent(w)
        taxi = _head(w, "Oujda", "Berkane")
        for _ in range(5):
            w.add_passenger("Oujda", "Berkane", max_wait=120, willingness=0.0, waited=10)
        _silent(w)
        p = w.add_passenger("Oujda", "Berkane", max_wait=120, willingness=0.0)
        names = {p.name, taxi.name}

        def relevant(it):
            if _is_etat(it):
                return False
            if isinstance(it, Event) and it.kind == "ams" and "supprime" in it.title:
                return True
            if isinstance(it, acl.ACLMessage) and it.content.get("event") == "tete-de-file":
                return it.sender == "Station-Oujda"
            if isinstance(it, acl.ACLMessage) and it.content.get("event") == "nouveau-passager":
                return it.content.get("passager") == p.name
            return _involves(it, names)

        def end(it):
            return (isinstance(it, acl.ACLMessage) and it.performative == acl.AGREE
                    and taxi.name in it.receivers and taxi.trips >= 1)
        return w, Stepper(w, relevant, end)

    # ------------------------------------------------------------------ 4. abandon
    def _build_abandon(self, q):
        w = _world(self.scenario, q)
        _silent(w)
        taxi = _head(w, "Berkane", "Nador")
        if taxi:
            taxi.depart()                          # le seul taxi part : personne pour charger
        _silent(w)
        p = w.add_passenger("Berkane", "Nador", max_wait=6, willingness=0.1)

        def relevant(it):
            return _involves(it, {p.name}) and not _is_etat(it)

        def end(it):
            return isinstance(it, Event) and it.kind == "ams" and it.agent == p.name and "supprime" in it.title
        return w, Stepper(w, relevant, end)

    # ------------------------------------------------------------------ 5/6. négociation
    def _nego(self, q, n, willingness, waited, success):
        w = _world(self.scenario, q)
        _silent(w)
        taxi = _head(w, "Oujda", "Nador")
        for _ in range(n):
            w.add_passenger("Oujda", "Nador", max_wait=150, willingness=willingness, waited=waited)
        _silent(w)
        names = {taxi.name}

        def relevant(it):
            if isinstance(it, Event):
                return it.agent == taxi.name and it.kind in ("decision", "q")
            if _is_etat(it):
                return False
            return _involves(it, names)

        def end(it):
            if not isinstance(it, acl.ACLMessage):
                return False
            if success:
                return it.content.get("event") == "depart" and it.sender == taxi.name \
                    and "prix" in it.content
            return it.performative == acl.REJECT_PROPOSAL and it.sender == taxi.name
        return w, Stepper(w, relevant, end)

    def _build_nego_ok(self, q):
        return self._nego(q, 4, 0.6, 30, True)

    def _build_nego_ko(self, q):
        return self._nego(q, 3, 0.0, 26, False)

    # ------------------------------------------------------------------ 7. Contract Net
    def _build_cnet(self, q):
        w = _world(self.scenario, q)
        _silent(w)
        while True:                                 # plus aucun taxi à Berkane vers Oujda
            t = _head(w, "Berkane", "Oujda")
            if t is None:
                break
            t.depart()
            _silent(w)
        for _ in range(5):
            w.add_passenger("Berkane", "Oujda", max_wait=200, willingness=0.1)
        _silent(w)
        oujda_queue = list(w.stations["Oujda"].taxi_queue["Berkane"])
        names = {"Coordinateur", "Station-Berkane", *oujda_queue}
        state = {"winner": None, "cfp": False}

        def relevant(it):
            if isinstance(it, Event):
                return it.kind == "coord"
            if _is_etat(it):
                return it.sender == "Station-Berkane" and not state["cfp"]
            if it.performative == acl.CFP:
                state["cfp"] = True
            if it.performative == acl.ACCEPT_PROPOSAL and it.protocol == acl.PROTO_CONTRACT_NET:
                state["winner"] = it.receivers[0]
            if it.sender == "Station-Berkane" and it.content.get("event") in ("embarque", "nouveau-passager"):
                return state["winner"] is not None
            if it.sender == "Station-Berkane":
                return state["winner"] in it.receivers
            return _involves(it, names - {"Station-Berkane"}) and it.content.get("event") != "tete-de-file"

        def end(it):
            return isinstance(it, acl.ACLMessage) and it.content.get("event") == "embarque" \
                and state["winner"] is not None
        return w, Stepper(w, relevant, end)

    # ------------------------------------------------------------------ 8. Q-learning
    def _build_qlearning(self, q):
        learner = QLearner(C.Q_ALPHA, C.Q_GAMMA, epsilon=0.0)
        learner.q = copy.deepcopy(q.q) if q else {}
        w = _world(3, learner)
        _silent(w)
        taxi = _head(w, "Oujda", "Nador")
        for _ in range(4):
            w.add_passenger("Oujda", "Nador", max_wait=150, willingness=0.6, waited=17)
        _silent(w)

        def relevant(it):
            if isinstance(it, Event):
                return it.agent == taxi.name and it.kind in ("q", "decision")
            if _is_etat(it):
                return False
            return _involves(it, {taxi.name})

        def end(it):
            return isinstance(it, Event) and it.kind == "q" and "mise à jour" in it.title \
                and taxi.trips >= 1
        return w, Stepper(w, relevant, end)

    # ------------------------------------------------------------------ 9. panne + secours
    def _build_panne(self, q):
        w = _world(self.scenario, q)
        _silent(w)
        taxi = _head(w, "Oujda", "Taourirt")
        for _ in range(6):
            w.add_passenger("Oujda", "Taourirt", max_wait=150, willingness=0.1)
        _silent(w)                                   # le taxi est plein : il part
        for _ in range(round(0.62 * taxi.duration)):
            w.step()
        w.platform.events.clear()
        names = {"Coordinateur", *(t.name for t in w.taxis if t.line_id == taxi.line_id)}
        w.force_breakdown(taxi)

        def relevant(it):
            if isinstance(it, Event):
                if it.kind == "ams" and "supprime" in it.title:
                    return True
                return it.kind in ("panne", "coord") or (it.kind == "decision" and it.agent in names)
            if _is_etat(it):
                return False
            if it.content.get("event") in ("tete-de-file",) or it.content.get("action") == "inscription":
                return False
            return _involves(it, names)

        def end(it):
            return isinstance(it, acl.ACLMessage) and it.content.get("resultat") == "secours-termine"
        return w, Stepper(w, relevant, end)


GUIDED = [
    Guided("demarrage", "Démarrage de la plateforme", "AMS, DF, inscription des taxis", 2,
           "La plateforme démarre à 06:00. On va voir les agents naître dans l'AMS, publier leurs "
           "services dans le DF (pages jaunes), puis un taxi s'inscrire dans la file de sa station.",
           "Les 16 taxis, les 4 stations et le coordinateur ont fait la même chose. Les agents ne se "
           "connaissent pas à l'avance : ils se trouvent grâce au DF.",
           "AMS · DF · REQUEST/AGREE"),
    Guided("reservation", "Arrivée d'un passager", "DF → REQUEST → AGREE → embarquement", 2,
           "Un passager arrive à la station d'Oujda et veut aller à Berkane.",
           "Le passager a trouvé la station dans le DF, a demandé une place (REQUEST), la station a "
           "accepté (AGREE) puis l'a placé dans le taxi en tête de file (INFORM).",
           "FIPA-Request · coordination par la station"),
    Guided("plein", "Taxi plein → départ → arrivée", "la règle actuelle (6 places)", 1,
           "Le taxi en tête de file vers Berkane a déjà 5 passagers. Un 6e passager arrive.",
           "C'est la règle actuelle des grands taxis : départ seulement à 6. Le taxi décide seul "
           "(agent réactif), paie le carburant, puis se réinscrit à Berkane.",
           "Décision réactive · cycle de vie"),
    Guided("abandon", "Passager impatient (abandon)", "CANCEL puis doDelete", 2,
           "À Berkane, il n'y a plus de taxi vers Nador. Un passager arrive ; sa patience est de 6 min.",
           "Le passager est autonome : il a son propre but (partir) et sa propre limite (patience). "
           "Quand plusieurs passagers attendent sans taxi, le coordinateur réagit (voir le Contract Net).",
           "Autonomie · CANCEL · AMS"),
    Guided("nego_ok", "Négociation réussie", "départ anticipé à 4 passagers", 2,
           "Un taxi vers Nador a 4 passagers qui attendent depuis 30 min. Ils acceptent de payer un "
           "peu plus pour partir tout de suite.",
           "Négociation : le chauffeur propose (PROPOSE), chaque passager décide selon son prix "
           "maximum (ACCEPT/REJECT), puis le chauffeur décide selon son seuil (80 % d'un taxi plein).",
           "Négociation · PROPOSE / ACCEPT"),
    Guided("nego_ko", "Négociation échouée", "les passagers refusent le prix", 2,
           "Un taxi vers Nador a 3 passagers qui attendent depuis 26 min. Ils ne veulent pas payer plus.",
           "Les passagers refusent (REJECT_PROPOSAL avec leur prix maximum). Le total ne couvre pas "
           "le minimum du chauffeur : il continue d'attendre et pourra renégocier plus tard.",
           "Négociation · REJECT_PROPOSAL"),
    Guided("cnet", "Contract Net : rééquilibrage", "taxi envoyé à vide vers Berkane", 2,
           "À Berkane, 5 passagers attendent un taxi vers Oujda, mais il n'y a plus de taxi. À Oujda, "
           "plusieurs taxis attendent. Le coordinateur va le remarquer.",
           "Contract Net : perception (INFORM état), appel d'offres (CFP), offres (PROPOSE/REFUSE), "
           "attribution au moins cher (ACCEPT/REJECT), exécution puis résultat (INFORM).",
           "Coordination · Contract Net"),
    Guided("qlearning", "Q-learning : quand négocier ?", "le taxi apprend à décider", 3,
           "Même situation qu'une négociation, mais le taxi décide avec sa table Q (scénario 3). "
           "Il regarde son état chaque minute et choisit ATTENDRE ou NÉGOCIER.",
           "Le taxi a choisi l'action de plus grande valeur Q, puis a mis à jour la table avec la "
           "récompense (revenu du trajet − coûts d'attente).",
           "Apprentissage par renforcement"),
    Guided("panne", "Panne d'un taxi + secours", "résilience par Contract Net", 2,
           "Un taxi plein roule d'Oujda vers Taourirt. Il va tomber en panne vers 60 % du trajet.",
           "Résilience : aucune panne n'a été programmée à l'avance. Le taxi signale, le coordinateur "
           "lance un Contract Net, le taxi le plus rapide gagne, récupère les passagers et les livre.",
           "Résilience · Contract Net"),
]
