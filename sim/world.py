"""Le monde simulé : création des agents, arrivée des passagers, indicateurs."""
import math
import random

from agents.coordinator import CoordinatorAgent
from agents.passenger import PassengerAgent
from agents.station import StationAgent
from agents.taxi import TaxiAgent
from sim import config as C
from sim.qlearning import QLearner
from sma.platform import Platform


class Metrics:
    def __init__(self):
        self.served_n = 0
        self.wait_total = 0
        self.waits = []
        self.abandons = 0
        self.departures = 0
        self.full_departures = 0
        self.nego_departures = 0
        self.seats_sold = 0
        self.revenue = 0.0
        self.empty_trips = 0
        self.nego_attempts = 0
        self.nego_success = 0
        self.cnet_calls = 0
        self.cnet_awards = 0
        self.q_choices = [0, 0]
        self.breakdowns = 0
        self.rescues = 0
        self.rescued_passengers = 0
        self.wait_series = []        # (minute, attente moyenne cumulée)

    def served(self, p):
        w = p.waited()
        self.served_n += 1
        self.wait_total += w
        self.waits.append(w)

    def abandon(self, p):
        self.abandons += 1

    def departure(self, taxi, k, revenue, negotiated):
        self.departures += 1
        self.seats_sold += k
        self.revenue += revenue
        if k >= C.SEATS:
            self.full_departures += 1
        if negotiated:
            self.nego_departures += 1

    def empty_trip(self, taxi):
        self.empty_trips += 1

    def nego_started(self):
        self.nego_attempts += 1

    def nego_result(self, ok):
        if ok:
            self.nego_success += 1

    def cnet_launched(self):
        self.cnet_calls += 1

    def cnet_awarded(self):
        self.cnet_awards += 1

    def breakdown(self):
        self.breakdowns += 1

    def rescue_done(self, k):
        self.rescues += 1
        self.rescued_passengers += k

    def q_decision(self, a):
        self.q_choices[a] += 1

    @property
    def avg_wait(self):
        return self.wait_total / self.served_n if self.served_n else 0.0

    @property
    def abandon_rate(self):
        total = self.served_n + self.abandons
        return self.abandons / total if total else 0.0


class World:
    def __init__(self, scenario=1, seed=1, q_learner=None, fast_mode=False,
                 spawn=True, trace=False, start=None):
        self.scenario = scenario
        self.rng = random.Random(seed)
        self.rng_panne = random.Random(seed + 999)   # séparé : ne change pas l'arrivée des passagers
        self.spawn = spawn                           # False : pas de passagers aléatoires (scénarios guidés)
        self.lines = list(C.LINES)
        self.metrics = Metrics()
        self.q = q_learner or QLearner(C.Q_ALPHA, C.Q_GAMMA, epsilon=0.0, seed=seed)
        self.counter = 0
        self.platform = Platform(self)
        self.platform.time = C.DAY_START if start is None else start
        self.platform.trace = trace
        self.fast_mode = fast_mode
        self._prices = {}
        for a, b, dur, price, n in self.lines:
            self._prices[(a, b)] = self._prices[(b, a)] = price
        self._build()

    # ------------------------------------------------------------------ construction
    def _build(self):
        p = self.platform
        self.coordinator = p.create_agent(CoordinatorAgent, "Coordinateur")
        dests = {city: [] for city in C.CITIES}
        for a, b, *_ in self.lines:
            dests[a].append(b)
            dests[b].append(a)
        self.stations = {}
        for city, ds in dests.items():
            self.stations[city] = p.create_agent(StationAgent, f"Station-{city}", city, ds)
        self.taxis = []
        n = 0
        for line in self.lines:
            a, b, dur, price, count = line
            for i in range(count):
                n += 1
                start = a if i % 2 == 0 else b
                self.taxis.append(p.create_agent(TaxiAgent, f"Taxi-{n}", line, start))
        if not p.trace:
            p.settle()          # premier tour de messages (inscriptions dans les files)

    # ------------------------------------------------------------------ demande
    def price(self, origin, dest):
        return self._prices[(origin, dest)]

    def duration(self, origin, dest):
        for a, b, dur, *_ in self.lines:
            if {a, b} == {origin, dest}:
                return dur
        return 60

    def current_rate(self, origin, dest, minute=None):
        minute = self.platform.time if minute is None else minute
        return C.BASE_DEMAND[(origin, dest)] * C.demand_factor(minute, origin, dest)

    def _poisson(self, lam):
        L, k, p = math.exp(-lam), 0, 1.0
        while True:
            p *= self.rng.random()
            if p < L:
                return k
            k += 1

    def add_passenger(self, origin, dest, max_wait=100, willingness=0.2, waited=0):
        """Crée un passager à la main (scénarios guidés). `waited` = minutes déjà attendues."""
        self.counter += 1
        p = self.platform.create_agent(PassengerAgent, f"Passager-{self.counter}", origin, dest,
                                       max_wait, willingness)
        p.arrival -= waited
        return p

    def force_breakdown(self, taxi=None):
        """Provoque la panne d'un taxi chargé en route (bouton « Panne » de l'interface)."""
        if taxi is None:
            cands = [t for t in self.taxis if t.can_break()]
            if not cands:
                return None
            taxi = self.rng_panne.choice(cands)
        taxi.break_down()
        return taxi

    def before_tick(self):
        t = self.platform.time
        if C.PANNE_PROB_PER_MIN > 0:
            for taxi in self.taxis:
                if taxi.can_break() and self.rng_panne.random() < C.PANNE_PROB_PER_MIN:
                    taxi.break_down()
        if not self.spawn:
            return
        if t >= C.DAY_END - 30:          # plus de nouveaux passagers 30 min avant la fin
            return
        for (o, d) in C.BASE_DEMAND:
            for _ in range(self._poisson(self.current_rate(o, d) / 60.0)):
                self.counter += 1
                self.platform.create_agent(
                    PassengerAgent, f"Passager-{self.counter}", o, d,
                    self.rng.randint(*C.MAX_WAIT_RANGE),
                    round(self.rng.uniform(*C.WILLINGNESS_RANGE), 2))

    def after_tick(self):
        t = self.platform.time
        if t % 10 == 0:
            self.metrics.wait_series.append((t, self.metrics.avg_wait))

    # ------------------------------------------------------------------ exécution
    @property
    def finished(self):
        return self.platform.time >= C.DAY_END

    def step(self):
        if not self.finished:
            self.platform.run_tick()

    def run_day(self):
        while not self.finished:
            self.platform.run_tick()
        return self.summary()

    def summary(self):
        m = self.metrics
        profit = sum(t.revenue - t.fuel for t in self.taxis)
        waiting_now = sum(1 for a in self.platform.ams.agents.values()
                          if isinstance(a, PassengerAgent) and a.state != "route")
        return {
            "scenario": self.scenario,
            "passagers_servis": m.served_n,
            "abandons": m.abandons,
            "taux_abandon": round(100 * m.abandon_rate, 1),
            "attente_moyenne_min": round(m.avg_wait, 1),
            "departs": m.departures,
            "departs_pleins": m.full_departures,
            "departs_negocies": m.nego_departures,
            "remplissage_moyen": round(m.seats_sold / m.departures, 2) if m.departures else 0,
            "trajets_a_vide": m.empty_trips,
            "revenu_total_DH": round(m.revenue),
            "profit_par_taxi_DH": round(profit / len(self.taxis)),
            "negociations": m.nego_attempts,
            "negociations_reussies": m.nego_success,
            "contract_net_lances": m.cnet_calls,
            "contract_net_attribues": m.cnet_awards,
            "encore_en_attente_22h": waiting_now,
            "pannes": m.breakdowns,
            "secours_reussis": m.rescues,
            "passagers_secourus": m.rescued_passengers,
            "messages_ACL": self.platform.acc.total,
        }


def clock(minute):
    return f"{minute // 60:02d}:{minute % 60:02d}"
