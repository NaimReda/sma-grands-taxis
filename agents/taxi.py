"""Agent Taxi : attend en file, charge des passagers, négocie un départ anticipé,
répond aux appels d'offres (Contract Net) du coordinateur, apprend (Q-learning)
et peut tomber en panne ou aller secourir un taxi en panne (résilience)."""
import math

from sma.acl import (ACLMessage, ACCEPT_PROPOSAL, CFP, INFORM, PROPOSE, REFUSE,
                     REJECT_PROPOSAL, REQUEST, PROTO_CONTRACT_NET, PROTO_NEGOCIATION,
                     PROTO_SECOURS)
from sma.platform import Agent
from sim import config as C
from sim.qlearning import ACTIONS, NEGOTIATE, WAIT, demand_bucket, wait_bucket


class TaxiAgent(Agent):
    def __init__(self, name, platform, line, start_city):
        super().__init__(name, platform)
        self.a, self.b, self.duration, self.price, _ = line
        self.line_id = f"{self.a}-{self.b}"
        self.at = start_city                 # ville actuelle (ou ville de départ si en route)
        self.dest = self.other(start_city)
        self.state = "file"                  # file | route | panne
        self.passengers = []
        self.is_head = False
        # segment parcouru sur la route : de seg_from vers seg_to, position p0 -> p1
        # (0 = seg_from, 1 = seg_to) entre les minutes t0 et t1
        self.seg = None
        self.trip_empty = False
        self.cooldown_until = 0
        self.nego = None                     # négociation en cours
        self.cnet = None                     # (coordinateur, conversation) si trajet à vide accepté
        self.q_prev = None                   # [état, action, récompense cumulée] pour le Q-learning
        self.revenue = 0.0
        self.fuel = 0.0
        self.trips = 0
        # panne / secours
        self.broken_until = None
        self.mission = None                  # None | approche | attente | secours
        self.rescue = None                   # infos de la mission de secours

    def other(self, city):
        return self.b if city == self.a else self.a

    # ------------------------------------------------------------------ cycle de vie
    def setup(self):
        self.platform.df.register(self.name, "taxi", ligne=self.line_id, station=self.at)
        self.join_queue()
        self.add_ticker(1, self.on_tick)

    def station_of(self, city):
        return self.platform.df.search("station", city=city)[0][0]

    def coordinator(self):
        found = self.platform.df.search("coordination")
        return found[0][0] if found else None

    def join_queue(self):
        self.state = "file"
        self.is_head = False
        self.seg = None
        self.platform.df.modify(self.name, "taxi", station=self.at)
        self.send(ACLMessage(REQUEST, [self.station_of(self.at)],
                             {"action": "inscription", "dest": self.dest}))

    # ------------------------------------------------------------------ chaque minute
    def on_tick(self):
        if self.state == "panne":
            if self.now >= self.broken_until:
                self.repaired()
            return
        if self.state == "route":
            if self.now >= self.seg[5]:
                if self.mission == "approche":
                    self.reach_broken()
                elif self.mission == "attente":
                    pass                             # attend le transfert des passagers
                else:
                    self.arrive()
            return
        if self.nego and self.now > self.nego["start"]:
            self.conclude_negotiation()          # délai de réponse dépassé
        if not self.is_head or not self.passengers or self.nego:
            return
        scenario = self.world.scenario
        if scenario == 2:
            if (len(self.passengers) >= C.NEGO_MIN_PASSENGERS and self.now >= self.cooldown_until
                    and self.oldest_wait() >= C.NEGO_RULE_WAIT):
                self.platform.note(
                    "decision", self.name, "décide de négocier (règle fixe, scénario 2)",
                    f"{len(self.passengers)} passagers ≥ {C.NEGO_MIN_PASSENGERS} et le premier attend depuis "
                    f"{self.oldest_wait()} min ≥ {C.NEGO_RULE_WAIT} min → le taxi lance une négociation.")
                self.start_negotiation()
        elif scenario == 3:
            self.q_decide()

    def oldest_wait(self):
        waits = [self.now - p.arrival for p in self.passenger_agents()]
        return max(waits) if waits else 0

    def passenger_agents(self):
        ams = self.platform.ams
        return [ams.get(p) for p in self.passengers if ams.get(p) is not None]

    # ------------------------------------------------------------------ Q-learning (scénario 3)
    def q_state(self):
        rate = self.world.current_rate(self.at, self.dest)
        return (len(self.passengers), wait_bucket(self.oldest_wait()), demand_bucket(rate))

    def q_decide(self):
        learner = self.world.q
        s = self.q_state()
        if self.q_prev is not None:
            ps, pa, pr = self.q_prev
            self._q_update(ps, pa, pr, s)
        can_nego = len(self.passengers) >= C.NEGO_MIN_PASSENGERS and self.now >= self.cooldown_until
        a = learner.choose(s, (WAIT, NEGOTIATE) if can_nego else (WAIT,))
        k = len(self.passengers)
        # récompense d'attente : coût du chauffeur + inconfort des passagers
        r = -(C.WAIT_COST_PER_MIN + 0.05 * k) if a == WAIT else 0.0
        self.q_prev = [s, a, r]
        self.world.metrics.q_decision(a)
        v = learner.values(s)
        why = ("" if can_nego else " (négocier impossible : moins de 3 passagers ou délai entre deux négociations)")
        self.platform.note(
            "q", self.name, f"Q-learning : choisit {ACTIONS[a]}",
            f"Perception : état s = (passagers={s[0]}, attente niveau {s[1]} [{self.oldest_wait()} min], "
            f"demande niveau {s[2]}). Table Q : Q(s, ATTENDRE) = {v[0]:.2f}, Q(s, NÉGOCIER) = {v[1]:.2f}. "
            f"Le taxi prend l'action de plus grande valeur → {ACTIONS[a]}{why}.",
            state=s, q=list(v), action=a)
        if a == NEGOTIATE:
            self.start_negotiation()

    def _q_update(self, s, a, r, s_next):
        learner = self.world.q
        old = learner.values(s)[a]
        learner.update(s, a, r, s_next)
        new = learner.values(s)[a]
        target = "r" if s_next is None else "r + γ·max Q(s')"
        self.platform.note(
            "q", self.name, "Q-learning : mise à jour de la table",
            f"Q(s,a) ← Q(s,a) + α·({target} − Q(s,a)) avec s = {s}, a = {ACTIONS[a]}, r = {r:.2f}, "
            f"α = {learner.alpha}, γ = {learner.gamma} : {old:.2f} → {new:.2f}.",
            state=s, action=a, old=old, new=new)

    def q_terminal(self, bonus):
        if self.q_prev is not None and self.world.scenario == 3:
            ps, pa, pr = self.q_prev
            self._q_update(ps, pa, pr + bonus, None)
        self.q_prev = None

    # ------------------------------------------------------------------ négociation
    def start_negotiation(self):
        k = len(self.passengers)
        offer = math.ceil(self.price * C.SEATS / k)
        conv = f"nego-{self.name}-{self.now}"
        self.nego = {"conv": conv, "prix": offer, "start": self.now, "replies": {}}
        self.send(ACLMessage(PROPOSE, list(self.passengers), {"prix": offer, "places": k},
                             protocol=PROTO_NEGOCIATION, conversation_id=conv))
        self.world.metrics.nego_started()

    def conclude_negotiation(self):
        n = self.nego
        self.nego = None
        if not self.passengers:
            return
        prices, all_ok = {}, True
        for p in self.passengers:
            perf, value = n["replies"].get(p, (REJECT_PROPOSAL, self.price))
            if perf == ACCEPT_PROPOSAL:
                prices[p] = n["prix"]
            else:
                all_ok = False
                prices[p] = min(n["prix"], value)
        total = sum(prices.values())
        threshold = C.NEGO_RESERVATION * C.SEATS * self.price
        ok = all_ok or total >= threshold
        self.platform.note(
            "decision", self.name, "conclut la négociation : " + ("on part" if ok else "on attend"),
            f"Total proposé par les passagers = {total} DH ; minimum du chauffeur = 80 % d'un taxi plein "
            f"= {round(threshold)} DH. " + ("Total suffisant (ou tous d'accord) → départ immédiat."
                                           if ok else "Total insuffisant → le taxi continue d'attendre."))
        if ok:
            for p, v in prices.items():
                self.send(ACLMessage(ACCEPT_PROPOSAL, [p], {"prix": v, "decision": "on part"},
                                     protocol=PROTO_NEGOCIATION, conversation_id=n["conv"]))
            self.world.metrics.nego_result(True)
            self.depart(prices, negotiated=True)
        else:
            self.send(ACLMessage(REJECT_PROPOSAL, list(self.passengers),
                                 {"decision": "on attend", "total": total, "minimum": round(threshold)},
                                 protocol=PROTO_NEGOCIATION, conversation_id=n["conv"]))
            self.cooldown_until = self.now + C.NEGO_COOLDOWN
            self.world.metrics.nego_result(False)
            if self.q_prev is not None:
                self.q_prev[2] -= 0.5

    # ------------------------------------------------------------------ départ / arrivée
    def depart(self, prices=None, negotiated=False):
        if prices is None:
            prices = {p: self.price for p in self.passengers}
        if self.nego:                       # taxi plein pendant une négociation : prix normal
            self.nego = None
        self.send(ACLMessage(INFORM, [self.station_of(self.at)], {"event": "depart", "dest": self.dest}))
        for p, v in prices.items():
            self.send(ACLMessage(INFORM, [p], {"event": "depart", "prix": v}))
        revenue = sum(prices.values())
        k = len(self.passengers)
        self.revenue += revenue
        self.fuel += self.duration * C.FUEL_COST_PER_MIN
        self.trips += 1
        self.world.metrics.departure(self, k, revenue, negotiated)
        self.q_terminal(revenue / 10.0)
        self.start_trip(empty=(k == 0))

    def set_segment(self, src, dst, p0, p1):
        """Roule de la position p0 à p1 sur la route src -> dst (0 = src, 1 = dst)."""
        minutes = max(1, round(abs(p1 - p0) * self.duration))
        self.seg = (src, dst, p0, p1, self.now, self.now + minutes)

    def start_trip(self, empty):
        self.state = "route"
        self.is_head = False
        self.trip_empty = empty
        self.set_segment(self.at, self.dest, 0.0, 1.0)
        self.platform.df.modify(self.name, "taxi", station="route")

    def arrive(self):
        if self.passengers:
            self.send(ACLMessage(INFORM, list(self.passengers), {"event": "arrivee", "ville": self.dest}))
        k = len(self.passengers)
        self.passengers = []
        self.at = self.dest
        self.dest = self.other(self.at)
        if self.cnet:
            coord, conv = self.cnet
            content = {"resultat": "arrive", "ligne": self.line_id, "ville": self.at}
            if self.mission == "secours":
                content.update({"resultat": "secours-termine", "passagers": k,
                                "taxi_en_panne": self.rescue["taxi"]})
                self.world.metrics.rescue_done(k)
            self.send(ACLMessage(INFORM, [coord], content,
                                 protocol=PROTO_CONTRACT_NET, conversation_id=conv))
            self.cnet = None
        self.mission = None
        self.rescue = None
        self.join_queue()

    def position(self):
        """(ville de départ du segment, ville d'arrivée, avancement 0..1) pour l'interface."""
        if self.seg is None:
            return None
        src, dst, p0, p1, t0, t1 = self.seg
        if self.state == "panne" or t1 <= t0:
            return src, dst, p0 if self.state == "panne" else p1
        f = min(1.0, max(0.0, (self.now - t0) / (t1 - t0)))
        return src, dst, p0 + (p1 - p0) * f

    def progress(self):
        pos = self.position()
        return pos[2] if pos and self.state != "file" else 0.0

    # ------------------------------------------------------------------ panne (résilience)
    def can_break(self):
        return self.state == "route" and self.passengers and self.mission is None \
            and 0.1 <= self.progress() <= 0.9

    def break_down(self):
        """Le taxi tombe en panne sur la route : il prévient ses passagers et le coordinateur."""
        src, dst, p = self.position()
        self.state = "panne"
        self.seg = (src, dst, p, p, self.now, self.now)
        self.broken_until = self.now + C.REPAIR_TIME
        self.world.metrics.breakdown()
        self.platform.note(
            "panne", self.name, "tombe en panne sur la route",
            f"Sur la route {src} → {dst}, à {round(100 * p)} % du trajet, avec {len(self.passengers)} "
            f"passagers. Il ne peut plus avancer (réparation dans {C.REPAIR_TIME} min).")
        self.send(ACLMessage(INFORM, list(self.passengers), {"event": "panne", "taxi": self.name},
                             protocol=PROTO_SECOURS))
        coord = self.coordinator()
        if coord:
            self.send(ACLMessage(INFORM, [coord], {
                "event": "panne", "ligne": self.line_id, "de": src, "vers": dst,
                "position": round(p, 2), "passagers": len(self.passengers)}, protocol=PROTO_SECOURS))

    def repaired(self):
        src, dst, p = self.position()
        self.state = "route"
        self.broken_until = None
        self.trip_empty = not self.passengers
        self.set_segment(src, dst, p, 1.0)
        self.platform.note("panne", self.name, "est réparé et reprend la route",
                           f"Il termine le trajet vers {dst} avec {len(self.passengers)} passager(s).")
        coord = self.coordinator()
        if coord:
            self.send(ACLMessage(INFORM, [coord], {"event": "repare", "ligne": self.line_id},
                                 protocol=PROTO_SECOURS))

    def reach_broken(self):
        """Le taxi de secours est arrivé à côté du taxi en panne : il demande le transfert."""
        self.mission = "attente"
        src, dst, p = self.position()
        self.seg = (src, dst, p, p, self.now, self.now)
        self.send(ACLMessage(INFORM, [self.rescue["taxi"]], {"event": "transfert", "taxi": self.name},
                             protocol=PROTO_SECOURS))

    # ------------------------------------------------------------------ messages
    def handle_message(self, msg):
        c = msg.content
        perf = msg.performative

        if perf == INFORM and c.get("event") == "tete-de-file":
            self.is_head = True

        elif perf == INFORM and c.get("event") == "nouveau-passager":
            self.passengers.append(c["passager"])
            if len(self.passengers) >= C.SEATS:
                self.platform.note("decision", self.name, "est plein : il part",
                                   f"{C.SEATS}/{C.SEATS} places vendues → départ immédiat au prix normal "
                                   f"({self.price} DH par place).")
                self.depart()

        elif perf == INFORM and c.get("event") == "passager-parti":
            if c["passager"] in self.passengers:
                self.passengers.remove(c["passager"])
                if self.q_prev is not None:
                    self.q_prev[2] -= 3.0          # pénalité : un client perdu
                if not self.passengers:
                    self.q_terminal(0.0)

        elif msg.protocol == PROTO_SECOURS and perf == INFORM and c.get("event") == "transfert":
            # je suis en panne : je confie mes passagers au taxi de secours
            rescuer = c["taxi"]
            liste = list(self.passengers) if self.state == "panne" else []
            if liste:
                self.send(ACLMessage(INFORM, liste, {"event": "transfert", "taxi": rescuer},
                                     protocol=PROTO_SECOURS))
            self.send(ACLMessage(INFORM, [rescuer], {"event": "passagers", "liste": liste},
                                 protocol=PROTO_SECOURS))
            if liste:
                self.passengers = []

        elif msg.protocol == PROTO_SECOURS and perf == INFORM and c.get("event") == "passagers":
            # je suis le taxi de secours : je prends les passagers et je continue
            src, dst, p = self.position()
            self.passengers = list(c["liste"])
            self.trip_empty = not self.passengers
            self.mission = "secours" if self.passengers else None
            self.set_segment(src, dst, p, 1.0)
            self.fuel += (1 - p) * self.duration * C.FUEL_COST_PER_MIN

        elif msg.protocol == PROTO_NEGOCIATION and perf in (ACCEPT_PROPOSAL, REJECT_PROPOSAL):
            if self.nego and msg.conversation_id == self.nego["conv"]:
                value = c.get("prix") if perf == ACCEPT_PROPOSAL else c.get("max")
                self.nego["replies"][msg.sender] = (perf, value)
                if all(p in self.nego["replies"] for p in self.passengers):
                    self.conclude_negotiation()

        elif perf == CFP and msg.protocol == PROTO_CONTRACT_NET:
            if c.get("mission") == "secours":
                self.answer_rescue_cfp(msg)
            else:
                self.answer_cfp(msg)

        elif perf == ACCEPT_PROPOSAL and msg.protocol == PROTO_CONTRACT_NET:
            if c.get("mission") == "secours":
                self.accept_rescue(msg)
            elif self.state == "file" and not self.passengers and self.at == c["de"]:
                self.cnet = (msg.sender, msg.conversation_id)
                self.send(ACLMessage(INFORM, [self.station_of(self.at)], {"event": "depart", "dest": self.dest}))
                self.fuel += self.duration * C.FUEL_COST_PER_MIN
                self.world.metrics.empty_trip(self)
                self.start_trip(empty=True)
            else:
                self.send(msg.create_reply(REFUSE, {"raison": "plus disponible"}))

    def answer_cfp(self, msg):
        c = msg.content
        eligible = (self.state == "file" and self.at == c["de"] and not self.passengers
                    and self.line_id == c["ligne"])
        if not eligible:
            self.send(msg.create_reply(REFUSE, {"raison": "occupé"}))
            return
        position = c["file"].index(self.name) + 1 if self.name in c["file"] else len(c["file"])
        rate = max(self.world.current_rate(self.at, self.dest), 1.0)
        fill_time = C.SEATS / rate * 60                    # minutes pour remplir un taxi ici
        expected_wait = (position - 1) * fill_time
        cost = self.duration * C.FUEL_COST_PER_MIN - C.WAIT_COST_PER_MIN * expected_wait
        self.send(msg.create_reply(PROPOSE, {"cout": round(cost, 1), "position": position}))

    # ------------------------------------------------------------------ secours (Contract Net)
    def rescue_eligible(self, c):
        return (self.state == "file" and not self.passengers and self.mission is None
                and self.line_id == c["ligne"] and self.at in (c["de"], c["vers"]))

    def answer_rescue_cfp(self, msg):
        c = msg.content
        if not self.rescue_eligible(c):
            raison = "occupé" if self.line_id == c["ligne"] else "autre ligne"
            if self.passengers:
                raison = "j'ai des passagers"
            self.send(msg.create_reply(REFUSE, {"raison": raison}))
            return
        p = c["position"]
        # temps pour livrer les passagers : rejoindre le taxi en panne puis finir le trajet
        if self.at == c["de"]:
            minutes = self.duration                          # p·D pour rejoindre + (1−p)·D pour finir
        else:
            minutes = 2 * (1 - p) * self.duration            # aller vers le taxi puis revenir
        self.send(msg.create_reply(PROPOSE, {"cout": round(minutes), "unite": "min", "depuis": self.at}))

    def accept_rescue(self, msg):
        c = msg.content
        if not self.rescue_eligible(c):
            self.send(msg.create_reply(REFUSE, {"raison": "plus disponible"}))
            return
        # je quitte la file de ma station
        self.send(ACLMessage(INFORM, [self.station_of(self.at)], {"event": "depart", "dest": self.dest}))
        de, vers, p = c["de"], c["vers"], c["position"]
        start = 0.0 if self.at == de else 1.0
        self.cnet = (msg.sender, msg.conversation_id)
        self.rescue = {"taxi": c["taxi_en_panne"], "position": p}
        self.mission = "approche"
        self.state = "route"
        self.is_head = False
        self.trip_empty = True
        self.at, self.dest = de, vers                        # la mission se termine à « vers »
        self.set_segment(de, vers, start, p)
        self.fuel += abs(p - start) * self.duration * C.FUEL_COST_PER_MIN
        self.platform.df.modify(self.name, "taxi", station="route")
