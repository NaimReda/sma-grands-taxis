"""Agent Station : gère la file des taxis et la file des passagers pour chaque destination."""
from collections import deque

from sma.acl import (ACLMessage, AGREE, CANCEL, INFORM, REQUEST, PROTO_RESERVATION)
from sma.platform import Agent
from sim import config as C


class StationAgent(Agent):
    def __init__(self, name, platform, city, destinations):
        super().__init__(name, platform)
        self.city = city
        self.destinations = list(destinations)
        self.taxi_queue = {d: deque() for d in self.destinations}   # taxis en attente (tête = en chargement)
        self.pass_queue = {d: deque() for d in self.destinations}   # passagers sans place
        self.load = {}                                               # taxi -> places déjà occupées
        self.announced = set()                                       # têtes de file déjà prévenues

    def setup(self):
        # Publication du service dans les pages jaunes (DF)
        self.platform.df.register(self.name, "station", city=self.city,
                                  destinations=self.destinations)
        self.add_ticker(5, self.report_state)

    # ------------------------------------------------------------------ messages
    def handle_message(self, msg):
        c = msg.content
        if msg.performative == REQUEST and c.get("action") == "reserver":
            dest = c["dest"]
            self.pass_queue[dest].append(msg.sender)
            self.send(msg.create_reply(AGREE, {"file": len(self.pass_queue[dest])}))
            self.try_board(dest)

        elif msg.performative == REQUEST and c.get("action") == "inscription":
            dest = c["dest"]
            self.taxi_queue[dest].append(msg.sender)
            self.load[msg.sender] = 0
            self.send(msg.create_reply(AGREE, {"position": len(self.taxi_queue[dest])}))
            self.try_board(dest)

        elif msg.performative == CANCEL:            # un passager abandonne
            self.passenger_left(msg.sender, c["dest"])

        elif msg.performative == INFORM and c.get("event") == "depart":
            dest = c["dest"]
            q = self.taxi_queue[dest]
            if msg.sender in q:
                q.remove(msg.sender)
            self.load.pop(msg.sender, None)
            self.announced.discard(msg.sender)
            self.try_board(dest)

    # ------------------------------------------------------------------ logique
    def head(self, dest):
        q = self.taxi_queue[dest]
        return q[0] if q else None

    def try_board(self, dest):
        """Fait monter les passagers en attente dans le taxi en tête de file."""
        head = self.head(dest)
        if head is None:
            return
        if head not in self.announced:
            self.announced.add(head)
            self.send(ACLMessage(INFORM, [head], {"event": "tete-de-file", "dest": dest}))
        pq = self.pass_queue[dest]
        while pq and self.load[head] < C.SEATS:
            p = pq.popleft()
            self.load[head] += 1
            self.send(ACLMessage(INFORM, [head], {"event": "nouveau-passager", "passager": p},
                                 protocol=PROTO_RESERVATION))
            self.send(ACLMessage(INFORM, [p], {"event": "embarque", "taxi": head},
                                 protocol=PROTO_RESERVATION))

    def passenger_left(self, passenger, dest):
        pq = self.pass_queue[dest]
        if passenger in pq:
            pq.remove(passenger)
            return
        head = self.head(dest)
        if head is not None:
            self.load[head] = max(0, self.load[head] - 1)
            self.send(ACLMessage(INFORM, [head], {"event": "passager-parti", "passager": passenger}))

    def report_state(self):
        """Envoie l'état de la station au coordinateur (INFORM périodique)."""
        coord = self.platform.df.search("coordination")
        if not coord:
            return
        state = {}
        for d in self.destinations:
            state[d] = {"sans_place": len(self.pass_queue[d]),
                        "taxis": list(self.taxi_queue[d])}
        self.send(ACLMessage(INFORM, [coord[0][0]], {"event": "etat", "city": self.city,
                                                     "etat": state}))

    # ------------------------------------------------------------------ pour l'interface
    def waiting_for(self, dest):
        head = self.head(dest)
        seated = self.load.get(head, 0) if head else 0
        return len(self.pass_queue[dest]) + seated
