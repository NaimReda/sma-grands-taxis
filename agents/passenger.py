"""Agent Passager : arrive à la station, réserve une place, négocie le prix, ou abandonne."""
from sma.acl import (ACLMessage, ACCEPT_PROPOSAL, CANCEL, INFORM, PROPOSE, REJECT_PROPOSAL,
                     REQUEST, PROTO_NEGOCIATION, PROTO_RESERVATION)
from sma.platform import Agent
from sim import config as C


class PassengerAgent(Agent):
    def __init__(self, name, platform, origin, dest, max_wait, willingness):
        super().__init__(name, platform)
        self.origin = origin
        self.dest = dest
        self.max_wait = max_wait          # patience (minutes)
        self.willingness = willingness    # supplément de prix acceptable (0.2 = +20 %)
        self.arrival = platform.time
        self.state = "station"            # station -> taxi -> route
        self.taxi = None
        self.station = None
        self.price_paid = None

    @property
    def base_price(self):
        return self.world.price(self.origin, self.dest)

    def waited(self):
        return self.now - self.arrival

    def max_price(self):
        """Prix maximum accepté : augmente avec le temps d'attente."""
        w = self.willingness + C.WILLINGNESS_PER_MIN * self.waited()
        return round(self.base_price * (1 + w))

    def setup(self):
        # Recherche dans le DF de la station de sa ville qui dessert sa destination
        found = self.platform.df.search("station", city=self.origin)
        self.station = found[0][0]
        self.platform.note("df", self.name, "cherche une station dans le DF",
                           f"Recherche dans les pages jaunes : service « station » à {self.origin} "
                           f"→ résultat : {self.station}. Il veut aller à {self.dest} "
                           f"(patience {self.max_wait} min).")
        self.send(ACLMessage(REQUEST, [self.station], {"action": "reserver", "dest": self.dest},
                             protocol=PROTO_RESERVATION))
        self.add_ticker(1, self.check_patience)

    def check_patience(self):
        if self.state != "route" and self.waited() > self.max_wait:
            self.send(ACLMessage(CANCEL, [self.station], {"dest": self.dest,
                                                          "raison": "attente trop longue"},
                                 protocol=PROTO_RESERVATION))
            self.world.metrics.abandon(self)
            self.do_delete()

    def handle_message(self, msg):
        c = msg.content
        if msg.performative == INFORM and c.get("event") == "embarque":
            self.state = "taxi"
            self.taxi = c["taxi"]

        elif msg.performative == PROPOSE and msg.protocol == PROTO_NEGOCIATION:
            # Le chauffeur propose de partir tout de suite à un prix plus élevé
            offer, limit = c["prix"], self.max_price()
            if offer <= limit:
                self.send(msg.create_reply(ACCEPT_PROPOSAL, {"prix": offer}))
            else:
                self.send(msg.create_reply(REJECT_PROPOSAL, {"max": limit}))

        elif msg.performative == INFORM and c.get("event") == "depart":
            self.state = "route"
            self.price_paid = c["prix"]
            self.world.metrics.served(self)

        elif msg.performative == INFORM and c.get("event") == "panne":
            self.state = "route"           # bloqué sur la route, il attend le secours

        elif msg.performative == INFORM and c.get("event") == "transfert":
            self.taxi = c["taxi"]          # il change de taxi

        elif msg.performative == INFORM and c.get("event") == "arrivee":
            self.do_delete()
