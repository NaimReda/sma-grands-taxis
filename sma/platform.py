"""Mini-plateforme multi-agents inspirée de JADE.

- AMS (Agent Management System) : registre des agents vivants (cycle de vie).
- DF  (Directory Facilitator)    : pages jaunes, les agents y publient leurs services.
- ACC (Agent Communication Channel) : transporte les messages et garde un journal
  (c'est ce journal que l'interface affiche, comme le Sniffer de JADE).
- Agent + Behaviours : chaque agent a des comportements cycliques (messages)
  et périodiques (TickerBehaviour).

Le temps est discret : 1 tick = 1 minute simulée.

Mode pas à pas : `Platform.run_tick_steps()` fait la même chose que `run_tick()` mais rend
la main AVANT chaque message (et à chaque événement noté avec `note()`), pour que
l'interface puisse expliquer chaque étape.
"""
from collections import deque


# ----------------------------------------------------------------------------- Événements
class Event:
    """Étape qui n'est pas un message : création d'agent, publication dans le DF,
    décision interne d'un agent (règle, Q-learning), panne... (utilisé en mode pas à pas)."""

    def __init__(self, kind, agent, title, text, time, data=None):
        self.kind = kind            # ams | df | decision | q | panne | coord | info
        self.agent = agent
        self.title = title
        self.text = text
        self.time = time
        self.data = data or {}

    def __repr__(self):
        return f"[{self.kind}] {self.agent}: {self.title} — {self.text}"


# ----------------------------------------------------------------------------- Behaviours
class Behaviour:
    def __init__(self, agent):
        self.agent = agent

    def action(self):
        raise NotImplementedError


class CyclicBehaviour(Behaviour):
    """Exécuté à chaque fois que l'agent a des messages (comme CyclicBehaviour + receive())."""


class MessageHandlerBehaviour(CyclicBehaviour):
    def action(self):
        while self.agent.alive and self.agent.inbox:
            msg = self.agent.inbox.popleft()
            self.agent.handle_message(msg)


class TickerBehaviour(Behaviour):
    """Exécuté toutes les `period` minutes simulées (comme TickerBehaviour de JADE)."""

    def __init__(self, agent, period, callback):
        super().__init__(agent)
        self.period = period
        self.callback = callback
        self.last = None

    def action(self):
        t = self.agent.platform.time
        if self.last is None or t - self.last >= self.period:
            self.last = t
            self.callback()


# ----------------------------------------------------------------------------- Agent
class Agent:
    def __init__(self, name, platform):
        self.name = name
        self.platform = platform
        self.inbox = deque()
        self.alive = True
        self.cyclic = [MessageHandlerBehaviour(self)]
        self.tickers = []

    # -- cycle de vie
    def setup(self):
        """Appelé une fois après l'enregistrement dans l'AMS."""

    def takedown(self):
        """Appelé juste avant la suppression de l'agent."""

    def do_delete(self):
        self.platform.kill_agent(self)

    # -- comportements
    def add_ticker(self, period, callback):
        self.tickers.append(TickerBehaviour(self, period, callback))

    def _run_tickers(self):
        for b in list(self.tickers):
            if self.alive:
                b.action()

    def _run_cyclic(self):
        for b in list(self.cyclic):
            if self.alive:
                b.action()

    # -- communication
    def send(self, msg):
        msg.sender = self.name
        self.platform.acc.post(msg)

    def handle_message(self, msg):
        """À redéfinir : réaction aux messages reçus."""

    # -- raccourcis
    @property
    def now(self):
        return self.platform.time

    @property
    def world(self):
        return self.platform.world


# ----------------------------------------------------------------------------- AMS
class AMS:
    def __init__(self, platform):
        self.platform = platform
        self.agents = {}          # nom -> agent
        self.created = 0
        self.deleted = 0

    def register(self, agent):
        if agent.name in self.agents:
            raise ValueError(f"Nom d'agent déjà utilisé : {agent.name}")
        self.agents[agent.name] = agent
        self.created += 1

    def deregister(self, agent):
        if self.agents.pop(agent.name, None) is not None:
            self.deleted += 1

    def get(self, name):
        return self.agents.get(name)


# ----------------------------------------------------------------------------- DF
class DF:
    """Pages jaunes : service_type -> {nom_agent: propriétés}."""

    def __init__(self, platform=None):
        self.services = {}
        self.platform = platform

    def register(self, agent_name, service_type, **props):
        self.services.setdefault(service_type, {})[agent_name] = dict(props)
        if self.platform is not None:
            details = ", ".join(f"{k}={v}" for k, v in props.items())
            self.platform.note("df", agent_name, f"publie le service « {service_type} » dans le DF",
                               f"Pages jaunes : {agent_name} → {service_type} ({details}).")

    def modify(self, agent_name, service_type, **props):
        self.services.setdefault(service_type, {}).setdefault(agent_name, {}).update(props)

    def deregister(self, agent_name):
        for entries in self.services.values():
            entries.pop(agent_name, None)

    def search(self, service_type, **filters):
        result = []
        for name, props in self.services.get(service_type, {}).items():
            if all(props.get(k) == v for k, v in filters.items()):
                result.append((name, props))
        return result

    def count(self):
        return sum(len(v) for v in self.services.values())


# ----------------------------------------------------------------------------- ACC
class ACC:
    """Canal de communication : file de messages + journal pour le sniffer."""

    def __init__(self, platform, log_size=600):
        self.platform = platform
        self.pending = deque()
        self.log = deque(maxlen=log_size)
        self.total = 0
        self.by_performative = {}
        self.listeners = []       # fonctions appelées pour chaque message (interface)

    def post(self, msg):
        msg.time = self.platform.time
        msg.seq = self.platform.next_seq()
        self.pending.append(msg)
        self.log.append(msg)
        self.total += 1
        self.by_performative[msg.performative] = self.by_performative.get(msg.performative, 0) + 1
        for fn in self.listeners:
            fn(msg)

    def deliver(self):
        """Dépose les messages en attente dans les boîtes des destinataires vivants."""
        n = 0
        batch, self.pending = self.pending, deque()
        for msg in batch:
            for r in msg.receivers:
                agent = self.platform.ams.get(r)
                if agent is not None and agent.alive:
                    agent.inbox.append(msg)
                    n += 1
        return n


# ----------------------------------------------------------------------------- Platform
class Platform:
    MAX_ROUNDS = 10   # nombre de tours d'échange de messages par minute simulée

    def __init__(self, world=None):
        self.time = 0
        self.ams = AMS(self)
        self.df = DF(self)
        self.acc = ACC(self)
        self.world = world
        self.trace = False        # True en mode pas à pas : les événements sont enregistrés
        self.events = deque()
        self.seq = 0              # numéro d'ordre commun aux messages et aux événements

    def next_seq(self):
        self.seq += 1
        return self.seq

    def note(self, kind, agent, title, text, **data):
        """Enregistre une étape interne (affichée en mode pas à pas)."""
        if self.trace:
            ev = Event(kind, agent, title, text, self.time, data)
            ev.seq = self.next_seq()
            self.events.append(ev)

    def create_agent(self, cls, name, *args, **kwargs):
        agent = cls(name, self, *args, **kwargs)
        self.ams.register(agent)
        self.note("ams", name, "est créé et enregistré dans l'AMS",
                  f"Cycle de vie : l'AMS enregistre l'agent {name} ({cls.__name__}), "
                  "puis appelle sa méthode setup().")
        agent.setup()
        return agent

    def kill_agent(self, agent):
        if not agent.alive:
            return
        agent.takedown()
        agent.alive = False
        self.df.deregister(agent.name)
        self.ams.deregister(agent)
        self.note("ams", agent.name, "se supprime (fin de son cycle de vie)",
                  f"{agent.name} appelle doDelete() : il est retiré de l'AMS et du DF.")

    def agents_of(self, cls):
        return [a for a in self.ams.agents.values() if isinstance(a, cls)]

    def run_tick(self):
        """Une minute simulée : comportements périodiques puis échanges de messages."""
        self.time += 1
        if self.world is not None:
            self.world.before_tick()
        for agent in list(self.ams.agents.values()):
            if agent.alive:
                agent._run_tickers()
        for _ in range(self.MAX_ROUNDS):
            if self.acc.deliver() == 0:
                break
            for agent in list(self.ams.agents.values()):
                if agent.alive and agent.inbox:
                    agent._run_cyclic()
        if self.world is not None:
            self.world.after_tick()

    def settle(self, max_rounds=20):
        """Délivre les messages en attente sans avancer le temps (initialisation)."""
        for _ in range(max_rounds):
            if self.acc.deliver() == 0:
                break
            for agent in list(self.ams.agents.values()):
                if agent.alive and agent.inbox:
                    agent._run_cyclic()

    # ------------------------------------------------------------------ mode pas à pas
    def _flush_events(self, before=None):
        """Rend les événements notés avant le message numéro `before` (ordre chronologique)."""
        while self.events and (before is None or self.events[0].seq < before):
            yield self.events.popleft()

    def deliver_steps(self, max_rounds=None):
        """Délivre les messages un par un ; rend la main avant chacun (générateur)."""
        for _ in range(max_rounds or self.MAX_ROUNDS * 3):
            if not self.acc.pending:
                break
            batch, self.acc.pending = self.acc.pending, deque()
            for msg in batch:
                yield from self._flush_events(msg.seq)
                yield msg                                   # l'interface explique ce message
                for r in msg.receivers:
                    agent = self.ams.get(r)
                    if agent is not None and agent.alive:
                        agent.handle_message(msg)
        yield from self._flush_events()

    def run_tick_steps(self):
        """Comme run_tick(), mais message par message (générateur)."""
        self.time += 1
        if self.world is not None:
            self.world.before_tick()
        for agent in list(self.ams.agents.values()):
            if agent.alive:
                agent._run_tickers()
        yield from self.deliver_steps()
        if self.world is not None:
            self.world.after_tick()
