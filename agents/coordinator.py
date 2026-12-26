"""Agent Coordinateur régional : rééquilibre les taxis entre les villes avec le Contract Net,
et organise le secours quand un taxi tombe en panne (Contract Net « secours »)."""
from sma.acl import (ACLMessage, ACCEPT_PROPOSAL, CFP, INFORM, PROPOSE, REFUSE, REJECT_PROPOSAL,
                     PROTO_CONTRACT_NET, PROTO_SECOURS)
from sma.platform import Agent
from sim import config as C


class CoordinatorAgent(Agent):
    def __init__(self, name, platform):
        super().__init__(name, platform)
        self.states = {}          # ville -> état reçu de la station
        self.open = {}            # conversation -> appel d'offres en cours
        self.busy = {}            # (ligne, ville) -> fin prévue du rééquilibrage en cours
        self.rescues = {}         # taxi en panne -> {"info": ..., "retry": minute, "taken": bool}
        self.awarded = {}         # conversation de secours attribuée -> taxi en panne
        self.counter = 0

    def setup(self):
        self.platform.df.register(self.name, "coordination", region="Oriental")
        self.add_ticker(C.CNET_PERIOD, self.check_balance)
        self.add_ticker(1, self.close_calls)

    def handle_message(self, msg):
        c = msg.content
        if msg.performative == INFORM and c.get("event") == "etat":
            self.states[c["city"]] = c["etat"]
        elif msg.protocol == PROTO_SECOURS and msg.performative == INFORM and c.get("event") == "panne":
            self.rescues[msg.sender] = {"info": dict(c), "retry": self.now, "taken": False}
            if self.world.scenario == 1:
                self.platform.note("coord", self.name, "ne fait rien (scénario 1)",
                                   "Sans coordination, les passagers restent bloqués jusqu'à la réparation.")
            else:
                self.launch_rescue(msg.sender)
        elif msg.protocol == PROTO_SECOURS and msg.performative == INFORM and c.get("event") == "repare":
            self.rescues.pop(msg.sender, None)
        elif msg.protocol == PROTO_CONTRACT_NET and msg.conversation_id in self.open:
            call = self.open[msg.conversation_id]
            if msg.performative in (PROPOSE, REFUSE):
                call["replies"][msg.sender] = (msg.performative, c)
                if len(call["replies"]) == len(call["invited"]):
                    self.award(msg.conversation_id)
        elif msg.protocol == PROTO_CONTRACT_NET and msg.performative == REFUSE \
                and msg.conversation_id in self.awarded:
            # le gagnant n'est plus disponible : on relancera l'appel d'offres
            r = self.rescues.get(self.awarded.pop(msg.conversation_id))
            if r:
                r["taken"] = False
                r["retry"] = self.now
        elif msg.protocol == PROTO_CONTRACT_NET and msg.performative == INFORM:
            # résultat final du contrat : le taxi est arrivé
            self.busy.pop((c.get("ligne"), c.get("ville")), None)
            if c.get("resultat") == "secours-termine":
                self.rescues.pop(c.get("taxi_en_panne"), None)

    # ------------------------------------------------------------------ Contract Net (initiateur)
    def check_balance(self):
        if self.world.scenario == 1:
            return
        for line in self.world.lines:
            a, b = line[0], line[1]
            line_id = f"{a}-{b}"
            for need, other in ((a, b), (b, a)):
                st_need = self.states.get(need, {}).get(other)
                st_other = self.states.get(other, {}).get(need)
                if not st_need or not st_other:
                    continue
                key = (line_id, need)
                if self.busy.get(key, -1) >= self.now:
                    continue
                if (st_need["sans_place"] >= C.CNET_MIN_WAITING and not st_need["taxis"]
                        and len(st_other["taxis"]) >= C.CNET_MIN_TAXIS_OTHER_SIDE):
                    self.platform.note(
                        "coord", self.name, f"détecte un déséquilibre sur la ligne {line_id}",
                        f"À {need} : {st_need['sans_place']} passagers vers {other} sans aucun taxi. "
                        f"À {other} : {len(st_other['taxis'])} taxis en file vers {need}. "
                        f"→ Il lance un appel d'offres (Contract Net) pour envoyer un taxi à vide.")
                    self.launch_cfp(line_id, other, need, st_other["taxis"], st_need["sans_place"])

    def launch_cfp(self, line_id, src, dst, queue, waiting):
        self.counter += 1
        conv = f"cnet-{self.counter}"
        invited = list(queue[1:]) or list(queue)       # la tête de file est en train de charger
        self.open[conv] = {"invited": invited, "replies": {}, "start": self.now,
                           "key": (line_id, dst), "kind": "reequilibrage"}
        self.busy[(line_id, dst)] = self.now + 150
        self.send(ACLMessage(CFP, invited, {"ligne": line_id, "de": src, "vers": dst,
                                            "passagers_en_attente": waiting, "file": list(queue)},
                             protocol=PROTO_CONTRACT_NET, conversation_id=conv))
        self.world.metrics.cnet_launched()

    def launch_rescue(self, broken):
        r = self.rescues[broken]
        info = r["info"]
        de, vers = info["de"], info["vers"]
        invited = []
        for city, other in ((de, vers), (vers, de)):
            invited += self.states.get(city, {}).get(other, {}).get("taxis", [])
        invited = [t for t in dict.fromkeys(invited) if t != broken]
        r["retry"] = self.now + C.SECOURS_RETRY
        if not invited:
            self.platform.note("coord", self.name, "ne trouve aucun taxi à inviter",
                               f"Aucun taxi en file à {de} ou à {vers} : nouvel essai dans {C.SECOURS_RETRY} min.")
            return
        self.counter += 1
        conv = f"secours-{self.counter}"
        self.open[conv] = {"invited": invited, "replies": {}, "start": self.now,
                           "key": None, "kind": "secours", "broken": broken}
        self.platform.note(
            "coord", self.name, f"organise le secours de {broken}",
            f"{broken} est en panne entre {de} et {vers} avec {info['passagers']} passagers. "
            f"Le coordinateur invite {len(invited)} taxi(s) en file à {de} et à {vers} "
            "(appel d'offres Contract Net).")
        self.send(ACLMessage(CFP, invited, {"mission": "secours", "taxi_en_panne": broken,
                                            "ligne": info["ligne"], "de": de, "vers": vers,
                                            "position": info["position"], "passagers": info["passagers"]},
                             protocol=PROTO_CONTRACT_NET, conversation_id=conv))
        self.world.metrics.cnet_launched()

    def close_calls(self):
        for conv in [k for k, v in self.open.items() if self.now > v["start"]]:
            self.award(conv)
        for broken, r in list(self.rescues.items()):     # relance si personne n'a répondu
            if not r["taken"] and self.now >= r["retry"] and self.world.scenario != 1 \
                    and not any(v.get("broken") == broken for v in self.open.values()):
                self.launch_rescue(broken)

    def award(self, conv):
        call = self.open.pop(conv, None)
        if call is None:
            return
        proposals = [(c["cout"], name) for name, (perf, c) in call["replies"].items() if perf == PROPOSE]
        if not proposals:
            if call["kind"] == "secours":
                self.platform.note("coord", self.name, "n'a reçu aucune offre",
                                   f"Tous les taxis ont refusé : nouvel essai dans {C.SECOURS_RETRY} min.")
            else:
                self.busy.pop(call["key"], None)
            return
        proposals.sort()
        winner = proposals[0][1]
        offers = ", ".join(f"{n} = {c}" for c, n in proposals)
        unit = " min" if call["kind"] == "secours" else ""
        self.platform.note(
            "coord", self.name, f"compare les offres → {winner} gagne",
            f"Offres reçues ({'temps de livraison' if call['kind'] == 'secours' else 'coût'}) : {offers}{unit}. "
            f"Le plus petit coût gagne : ACCEPT_PROPOSAL à {winner}, REJECT_PROPOSAL aux autres.")
        if call["kind"] == "secours":
            broken = call["broken"]
            info = self.rescues.get(broken, {}).get("info")
            if info is None:                   # réparé entre-temps
                return
            self.rescues[broken]["taken"] = True
            self.awarded[conv] = broken
            content = {"mission": "secours", "taxi_en_panne": broken, "ligne": info["ligne"],
                       "de": info["de"], "vers": info["vers"], "position": info["position"]}
        else:
            line_id, dst = call["key"]
            src = line_id.split("-")[0] if line_id.split("-")[1] == dst else line_id.split("-")[1]
            content = {"ligne": line_id, "de": src, "vers": dst}
        for _, name in proposals:
            perf = ACCEPT_PROPOSAL if name == winner else REJECT_PROPOSAL
            self.send(ACLMessage(perf, [name], content,
                                 protocol=PROTO_CONTRACT_NET, conversation_id=conv))
        self.world.metrics.cnet_awarded()
