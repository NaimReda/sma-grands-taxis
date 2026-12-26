"""Explication pédagogique de chaque étape (message FIPA-ACL ou événement interne).

`explain(item, world)` renvoie un dictionnaire :
    title   : phrase courte (qui fait quoi)
    text    : explication de ce qui se passe
    concept : notion du cours de SMA illustrée par cette étape
"""
from sma import acl
from sma.platform import Event

CONCEPTS = {
    "ams": "Plateforme · AMS (cycle de vie des agents)",
    "df": "Plateforme · DF (pages jaunes, découverte de services)",
    "decision": "Décision autonome (agent réactif / à règles)",
    "q": "Apprentissage par renforcement · Q-learning",
    "panne": "Résilience · tolérance aux pannes",
    "coord": "Coordination · Contract Net (gestionnaire)",
    "info": "Système multi-agents",
}


def _kind(world, name):
    ag = world.platform.ams.get(name)
    return type(ag).__name__ if ag is not None else ""


def explain(item, world):
    if isinstance(item, Event):
        return {"title": f"{item.agent} {item.title}", "text": item.text,
                "concept": CONCEPTS.get(item.kind, CONCEPTS["info"])}
    return explain_message(item, world)


def explain_message(m, world):
    c = m.content
    p = m.performative
    ev = c.get("event")
    to = m.receivers[0] if len(m.receivers) == 1 else f"{len(m.receivers)} agents"
    head = f"{m.sender} → {to} : {p}"
    concept = "Communication · message FIPA-ACL"
    text = ""

    # ---------------------------------------------------------------- réservation (FIPA-Request)
    if p == acl.REQUEST and c.get("action") == "reserver":
        text = (f"Le passager demande une place vers {c['dest']}. Le performatif REQUEST demande une "
                "action à un autre agent (protocole FIPA-Request).")
        concept = "Communication · protocole FIPA-Request"
    elif p == acl.REQUEST and c.get("action") == "inscription":
        text = (f"Le taxi demande à la station de l'inscrire dans la file vers {c['dest']} "
                "(premier arrivé, premier servi).")
        concept = "Communication · protocole FIPA-Request"
    elif p == acl.AGREE:
        if "file" in c:
            text = (f"La station accepte la demande (AGREE). Le passager est n°{c['file']} parmi les passagers "
                    "qui attendent une place.")
        else:
            text = f"La station accepte (AGREE) : le taxi est en position {c.get('position')} dans la file."
        concept = "Communication · protocole FIPA-Request"
    elif p == acl.INFORM and ev == "tete-de-file":
        text = (f"La station informe le taxi qu'il est en tête de la file vers {c['dest']} : "
                "c'est lui qui charge les prochains passagers.")
        concept = "Coordination · gestion de la file par la station"
    elif p == acl.INFORM and ev == "nouveau-passager":
        taxi = world.platform.ams.get(m.receivers[0])
        k = len(getattr(taxi, "passengers", [])) + 1
        text = (f"La station place {c['passager']} dans le taxi en tête de file "
                f"(il aura {min(k, 6)}/6 places occupées). À 6, le taxi part tout seul.")
        concept = "Coordination · allocation des passagers"
    elif p == acl.INFORM and ev == "embarque":
        text = f"Le passager apprend dans quel taxi il monte : {c['taxi']}."
    elif p == acl.INFORM and ev == "depart":
        if _kind(world, m.receivers[0]) == "StationAgent":
            text = (f"Le taxi quitte la file vers {c['dest']}. La station passe au taxi suivant, "
                    "qui devient la nouvelle tête de file.")
        else:
            text = (f"Le taxi annonce le départ au passager, qui paie {c.get('prix')} DH. "
                    "(Le même message part vers chaque passager.)")
    elif p == acl.INFORM and ev == "arrivee":
        text = (f"Le taxi est arrivé à {c['ville']} : les passagers descendent et leurs agents se "
                "suppriment (fin du cycle de vie). Le taxi va s'inscrire dans la file de cette ville.")
    elif p == acl.INFORM and ev == "etat":
        lines = []
        for d, st in c["etat"].items():
            lines.append(f"→{d} : {st['sans_place']} sans place, {len(st['taxis'])} taxi(s)")
        text = ("Rapport périodique (TickerBehaviour toutes les 5 min). La station envoie son état au "
                "coordinateur : " + " ; ".join(lines) + ".")
        concept = "Perception · partage d'information (INFORM)"
    elif p == acl.CANCEL:
        ag = world.platform.ams.get(m.sender)
        waited = f" après {ag.waited()} min d'attente" if ag is not None else ""
        text = (f"Le passager annule sa réservation{waited} : il a dépassé sa patience. C'est une "
                "décision autonome ; ensuite il se supprime (doDelete).")
        concept = "Décision autonome · abandon (CANCEL)"
    elif p == acl.INFORM and ev == "passager-parti":
        text = (f"La station prévient le taxi que {c['passager']} est parti : une place se libère. "
                "En scénario 3, le Q-learning reçoit une pénalité (−3), car un client est perdu.")

    # ---------------------------------------------------------------- négociation
    elif m.protocol == acl.PROTO_NEGOCIATION and p == acl.PROPOSE:
        taxi = world.platform.ams.get(m.sender)
        price = getattr(taxi, "price", "?")
        text = (f"Le chauffeur propose de partir MAINTENANT avec {c['places']} passagers, à {c['prix']} DH "
                f"la place (prix normal {price} × 6 places ÷ {c['places']}). Le message part vers tous "
                "les passagers.")
        concept = "Négociation · proposition du chauffeur"
    elif m.protocol == acl.PROTO_NEGOCIATION and p == acl.ACCEPT_PROPOSAL and "decision" not in c:
        text = (f"Le passager accepte {c['prix']} DH : ce prix est sous son prix maximum, "
                "qui augmente avec son temps d'attente.")
        concept = "Négociation · réponse du passager"
    elif m.protocol == acl.PROTO_NEGOCIATION and p == acl.REJECT_PROPOSAL and "decision" not in c:
        text = (f"Le passager refuse : il paierait au maximum {c['max']} DH. Il renvoie ce maximum "
                "au chauffeur (contre-proposition).")
        concept = "Négociation · réponse du passager"
    elif m.protocol == acl.PROTO_NEGOCIATION and p == acl.ACCEPT_PROPOSAL:
        text = f"Le chauffeur confirme au passager : on part, prix final {c['prix']} DH."
        concept = "Négociation · accord"
    elif m.protocol == acl.PROTO_NEGOCIATION and p == acl.REJECT_PROPOSAL:
        text = (f"Le chauffeur annonce qu'on attend : les passagers proposent {c['total']} DH au total, "
                f"moins que son minimum ({c['minimum']} DH). Il pourra renégocier plus tard.")
        concept = "Négociation · échec"

    # ---------------------------------------------------------------- Contract Net
    elif p == acl.CFP and c.get("mission") == "secours":
        text = (f"Appel d'offres de secours : {c['taxi_en_panne']} est en panne entre {c['de']} et "
                f"{c['vers']} (à {round(100 * c['position'])} % du trajet), avec {c['passagers']} passagers. "
                "Qui peut venir les chercher ?")
        concept = "Coordination · Contract Net (appel d'offres CFP)"
    elif p == acl.CFP:
        text = (f"Appel d'offres : il faut un taxi pour aller À VIDE de {c['de']} à {c['vers']}, "
                f"où {c['passagers_en_attente']} passagers attendent sans taxi. "
                "Le CFP part vers les taxis en file (sauf la tête, qui charge).")
        concept = "Coordination · Contract Net (appel d'offres CFP)"
    elif p == acl.PROPOSE and m.protocol == acl.PROTO_CONTRACT_NET:
        if c.get("unite") == "min":
            text = (f"Offre du taxi (depuis {c['depuis']}) : il peut livrer les passagers en "
                    f"{c['cout']} min (rejoindre le taxi en panne puis finir le trajet).")
        else:
            text = (f"Offre du taxi (position {c['position']} dans la file) : coût = carburant du trajet "
                    f"à vide − attente évitée = {c['cout']}. Plus il est loin dans la file, plus il gagne à partir.")
        concept = "Coordination · Contract Net (offre PROPOSE)"
    elif p == acl.REFUSE:
        text = f"Le taxi refuse l'appel d'offres (raison : {c.get('raison')})."
        concept = "Coordination · Contract Net (REFUSE)"
    elif p == acl.ACCEPT_PROPOSAL and m.protocol == acl.PROTO_CONTRACT_NET:
        if c.get("mission") == "secours":
            text = (f"Le coordinateur attribue la mission de secours : le taxi quitte sa file et roule "
                    f"vers {c['taxi_en_panne']}.")
        else:
            text = (f"Le coordinateur attribue le contrat au moins cher : le taxi part à vide de "
                    f"{c['de']} vers {c['vers']}.")
        concept = "Coordination · Contract Net (attribution)"
    elif p == acl.REJECT_PROPOSAL and m.protocol == acl.PROTO_CONTRACT_NET:
        text = "Offre non retenue : le taxi reste dans sa file."
        concept = "Coordination · Contract Net (rejet)"
    elif p == acl.INFORM and m.protocol == acl.PROTO_CONTRACT_NET:
        if c.get("resultat") == "secours-termine":
            text = (f"Fin du contrat : les {c['passagers']} passagers de {c['taxi_en_panne']} sont arrivés à "
                    f"{c['ville']} grâce au taxi de secours.")
            concept = "Résilience · mission accomplie"
        else:
            text = f"Fin du contrat : le taxi est arrivé à {c.get('ville')}, il va charger les passagers qui attendaient."
            concept = "Coordination · Contract Net (résultat INFORM)"

    # ---------------------------------------------------------------- panne / secours
    elif m.protocol == acl.PROTO_SECOURS and ev == "panne":
        if _kind(world, m.receivers[0]) == "CoordinatorAgent":
            text = (f"Le taxi en panne prévient le coordinateur : ligne {c['ligne']}, position "
                    f"{round(100 * c['position'])} %, {c['passagers']} passagers à bord.")
        else:
            text = "Le taxi prévient ses passagers qu'il est en panne : ils attendent un secours."
        concept = "Résilience · détection et signalement de la panne"
    elif m.protocol == acl.PROTO_SECOURS and ev == "repare":
        text = "Le taxi est réparé : le coordinateur arrête de chercher un secours."
        concept = "Résilience"
    elif m.protocol == acl.PROTO_SECOURS and ev == "transfert":
        if _kind(world, m.sender) == "TaxiAgent" and _kind(world, m.receivers[0]) == "TaxiAgent":
            text = f"Le taxi de secours est arrivé à côté du taxi en panne : il demande le transfert des passagers."
        else:
            text = f"Le taxi en panne dit à ses passagers de monter dans {c['taxi']}."
        concept = "Résilience · transfert des passagers"
    elif m.protocol == acl.PROTO_SECOURS and ev == "passagers":
        text = (f"Le taxi en panne confie la liste de ses {len(c['liste'])} passagers au taxi de secours, "
                "qui termine le trajet.")
        concept = "Résilience · transfert des passagers"

    if not text:
        text = f"Contenu : {m.short_content(120)}"
    return {"title": head, "text": text, "concept": concept}
