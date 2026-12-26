"""Messages FIPA-ACL (version simplifiée).

Un message contient un performatif (l'intention : demander, proposer, informer...),
un émetteur, des destinataires, un contenu et des champs qui servent à suivre
une conversation (protocole, identifiant de conversation).
"""
import itertools

# Performatifs FIPA-ACL utilisés dans le projet
REQUEST = "REQUEST"                  # demander une action
AGREE = "AGREE"                      # accepter de faire l'action demandée
REFUSE = "REFUSE"                    # refuser une demande / un appel d'offres
INFORM = "INFORM"                    # donner une information
CFP = "CFP"                          # Call For Proposals (Contract Net)
PROPOSE = "PROPOSE"                  # faire une proposition
ACCEPT_PROPOSAL = "ACCEPT_PROPOSAL"  # accepter une proposition
REJECT_PROPOSAL = "REJECT_PROPOSAL"  # rejeter une proposition
CANCEL = "CANCEL"                    # annuler une demande précédente

# Protocoles d'interaction
PROTO_CONTRACT_NET = "fipa-contract-net"
PROTO_NEGOCIATION = "negociation-depart"
PROTO_RESERVATION = "reservation-place"
PROTO_SECOURS = "secours-panne"


class ACLMessage:
    _ids = itertools.count(1)

    def __init__(self, performative, receivers=None, content=None, protocol=None,
                 conversation_id=None, in_reply_to=None, ontology="grand-taxi"):
        self.id = next(ACLMessage._ids)
        self.performative = performative
        self.sender = None                      # rempli par Agent.send()
        self.receivers = list(receivers or [])
        self.content = dict(content or {})
        self.protocol = protocol
        self.conversation_id = conversation_id
        self.in_reply_to = in_reply_to
        self.ontology = ontology
        self.time = None                        # rempli par l'ACC (minute simulée)

    def create_reply(self, performative, content=None):
        """Réponse dans la même conversation (comme ACLMessage.createReply() de JADE)."""
        return ACLMessage(performative, receivers=[self.sender], content=content,
                          protocol=self.protocol, conversation_id=self.conversation_id,
                          in_reply_to=self.id)

    def short_content(self, max_len=46):
        txt = ", ".join(f"{k}={v}" for k, v in self.content.items())
        return txt if len(txt) <= max_len else txt[:max_len - 1] + "…"

    def __repr__(self):
        return (f"({self.performative} :sender {self.sender} :receiver {self.receivers} "
                f":protocol {self.protocol} :conversation-id {self.conversation_id} "
                f":content {self.content})")
