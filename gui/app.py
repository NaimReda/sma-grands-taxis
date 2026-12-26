"""Interface graphique (Flet) : carte animée, statistiques, sniffer des messages FIPA-ACL
et diagramme de séquence de la dernière conversation (négociation ou Contract Net).

Mode pas à pas : la simulation s'arrête à chaque message et une carte explique l'étape
(qui envoie quoi à qui, pourquoi, et quelle notion du cours de SMA est illustrée).
Scénarios guidés : 9 situations préparées (réservation, négociation, Contract Net,
Q-learning, panne + secours...).

Raccourcis : ESPACE lecture/pause (ou « Suivant » en pas à pas) · → suivant · S pas à pas
G scénarios guidés · P panne · +/- vitesse · 1/2/3 scénario · R recommencer · F filtre · Échap

Organisation de l'écran (coordonnées « logiques » 1400 × 820, mises à l'échelle de la fenêtre) :
- la carte (en haut à gauche) = un Canvas fixe (routes, stations) + un Canvas dynamique
  (colonnes, liens Contract Net) + un contrôle Flet par taxi (icône) + un Canvas pour les
  flèches du mode pas à pas ;
- en bas à gauche : les statistiques, ou la carte d'explication en mode pas à pas ;
- à droite : le sniffer (messages FIPA-ACL) et le diagramme de séquence.
"""
import asyncio
import math
import os
import time

import flet as ft
import flet.canvas as cv

from agents.passenger import PassengerAgent
from agents.taxi import TaxiAgent
from sim import config as C
from sim.explain import explain
from sim.guided import GUIDED, Stepper
from sim.qlearning import QLearner
from sim.world import World, clock
from sma import acl
from sma.platform import Event

# Taille LOGIQUE de l'interface (tout est ensuite mis à l'échelle de la fenêtre)
W, H = 1400, 820
MAP_W, MAP_H = 860, 560
SIDE_X = MAP_W
SEQ_Y = 470
FPS = 15                      # images par seconde (suffisant, Flet anime les déplacements)

BG = "#F3F5F8"
PANEL = "#FFFFFF"
INK = "#181E2A"
MUTED = "#646C7A"
LINE = "#D6DBE2"
ROAD = "#CDD2DA"
TEAL = "#0F766E"
PURPLE = "#7C3AED"
PURPLE_DARK = "#5B21B6"
PURPLE_BG = "#F3EDFF"
AMBER = "#EAB308"
ORANGE = "#F59E0B"
ORANGE_DARK = "#D97706"
GREEN = "#16A34A"
RED = "#DC2626"
WHITE = "#FFFFFF"
EVENT_COLORS = {"ams": "#475569", "df": "#0891B2", "decision": ORANGE_DARK,
                "q": "#9333EA", "panne": RED, "coord": PURPLE, "info": MUTED}
EVENT_LABELS = {"ams": "AMS", "df": "DF", "decision": "DÉCISION", "q": "Q-LEARNING",
                "panne": "PANNE", "coord": "COORDINATEUR", "info": "INFO"}
AUTO_DELAY = 4.0          # secondes par étape en lecture automatique (mode pas à pas)

PERF_COLORS = {
    acl.REQUEST: "#2563EB",
    acl.AGREE: "#059669",
    acl.INFORM: "#64748B",
    acl.CFP: PURPLE,
    acl.PROPOSE: ORANGE_DARK,
    acl.ACCEPT_PROPOSAL: GREEN,
    acl.REJECT_PROPOSAL: RED,
    acl.REFUSE: "#B91C1C",
    acl.CANCEL: "#BE185D",
}
STEP_EXTRA = {acl.PROTO_SECOURS}
PROTOCOL_PERFS = {acl.CFP, acl.PROPOSE, acl.ACCEPT_PROPOSAL, acl.REJECT_PROPOSAL, acl.REFUSE, acl.CANCEL}
SPEEDS = [1, 2, 5, 10, 20, 40]
COORD_POS = (740, 498)

# Disposition des stations sur la carte (coin haut-gauche, coordonnées logiques)
STATION_POS = {"Nador": (24, 150), "Berkane": (318, 56), "Oujda": (546, 228), "Taourirt": (248, 342)}
COL_W = 92          # largeur d'une colonne (une par destination)
ST_MIN_W = 132
ST_PAD = 8
ST_H = 200          # hauteur d'une station
SLOT_H = 24         # hauteur d'un taxi en file
MAX_SLOTS = 5
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ============================================================================ petits outils
class Rect:
    def __init__(self, x, y, w, h):
        self.x, self.y, self.w, self.h = x, y, w, h

    @property
    def right(self):
        return self.x + self.w

    @property
    def bottom(self):
        return self.y + self.h

    @property
    def centerx(self):
        return self.x + self.w / 2

    @property
    def centery(self):
        return self.y + self.h / 2


def short(name):
    return (name.replace("Passager-", "P").replace("Station-", "St-")
            .replace("Coordinateur", "Coord."))


def paint(color, stroke=False, width=1.0):
    if stroke:
        return ft.Paint(color=color, style=ft.PaintingStyle.STROKE, stroke_width=width,
                        anti_alias=True)
    return ft.Paint(color=color, anti_alias=True)


FONT = "Geist"                 # police livrée dans assets/fonts (contient →, ≥, ×, accents…)
FONT_BOLD = "Geist Bold"       # version grasse (fichier séparé : plus net que le gras simulé)
FALLBACK = ["Roboto"]          # pour les lettres grecques (α, γ) du Q-learning


def style(size=13, color=INK, bold=False, italic=False):
    return ft.TextStyle(size=size, color=color, italic=italic, font_family=FONT_BOLD if bold else FONT,
                        font_family_fallback=FALLBACK,
                        weight=ft.FontWeight.BOLD if bold else ft.FontWeight.NORMAL)


class Pen:
    """Liste de formes Canvas avec des raccourcis (comme les primitives de l'ancienne version)."""

    def __init__(self):
        self.s = []

    def rect(self, x, y, w, h, fill=None, stroke=None, width=1.0, radius=0):
        if fill:
            self.s.append(cv.Rect(x, y, w, h, border_radius=radius, paint=paint(fill)))
        if stroke:
            self.s.append(cv.Rect(x, y, w, h, border_radius=radius, paint=paint(stroke, True, width)))

    def line(self, a, b, color, width=1.0, dash=None):
        p = paint(color, True, width)
        p.stroke_cap = ft.StrokeCap.ROUND
        if dash:
            p.stroke_dash_pattern = dash
        self.s.append(cv.Line(a[0], a[1], b[0], b[1], paint=p))

    def circle(self, c, r, fill=None, stroke=None, width=1.0):
        if fill:
            self.s.append(cv.Circle(c[0], c[1], r, paint=paint(fill)))
        if stroke:
            self.s.append(cv.Circle(c[0], c[1], r, paint=paint(stroke, True, width)))

    def poly(self, pts, color):
        els = [cv.Path.MoveTo(*pts[0])] + [cv.Path.LineTo(*p) for p in pts[1:]] + [cv.Path.Close()]
        self.s.append(cv.Path(els, paint=paint(color)))

    def text(self, x, y, txt, size=13, color=INK, bold=False, align="left", italic=False):
        al = {"left": ft.Alignment.TOP_LEFT, "center": ft.Alignment.CENTER,
              "right": ft.Alignment.TOP_RIGHT}[align]
        self.s.append(cv.Text(x, y, str(txt), style=style(size, color, bold, italic), alignment=al))

    def arrow_head(self, tip, ux, uy, color, size=1.0):
        a, b = 11 * size, 6 * size
        self.poly([tip, (tip[0] - ux * a - uy * b, tip[1] - uy * a + ux * b),
                   (tip[0] - ux * a + uy * b, tip[1] - uy * a - ux * b)], color)


def pill(txt, bg, fg=WHITE, size=11, pad_h=9, pad_v=2):
    return ft.Container(ft.Text(txt, size=size, weight=ft.FontWeight.BOLD, font_family=FONT_BOLD, color=fg, no_wrap=True),
                        bgcolor=bg, border_radius=20,
                        padding=ft.Padding.symmetric(horizontal=pad_h, vertical=pad_v))


# ============================================================================ un taxi sur la carte
class TaxiView:
    """Un taxi = un contrôle Flet positionné sur la carte (Flet anime ses déplacements)."""

    ROUTE_W, ROUTE_H = 46, 54
    Q_H = 21

    def __init__(self, taxi):
        self.taxi = taxi
        num = taxi.name.split("-")[1]
        # forme « en route »
        self.tag = ft.Container(ft.Text("PANNE", size=9, weight=ft.FontWeight.BOLD, font_family=FONT_BOLD, color=WHITE),
                                bgcolor=RED, border_radius=4, height=14,
                                padding=ft.Padding.symmetric(horizontal=4), opacity=0)
        self.icon = ft.Icon(ft.Icons.LOCAL_TAXI, size=26, color=ORANGE)
        self.num = ft.Text(num, size=10, weight=ft.FontWeight.BOLD, font_family=FONT_BOLD, color=INK)
        self.badge = ft.Container(self.num, bgcolor=WHITE, border=ft.Border.all(1, LINE),
                                  border_radius=3, padding=ft.Padding.symmetric(horizontal=3))
        self.route = ft.Column([self.tag, self.icon, self.badge], spacing=0, tight=True,
                               horizontal_alignment=ft.CrossAxisAlignment.CENTER)
        # forme « en file » (dans la colonne de sa destination)
        self.qicon = ft.Icon(ft.Icons.LOCAL_TAXI, size=15, color=INK)
        self.qtxt = ft.Text(f"T{num}", size=10, weight=ft.FontWeight.BOLD, font_family=FONT_BOLD, color=INK)
        self.dots = [ft.Container(width=4.6, height=4.6, border_radius=3) for _ in range(C.SEATS)]
        self.queue = ft.Row([self.qicon, ft.Column([self.qtxt, ft.Row(self.dots, spacing=1.2)],
                                                   spacing=0, tight=True)],
                            spacing=3, vertical_alignment=ft.CrossAxisAlignment.CENTER)
        self.ctrl = ft.Container(self.route, left=0, top=0, width=self.ROUTE_W, height=self.ROUTE_H,
                                 alignment=ft.Alignment.CENTER,
                                 animate_position=ft.Animation(int(1000 / FPS) + 20, ft.AnimationCurve.LINEAR))
        self.mode = "route"
        self.tip = ""


# ============================================================================ l'application
class App:
    def __init__(self, page: ft.Page, scenario=2, seed=7):
        self.page = page
        self.seed = seed
        self.speed_i = 2
        self.running = False
        self.only_protocols = True
        self.q = QLearner(C.Q_ALPHA, C.Q_GAMMA, epsilon=0.0)
        qpath = os.path.join(HERE, "q_table.json")
        if os.path.exists(qpath):
            self.q.load(qpath)
        self.q.alpha = 0.0
        self.stepper = None        # mode pas à pas (libre ou guidé)
        self.guided = None         # scénario guidé en cours
        self.phase = None          # intro | steps | outro (scénario guidé)
        self.waiting = False       # True : on cherche la prochaine étape
        self.auto_t = 0.0
        self.anim = 0.0
        self.acc_time = 0.0
        self.end_shown = False
        self._sig_sniffer = None
        self._sig_seq = None
        self.scenario = scenario
        self.world = World(self.scenario, seed=self.seed, q_learner=self.q)
        self.build_ui()
        self.reset(scenario)

    # ================================================================== construction de l'écran
    def build_ui(self):
        p = self.page
        p.title = "SMA Grands taxis — Oujda (Master IASD)"
        p.bgcolor = BG
        p.padding = 0
        p.theme_mode = ft.ThemeMode.LIGHT
        p.fonts = {FONT: "fonts/Geist-Regular.ttf", FONT_BOLD: "fonts/Geist-Bold.ttf",
                   "Roboto": "fonts/Roboto.ttf"}
        p.theme = ft.Theme(color_scheme_seed=TEAL, font_family=FONT)

        # ---- carte
        self.static_canvas = cv.Canvas([], width=MAP_W, height=MAP_H)
        self.dyn_canvas = cv.Canvas([], width=MAP_W, height=MAP_H)
        self.hl_canvas = cv.Canvas([], width=MAP_W, height=MAP_H)
        self.scen_label = ft.Text("", size=13, weight=ft.FontWeight.BOLD, font_family=FONT_BOLD, color=TEAL)
        self.taxi_views = []
        self.map_stack = ft.Stack([], width=MAP_W, height=MAP_H)
        self.toast_box = ft.Container(visible=False, left=0, right=0, top=56,
                                      alignment=ft.Alignment.TOP_CENTER)

        # ---- panneau du bas : statistiques
        self.t_clock = ft.Text("06:00", size=34, weight=ft.FontWeight.BOLD, font_family=FONT_BOLD, color=INK)
        self.t_ams = ft.Text("", size=13, weight=ft.FontWeight.BOLD, font_family=FONT_BOLD, color=INK)
        self.t_ams2 = ft.Text("", size=11, color=MUTED)
        self.t_df = ft.Text("", size=13, color=INK)
        self.t_acc = ft.Text("", size=13, color=INK)
        left = ft.Column([self.t_clock, ft.Text("heure simulée", size=11, color=MUTED),
                          ft.Container(height=6), self.t_ams, self.t_ams2, self.t_df, self.t_acc],
                         spacing=1, width=290)
        self.card_vals = []
        cards = []
        labels = ["Passagers servis", "Passagers perdus", "Attente moyenne", "Profit / taxi",
                  "Négociations", "Contract Net", "Pannes · secours", "Q-learning : négocier"]
        for lab in labels:
            v = ft.Text("", size=15, weight=ft.FontWeight.BOLD, font_family=FONT_BOLD, color=INK, no_wrap=True)
            self.card_vals.append(v)
            cards.append(ft.Container(ft.Column([ft.Text(lab, size=11, color=MUTED, no_wrap=True), v],
                                                spacing=3),
                                      width=122, height=56, bgcolor="#F8FAFB", border_radius=8,
                                      border=ft.Border.all(1, LINE), padding=ft.Padding.only(left=9, top=7)))
        grid = ft.Column([ft.Row(cards[:4], spacing=8), ft.Row(cards[4:], spacing=8)], spacing=8)
        self.stats_view = ft.Row([left, grid], spacing=14, vertical_alignment=ft.CrossAxisAlignment.START)

        # ---- panneau du bas : carte d'explication (mode pas à pas)
        self.c_step = ft.Container()
        self.c_mode = ft.Text("", size=13, weight=ft.FontWeight.BOLD, font_family=FONT_BOLD, color=TEAL)
        self.c_clock = ft.Text("", size=20, weight=ft.FontWeight.BOLD, font_family=FONT_BOLD, color=INK)
        self.c_badge = ft.Container()
        self.c_title = ft.Text("", size=16, weight=ft.FontWeight.BOLD, font_family=FONT_BOLD, color=INK, max_lines=1,
                               overflow=ft.TextOverflow.ELLIPSIS, expand=True)
        self.c_concept = ft.Container()
        self.c_text = ft.Text("", size=14, color=INK, max_lines=3, overflow=ft.TextOverflow.ELLIPSIS,
                              style=ft.TextStyle(font_family=FONT, font_family_fallback=FALLBACK))
        self.c_foot = ft.Text("", size=11, color=MUTED, expand=True, no_wrap=True,
                              overflow=ft.TextOverflow.ELLIPSIS)
        self.c_progress = ft.ProgressBar(value=0, color=TEAL, bgcolor=LINE, bar_height=3, visible=False)
        self.btn_quit = self.mkbtn("Quitter", None, lambda e: self.act(self.quit_step), small=True)
        self.btn_next = self.mkbtn("Suivant", ft.Icons.SKIP_NEXT, lambda e: self.act(self.next_step),
                                   small=True, primary=True)
        self.step_view = ft.Column([
            ft.Row([self.c_step, self.c_mode, ft.Container(expand=True), self.c_clock,
                    ft.Container(width=6), self.btn_quit, self.btn_next],
                   vertical_alignment=ft.CrossAxisAlignment.CENTER, spacing=6),
            ft.Row([self.c_badge, self.c_title], vertical_alignment=ft.CrossAxisAlignment.CENTER, spacing=10),
            ft.Row([self.c_concept]),
            ft.Container(self.c_text, height=60),
            ft.Row([self.c_foot]),
            self.c_progress,
        ], spacing=4, visible=False)
        self.bottom = ft.Container(ft.Stack([self.stats_view, self.step_view]),
                                   left=8, top=MAP_H, width=MAP_W - 16, height=H - MAP_H - 62,
                                   bgcolor=PANEL, border_radius=10, border=ft.Border.all(1, LINE),
                                   padding=ft.Padding.symmetric(horizontal=16, vertical=10))

        # ---- barre de boutons
        self.btn_play = self.mkbtn("Lancer", ft.Icons.PLAY_ARROW, lambda e: self.act(self.toggle), primary=True)
        self.speed_label = ft.Text("", size=11, color=MUTED, width=38, text_align=ft.TextAlign.CENTER)
        self.scen_btns = [self.mkbtn(f"Scénario {i}", None, (lambda k: (lambda e: self.act(lambda: self.reset(k))))(i))
                          for i in (1, 2, 3)]
        self.btn_step = self.mkbtn("Pas à pas", ft.Icons.STAIRS, lambda e: self.act(self.toggle_step))
        self.btn_guided = self.mkbtn("Scénarios guidés", ft.Icons.LIST, lambda e: self.act(self.toggle_menu))
        self.btn_panne = self.mkbtn("Panne", ft.Icons.WARNING_AMBER, lambda e: self.act(self.provoke_breakdown))
        bar = ft.Row([
            self.btn_play,
            self.iconbtn(ft.Icons.REMOVE, "Moins vite (−)", lambda e: self.act(lambda: self.change_speed(-1))),
            self.speed_label,
            self.iconbtn(ft.Icons.ADD, "Plus vite (+)", lambda e: self.act(lambda: self.change_speed(1))),
            *self.scen_btns,
            self.iconbtn(ft.Icons.REPLAY, "Recommencer (R)", lambda e: self.act(self.reset)),
            self.btn_step, self.btn_guided, self.btn_panne,
        ], spacing=4, left=8, top=H - 52, width=MAP_W - 8, height=40,
            vertical_alignment=ft.CrossAxisAlignment.CENTER)

        # ---- sniffer
        self.btn_filter = ft.TextButton("Filtre : protocoles", on_click=lambda e: self.act(self.toggle_filter),
                                        style=ft.ButtonStyle(text_style=ft.TextStyle(size=12)))
        self.sniff_col = ft.Column([], spacing=2)
        sniffer = ft.Container(ft.Column([
            ft.Row([ft.Text("Sniffer — messages FIPA-ACL", size=16, weight=ft.FontWeight.BOLD, font_family=FONT_BOLD, color=INK),
                    ft.Container(expand=True), self.btn_filter],
                   vertical_alignment=ft.CrossAxisAlignment.CENTER),
            self.sniff_col], spacing=4),
            left=SIDE_X, top=8, width=W - SIDE_X - 8, height=SEQ_Y - 14, bgcolor=PANEL,
            border_radius=10, border=ft.Border.all(1, LINE),
            padding=ft.Padding.only(left=12, right=10, top=4))

        # ---- diagramme de séquence
        self.seq_canvas = cv.Canvas([], width=W - SIDE_X - 8, height=H - SEQ_Y - 8)
        seq = ft.Container(self.seq_canvas, left=SIDE_X, top=SEQ_Y, width=W - SIDE_X - 8,
                           height=H - SEQ_Y - 8, bgcolor=PANEL, border_radius=10,
                           border=ft.Border.all(1, LINE))

        # ---- menu des scénarios guidés (boîte de dialogue)
        self.menu = self.build_menu()

        self.root = ft.Container(
            ft.Stack([self.map_stack, self.bottom, bar, sniffer, seq], width=W, height=H),
            width=W, height=H, scale=ft.Scale(1.0, alignment=ft.Alignment.TOP_LEFT))
        p.on_resize = lambda e: self.fit()
        p.on_keyboard_event = self.on_key
        p.add(self.root)
        self.fit()

    def fit(self):
        """Met l'interface à l'échelle de la fenêtre (comme un zoom)."""
        pw, ph = self.page.width or W, self.page.height or H
        s = max(0.45, min(pw / W, ph / H))
        self.root.scale = ft.Scale(s, alignment=ft.Alignment.TOP_LEFT)
        self.page.update()

    def mkbtn(self, label, icon, on_click, primary=False, small=False):
        b = ft.Button(content=ft.Text(label, size=12 if small else 13), icon=icon, on_click=on_click,
                      height=30 if small else 34,
                      style=ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=8),
                                           padding=ft.Padding.symmetric(horizontal=8),
                                           elevation=0))
        b.data = {"primary": primary}
        self.paint_btn(b, primary)
        return b

    def paint_btn(self, b, active):
        b.bgcolor = TEAL if active else "#E8EBEF"
        b.color = WHITE if active else INK
        b.icon_color = WHITE if active else INK

    def iconbtn(self, icon, tip, on_click):
        return ft.IconButton(icon, tooltip=tip, on_click=on_click, icon_size=18, icon_color=INK,
                             bgcolor="#E8EBEF", width=34, height=34,
                             style=ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=8)))

    def build_menu(self):
        cards = []
        for i, g in enumerate(GUIDED):
            c = ft.Container(
                ft.Column([
                    ft.Row([ft.Container(ft.Text(str(i + 1), size=13, weight=ft.FontWeight.BOLD, font_family=FONT_BOLD, color=WHITE),
                                         width=26, height=26, bgcolor=TEAL, border_radius=13,
                                         alignment=ft.Alignment.CENTER),
                            ft.Text(g.title, size=14, weight=ft.FontWeight.BOLD, font_family=FONT_BOLD, color=INK, expand=True)],
                           vertical_alignment=ft.CrossAxisAlignment.START),
                    ft.Text(g.short, size=12, color=MUTED),
                    ft.Container(expand=True),
                    ft.Row([pill(g.concepts, PURPLE_BG, PURPLE_DARK, size=10), ft.Container(expand=True),
                            ft.Text(f"sc. {g.scenario}", size=10, color=MUTED)]),
                ], spacing=6),
                width=262, height=128, bgcolor=WHITE, border_radius=9, border=ft.Border.all(1, LINE),
                padding=12, ink=True,
                on_click=(lambda gg: (lambda e: self.act(lambda: self.choose_guided(gg))))(g))
            cards.append(c)
        rows = [ft.Row(cards[k:k + 3], spacing=12) for k in (0, 3, 6)]
        free = ft.Container(
            ft.Row([ft.Icon(ft.Icons.STAIRS, color=TEAL, size=20),
                    ft.Text("Pas à pas libre : la simulation complète (tous les agents), arrêtée à chaque "
                            "message important — touche S", size=13, color=INK, expand=True)]),
            width=810, height=44, bgcolor=WHITE, border_radius=9, border=ft.Border.all(1, LINE),
            padding=ft.Padding.symmetric(horizontal=12), ink=True,
            on_click=lambda e: self.act(lambda: (self.close_menu(), self.toggle_step())))
        return ft.AlertDialog(
            title=ft.Text("Scénarios guidés", size=20, weight=ft.FontWeight.BOLD, font_family=FONT_BOLD),
            content=ft.Column([ft.Text("Chaque scénario prépare une situation, puis s'arrête à chaque "
                                       "message pour l'expliquer.", size=12, color=MUTED),
                               *rows, free], spacing=12, tight=True, width=810),
            actions=[ft.TextButton("Fermer", on_click=lambda e: self.close_menu())],
            bgcolor=BG)

    # ================================================================== état (même logique qu'avant)
    def act(self, fn):
        """Exécute une action de bouton puis rafraîchit l'écran."""
        fn()
        self._sync_buttons()
        self.render(force=True)

    def reset(self, scenario=None):
        if scenario is not None:
            self.scenario = scenario
        if self.guided is not None and scenario is None:
            self.start_guided(self.guided)          # « Recommencer » rejoue le scénario guidé
            return
        self.stepper = None
        self.guided = None
        self.phase = None
        self.waiting = False
        self.end_shown = False
        self.set_world(World(self.scenario, seed=self.seed, q_learner=self.q))
        self.running = False
        self._sync_buttons()

    def set_world(self, world):
        self.world = world
        self.build_static()
        self.taxi_views = [TaxiView(t) for t in self.world.taxis]
        legend = self.build_legend()
        self.map_stack.controls = [self.static_canvas, self.dyn_canvas,
                                   ft.Container(self.scen_label, left=22, top=42), legend,
                                   *[v.ctrl for v in self.taxi_views], self.hl_canvas, self.toast_box]
        self._sig_sniffer = self._sig_seq = None

    def _sync_buttons(self):
        step = self.stepper is not None
        if step:
            label = "Pause" if self.running else "Auto"
        else:
            label = "Pause" if self.running else "Lancer"
        self.btn_play.content = ft.Text(label, size=13)
        self.btn_play.icon = ft.Icons.PAUSE if self.running else ft.Icons.PLAY_ARROW
        for i, b in enumerate(self.scen_btns, start=1):
            self.paint_btn(b, i == self.scenario and self.guided is None)
        self.btn_filter.content = "Filtre : protocoles" if self.only_protocols else "Filtre : tous"
        self.paint_btn(self.btn_step, step and self.guided is None)
        self.paint_btn(self.btn_guided, self.guided is not None)
        self.btn_next.content = ft.Text({"intro": "Commencer", "outro": "Autre scénario"}.get(self.phase, "Suivant"),
                                        size=12)
        self.speed_label.value = f"×{SPEEDS[self.speed_i]}\nmin/s"

    def toggle(self):
        if self.world.finished:
            self.reset()
        self.running = not self.running
        self.auto_t = 0.0

    # ------------------------------------------------------------------ mode pas à pas
    def free_relevant(self, item):
        """Étapes montrées en pas à pas libre (filtre « protocoles » = étapes importantes)."""
        if isinstance(item, Event):
            return item.kind in ("decision", "q", "panne", "coord") or not self.only_protocols
        if not self.only_protocols:
            return True
        return item.performative in PROTOCOL_PERFS or item.protocol in STEP_EXTRA

    def toggle_step(self):
        if self.stepper is not None and self.guided is None:
            self.quit_step()
            return
        self.leave_guided_world()
        self.stepper = Stepper(self.world, self.free_relevant)
        self.phase = "steps"
        self.waiting = True
        self.running = False

    def leave_guided_world(self):
        if self.guided is not None:          # on quitte un scénario guidé : simulation normale
            self.guided = None
            self.set_world(World(self.scenario, seed=self.seed, q_learner=self.q))

    def quit_step(self):
        if self.stepper is not None:
            self.stepper.finish_tick()
        self.stepper = None
        self.phase = None
        self.waiting = False
        self.running = False
        self.leave_guided_world()

    def choose_guided(self, g):
        self.close_menu()
        self.start_guided(g)

    def start_guided(self, g):
        if self.stepper is not None:
            self.stepper.finish_tick()
        self.guided = g
        self.scenario = g.scenario
        world, self.stepper = g.build(self.q)
        self.set_world(world)
        self.phase = "intro"
        self.waiting = False
        self.running = False

    def next_step(self):
        if self.stepper is None:
            return
        self.auto_t = 0.0
        if self.phase == "intro":
            self.phase = "steps"
            self.waiting = True
        elif self.phase == "outro":
            self.running = False
            self.open_menu()
        elif not self.waiting:
            self.waiting = True

    def update_step(self, dt):
        """Appelé à chaque image en mode pas à pas."""
        if self.phase != "steps":
            return
        if self.waiting:
            # avance rapide (les taxis roulent) jusqu'à la prochaine étape intéressante
            self.acc_time += dt * SPEEDS[self.speed_i] * 4
            budget = int(self.acc_time)
            self.acc_time -= budget
            item = self.stepper.advance(budget)
            if item is not None:
                self.waiting = False
                self.anim = 0.0
            elif self.stepper.done or self.world.finished:
                self.waiting = False
                if self.guided is not None:
                    self.phase = "outro"
                    self.running = False
                else:
                    self.quit_step()
                self._sync_buttons()
        elif self.running:
            self.auto_t += dt
            if self.auto_t >= AUTO_DELAY:
                self.next_step()
                self._sync_buttons()

    def toggle_menu(self):
        self.open_menu()

    def open_menu(self):
        self.page.show_dialog(self.menu)

    def close_menu(self):
        if self.menu.open:
            self.page.pop_dialog()

    def provoke_breakdown(self):
        if self.guided is not None:
            self.show_toast("Pendant un scénario guidé, la panne est déjà préparée (scénario 9).")
            return
        t = self.world.force_breakdown()
        if t is None:
            self.show_toast("Aucun taxi chargé en route pour le moment : relancez un peu la simulation.")
        else:
            self.show_toast(f"{t.name} tombe en panne sur la route {t.position()[0]} → {t.position()[1]} !")

    def show_toast(self, txt):
        self.toast_box.content = ft.Container(
            ft.Row([ft.Icon(ft.Icons.WARNING_AMBER, color=AMBER, size=18),
                    ft.Text(txt, size=13, weight=ft.FontWeight.BOLD, font_family=FONT_BOLD, color=WHITE)], tight=True),
            bgcolor=INK, border_radius=9, padding=ft.Padding.symmetric(horizontal=14, vertical=8))
        self.toast_box.visible = True
        self.toast_until = time.perf_counter() + 3.5

    def change_speed(self, d):
        self.speed_i = max(0, min(len(SPEEDS) - 1, self.speed_i + d))

    def toggle_filter(self):
        self.only_protocols = not self.only_protocols

    def on_key(self, e: ft.KeyboardEvent):
        k = (e.key or "").lower()
        step = self.stepper is not None
        if k == "escape":
            if self.menu.open:
                self.close_menu()
            elif step:
                self.quit_step()
        elif k in ("arrow right", "enter", "numpad enter") and step:
            self.next_step()
        elif k in (" ", "space") and step:
            self.next_step()
        elif k == "s":
            self.toggle_step()
        elif k == "g":
            self.open_menu()
        elif k == "p":
            self.provoke_breakdown()
        elif k == "a" and step:
            self.toggle()
        elif k in (" ", "space"):
            self.toggle()
        elif k in ("+", "=", "numpad add"):
            self.change_speed(1)
        elif k in ("-", "numpad subtract"):
            self.change_speed(-1)
        elif k in ("1", "2", "3", "numpad 1", "numpad 2", "numpad 3"):
            self.reset(int(k[-1]))
        elif k == "r":
            self.reset()
        elif k == "f":
            self.toggle_filter()
        else:
            return
        self._sync_buttons()
        self.render(force=True)

    # ================================================================== boucle
    async def loop(self):
        last = time.perf_counter()
        while True:
            now = time.perf_counter()
            dt = min(0.25, now - last)
            last = now
            self.anim += dt
            if self.stepper is not None:
                self.update_step(dt)
            elif self.running and not self.world.finished:
                self.acc_time += dt * SPEEDS[self.speed_i]
                while self.acc_time >= 1 and not self.world.finished:
                    self.acc_time -= 1
                    self.world.step()
                if self.world.finished:
                    self.running = False
                    self._sync_buttons()
            try:
                self.render()
            except Exception as exc:              # l'interface ne doit jamais s'arrêter
                print("render:", exc)
            await asyncio.sleep(max(0.0, 1 / FPS - (time.perf_counter() - now)))

    def render(self, force=False):
        if self.toast_box.visible and time.perf_counter() > getattr(self, "toast_until", 0):
            self.toast_box.visible = False
        self.scen_label.value = C.SCENARIOS[self.scenario]
        self.draw_dynamic()
        self.update_taxis()
        self.draw_highlight()
        if self.stepper is not None:
            self.stats_view.visible, self.step_view.visible = False, True
            self.update_step_card()
        else:
            self.stats_view.visible, self.step_view.visible = True, False
            self.update_stats()
        self.update_sniffer(force)
        self.update_sequence(force)
        if self.world.finished and self.stepper is None and not self.end_shown:
            self.end_shown = True
            self.show_end()
        self.page.update()

    # ================================================================== carte : géométrie
    def station_rect(self, city):
        """Rectangle de la station : une colonne par destination."""
        x, y = STATION_POS[city]
        n = len(self.world.stations[city].destinations)
        return Rect(x, y, max(ST_MIN_W, ST_PAD * 2 + n * COL_W), ST_H)

    def anchor(self, city, other):
        """Point où la route quitte le rectangle de la station en direction de l'autre ville."""
        r, o = self.station_rect(city), self.station_rect(other)
        cx, cy = r.centerx, r.centery
        dx, dy = o.centerx - cx, o.centery - cy
        tx = (r.w / 2) / abs(dx) if dx else float("inf")
        ty = (r.h / 2) / abs(dy) if dy else float("inf")
        t = min(tx, ty)
        return cx + dx * t, cy + dy * t

    def column_rect(self, city, dest):
        r = self.station_rect(city)
        dests = self.world.stations[city].destinations
        i = dests.index(dest)
        cw = (r.w - 2 * ST_PAD) / len(dests)
        return Rect(r.x + ST_PAD + i * cw, r.y + 30, cw - 6, ST_H - 38)

    def slot_center(self, t):
        st = self.world.stations[t.at]
        q = list(st.taxi_queue.get(t.dest, []))
        idx = q.index(t.name) if t.name in q else len(q)
        c = self.column_rect(t.at, t.dest)
        idx = min(idx, MAX_SLOTS - 1)
        return c.centerx, c.y + 32 + idx * SLOT_H

    def taxi_pos(self, t):
        if t.state in ("route", "panne") and t.seg is not None:
            src, dst, pr = t.position()
            a, b = self.anchor(src, dst), self.anchor(dst, src)
            x, y = a[0] + (b[0] - a[0]) * pr, a[1] + (b[1] - a[1]) * pr
            dx, dy = b[0] - a[0], b[1] - a[1]
            n = math.hypot(dx, dy) or 1
            lane = -15 if t.mission else 3                   # le taxi de secours se gare à côté
            return x - dy / n * lane, y + dx / n * lane      # voie de droite
        return self.slot_center(t)

    def agent_pos(self, name):
        """Position d'un agent sur la carte (pour dessiner les flèches des messages)."""
        if name == "Coordinateur":
            return COORD_POS
        ag = self.world.platform.ams.get(name)
        if name.startswith("Station-"):
            r = self.station_rect(name.split("-", 1)[1])
            return r.centerx, r.y + 12
        if isinstance(ag, TaxiAgent):
            return self.taxi_pos(ag)
        if isinstance(ag, PassengerAgent):
            taxi = self.world.platform.ams.get(ag.taxi) if ag.taxi else None
            if taxi is not None and ag.state in ("taxi", "route"):
                x, y = self.taxi_pos(taxi)
                return x, y + 10
            c = self.column_rect(ag.origin, ag.dest)
            return c.x + 12, c.bottom - 14
        return None

    # ================================================================== carte : dessin
    def build_static(self):
        """Ce qui ne bouge pas : fond, routes, cadres des stations, étiquettes, coordinateur."""
        pen = Pen()
        pen.rect(8, 8, MAP_W - 16, MAP_H - 16, fill=PANEL, stroke=LINE, radius=10)
        pen.text(22, 16, "Région de l'Oriental — lignes de grands taxis", 16, INK, bold=True)
        for a, b, dur, price, n in self.world.lines:
            pa, pb = self.anchor(a, b), self.anchor(b, a)
            pen.line(pa, pb, ROAD, 12)
            pen.line(pa, pb, WHITE, 1.2, dash=[6, 6])                # marquage central
        for city in C.CITIES:
            r = self.station_rect(city)
            pen.rect(r.x + 2, r.y + 3, r.w, r.h, fill="#E2E7ED", radius=10)  # ombre
            pen.rect(r.x, r.y, r.w, r.h, fill=WHITE, radius=10)
            pen.s.append(cv.Rect(r.x, r.y, r.w, 24, paint=paint(INK),
                                 border_radius=ft.BorderRadius.only(top_left=10, top_right=10)))
            pen.rect(r.x, r.y, r.w, r.h, stroke=INK, width=2, radius=10)
            pen.text(r.centerx, r.y + 12, f"Station {city}", 13, WHITE, bold=True, align="center")
        for a, b, dur, price, n in self.world.lines:      # étiquettes des routes
            pa, pb = self.anchor(a, b), self.anchor(b, a)
            mx, my = (pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2
            dx, dy = pb[0] - pa[0], pb[1] - pa[1]
            n_ = math.hypot(dx, dy) or 1
            ox, oy = dy / n_ * 18, -dx / n_ * 18
            if oy > 0:
                ox, oy = -ox, -oy
            cx, cy = mx + ox, my + oy
            pen.rect(cx - 46, cy - 8, 92, 16, fill=WHITE, stroke=LINE, radius=8)
            pen.text(cx, cy, f"{dur} min · {price} DH", 10, MUTED, align="center")
        x, y = COORD_POS
        pen.rect(x - 64, y - 17, 128, 34, fill=PURPLE_BG, stroke=PURPLE, width=2, radius=9)
        pen.text(x, y, "Coordinateur", 13, PURPLE_DARK, bold=True, align="center")
        self.static_canvas.shapes = pen.s

    def build_legend(self):
        def row(icon_color, label, ring=False, box=None):
            if box:
                ic = ft.Container(ft.Icon(ft.Icons.LOCAL_TAXI, size=13, color=INK), width=22, height=15,
                                  bgcolor=box[0], border=ft.Border.all(2 if box[2] else 1, box[1]),
                                  border_radius=4, alignment=ft.Alignment.CENTER)
            elif ring:
                ic = ft.Container(width=16, height=16, border_radius=8, border=ft.Border.all(1.5, PURPLE),
                                  bgcolor=PURPLE_BG)
            else:
                ic = ft.Icon(ft.Icons.LOCAL_TAXI, size=17, color=icon_color)
            return ft.Row([ft.Container(ic, width=24, alignment=ft.Alignment.CENTER),
                           ft.Text(label, size=12, color=MUTED)], spacing=4, height=18)
        line_row = ft.Row([ft.Container(ft.Container(height=2, bgcolor=PURPLE), width=24),
                           ft.Text("message Contract Net", size=12, color=MUTED)], spacing=4, height=18)
        return ft.Column([
            row(None, "en file (points = places vendues)", box=("#FFFBEB", ORANGE_DARK, False)),
            row(ORANGE, "en route, pas plein"),
            row(GREEN, "en route, plein"),
            row("#94A3B8", "trajet à vide (Contract Net)"),
            row(None, "négociation en cours", box=("#FFFBEB", AMBER, True)),
            line_row,
            ft.Row([row(RED, "en panne"), row(None, "secours", ring=True)], spacing=10),
        ], spacing=0, left=598, top=16)

    def draw_dynamic(self):
        """Ce qui change à chaque image : colonnes des stations, liens Contract Net, anneaux."""
        pen = Pen()
        for city in C.CITIES:
            st = self.world.stations[city]
            for d in st.destinations:
                c = self.column_rect(city, d)
                waiting = len(st.pass_queue[d])
                alert = waiting >= 8 and not st.taxi_queue[d]
                pen.rect(c.x, c.y, c.w, c.h, fill="#FEF2F2" if alert else "#F6F8FA",
                         stroke=RED if alert else LINE, radius=6)
                pen.text(c.centerx, c.y + 9, f"→ {d}", 11, "#C81E1E" if alert else INK, bold=True, align="center")
                pen.line((c.x + 6, c.y + 18), (c.right - 6, c.y + 18), LINE, 1)
                col = "#C81E1E" if alert else MUTED
                px, py = c.x + 12, c.bottom - 12                  # petit passager
                pen.circle((px, py - 5), 2.6, fill=col)
                pen.poly([(px - 4, py + 5), (px + 4, py + 5), (px + 2.5, py - 1.5), (px - 2.5, py - 1.5)], col)
                pen.text(c.x + 21, c.bottom - 19, f"{waiting} en attente", 10, col, bold=alert)
                extra = len(st.taxi_queue[d]) - MAX_SLOTS
                if extra > 0:
                    pen.text(c.centerx, c.bottom - 34, f"+{extra} taxi(s)", 10, MUTED, align="center")
        # liens Contract Net récents (coordinateur ↔ taxis)
        now = self.world.platform.time
        for msg in list(self.world.platform.acc.log)[-120:]:
            if msg.protocol != acl.PROTO_CONTRACT_NET or now - msg.time > 15:
                continue
            for r in msg.receivers + [msg.sender]:
                ag = self.world.platform.ams.get(r)
                if isinstance(ag, TaxiAgent):
                    pen.line(COORD_POS, self.taxi_pos(ag), PERF_COLORS.get(msg.performative, MUTED), 2)
        # anneaux : taxi en panne (pulse) et taxi de secours
        for t in self.world.taxis:
            if t.state not in ("route", "panne"):
                continue
            x, y = self.taxi_pos(t)
            if t.state == "panne":
                r = 17 + 3 * math.sin(self.anim * 5)
                pen.circle((x, y), r, fill="#FECACA", stroke=RED, width=1.5)
            if t.mission:
                pen.circle((x, y), 19, fill=PURPLE_BG, stroke=PURPLE, width=1.5)
        self.dyn_canvas.shapes = pen.s

    def update_taxis(self):
        for v in self.taxi_views:
            t = v.taxi
            x, y = self.taxi_pos(t)
            k = len(t.passengers)
            if t.state in ("route", "panne"):
                if v.mode != "route":
                    v.mode = "route"
                    v.ctrl.content = v.route
                    v.ctrl.width, v.ctrl.height = v.ROUTE_W, v.ROUTE_H
                    v.ctrl.bgcolor, v.ctrl.border = None, None
                if t.state == "panne":
                    color = RED
                elif t.trip_empty:
                    color = "#94A3B8"
                elif k >= C.SEATS:
                    color = GREEN
                else:
                    color = ORANGE
                v.icon.color = color
                v.tag.opacity = 1 if t.state == "panne" else 0
                v.badge.border = ft.Border.all(1, PURPLE if t.cnet else (RED if t.state == "panne" else LINE))
                v.ctrl.left, v.ctrl.top = x - v.ROUTE_W / 2, y - 27
            else:
                w = min(78, self.column_rect(t.at, t.dest).w - 8)
                if v.mode != "queue":
                    v.mode = "queue"
                    v.ctrl.content = v.queue
                v.ctrl.width, v.ctrl.height = w, v.Q_H
                head = t.is_head or k > 0
                v.ctrl.bgcolor = "#FFFBEB" if head else WHITE
                if t.nego:
                    v.ctrl.border = ft.Border.all(3, AMBER)
                else:
                    v.ctrl.border = ft.Border.all(1.5 if head else 1, ORANGE_DARK if head else LINE)
                v.ctrl.border_radius = 5
                v.qicon.color = ORANGE if k else "#9AA3AF"
                for i, dot in enumerate(v.dots):
                    if k > i:
                        dot.bgcolor, dot.border = ORANGE_DARK, None
                    else:
                        dot.bgcolor, dot.border = None, ft.Border.all(1, "#BEC4CC")
                v.ctrl.left, v.ctrl.top = x - w / 2, y - v.Q_H / 2
            tip = self.taxi_tooltip(t)
            if tip != v.tip:
                v.tip = tip
                v.ctrl.tooltip = tip

    def taxi_tooltip(self, t):
        lines = [t.name, f"ligne {t.line_id}", f"état : {t.state}", f"passagers : {len(t.passengers)}/6",
                 f"revenu : {round(t.revenue)} DH · carburant : {round(t.fuel)} DH"]
        if t.nego:
            lines.append(f"négocie à {t.nego['prix']} DH/place")
        if t.state == "panne":
            lines.append(f"en panne, réparé à {clock(t.broken_until)}")
        if t.mission:
            lines.append(f"mission de secours ({t.mission}) pour {t.rescue['taxi']}")
        return "\n".join(lines)

    def draw_highlight(self):
        """Mode pas à pas : flèche animée de l'émetteur vers le destinataire."""
        pen = Pen()
        item = self.stepper.current if (self.stepper is not None and self.phase == "steps") else None
        if item is not None and isinstance(item, Event):
            p = self.agent_pos(item.agent)
            if p:
                col = EVENT_COLORS.get(item.kind, MUTED)
                r = 20 + 4 * math.sin(self.anim * 4)
                pen.circle(p, r, stroke=col, width=3)
                pen.circle(p, r + 7, stroke=col, width=1.2)
        elif item is not None:
            src = self.agent_pos(item.sender)
            col = PERF_COLORS.get(item.performative, MUTED)
            if src is not None:
                f = (self.anim * 0.8) % 1.0
                for r in item.receivers[:8]:
                    dst = self.agent_pos(r)
                    if dst is None or math.dist(src, dst) < 4:
                        continue
                    pen.line(src, dst, WHITE, 7)
                    pen.line(src, dst, col, 3)
                    dx, dy = dst[0] - src[0], dst[1] - src[1]
                    n = math.hypot(dx, dy) or 1
                    ux, uy = dx / n, dy / n
                    pen.arrow_head((dst[0] - ux * 6, dst[1] - uy * 6), ux, uy, col)
                    px, py = src[0] + dx * f, src[1] + dy * f            # l'enveloppe qui voyage
                    pen.rect(px - 9, py - 6.5, 18, 13, fill=WHITE, stroke=col, width=1.6, radius=2)
                    pen.line((px - 8, py - 5.5), (px, py + 1), col, 1.3)
                    pen.line((px + 8, py - 5.5), (px, py + 1), col, 1.3)
                pen.circle(src, 6, fill=col)
                pen.circle(src, 2.5, fill=WHITE)
        self.hl_canvas.shapes = pen.s

    # ================================================================== panneau du bas
    def update_stats(self):
        w = self.world
        m = w.metrics
        self.t_clock.value = clock(w.platform.time)
        n_pass = sum(1 for a in w.platform.ams.agents.values() if isinstance(a, PassengerAgent))
        self.t_ams.value = f"AMS : {len(w.platform.ams.agents)} agents vivants"
        self.t_ams2.value = f"{n_pass} passagers · {len(w.taxis)} taxis · 4 stations · 1 coordinateur"
        self.t_df.value = f"DF : {w.platform.df.count()} services publiés"
        self.t_acc.value = f"ACC : {w.platform.acc.total} messages FIPA-ACL"
        profit = sum(t.revenue - t.fuel for t in w.taxis) / len(w.taxis)
        vals = [f"{m.served_n}", f"{m.abandons} ({100 * m.abandon_rate:.0f} %)", f"{m.avg_wait:.1f} min",
                f"{profit:.0f} DH", f"{m.nego_success} / {m.nego_attempts}", f"{m.cnet_awards} attribués",
                f"{m.breakdowns} · {m.rescues} réussis",
                f"{m.q_choices[1]} fois" if w.scenario == 3 else "inactif"]
        for t, v in zip(self.card_vals, vals):
            t.value = v

    def set_pill(self, holder, txt, bg, fg=WHITE, size=11):
        holder.content = pill(txt, bg, fg, size)

    def update_step_card(self):
        st = self.stepper
        self.c_clock.value = clock(self.world.platform.time)
        mode = self.guided.title if self.guided else "Pas à pas libre"
        self.c_progress.visible = False
        self.btn_quit.visible = True
        self.c_badge.visible = True
        if self.phase == "intro":
            self.set_pill(self.c_step, "SCÉNARIO GUIDÉ", TEAL)
            self.c_mode.value = ""
            self.c_badge.visible = False
            self.c_title.value = self.guided.title
            self.c_title.size = 18
            self.set_pill(self.c_concept, self.guided.concepts, PURPLE_BG, PURPLE_DARK)
            self.c_text.value = self.guided.intro
            self.c_foot.value = "Appuyez sur « Commencer » (ou Espace / →)."
            return
        if self.phase == "outro":
            self.set_pill(self.c_step, "CONCLUSION", GREEN)
            self.c_mode.value = ""
            self.c_badge.visible = False
            self.c_title.value = f"{self.guided.title} — {len(st.shown)} étapes"
            self.c_title.size = 18
            self.set_pill(self.c_concept, self.guided.concepts, PURPLE_BG, PURPLE_DARK)
            self.c_text.value = self.guided.outro
            self.c_foot.value = "« Recommencer » rejoue ce scénario ; « Autre scénario » ouvre la liste."
            return
        self.c_title.size = 16
        item = st.current
        n = len(st.shown)
        if item is None or self.waiting:
            self.set_pill(self.c_step, f"ÉTAPE {n + 1}" if n else "PRÊT", MUTED)
            self.c_mode.value = mode
            self.c_badge.visible = False
            dots = "." * (1 + int(self.anim * 3) % 3)
            self.c_title.value = "Avance rapide jusqu'à la prochaine étape" + dots
            self.c_concept.content = None
            self.c_text.value = "Les taxis roulent ; aucun message important pour l'instant."
            self.c_foot.value = ""
            return
        e = explain(item, self.world)
        self.set_pill(self.c_step, f"ÉTAPE {n}", TEAL)
        self.c_mode.value = mode
        if isinstance(item, Event):
            self.set_pill(self.c_badge, EVENT_LABELS.get(item.kind, "INFO"), EVENT_COLORS.get(item.kind, MUTED), size=12)
        else:
            self.set_pill(self.c_badge, item.performative, PERF_COLORS.get(item.performative, MUTED), size=12)
        self.c_title.value = e["title"]
        self.set_pill(self.c_concept, e["concept"], PURPLE_BG, PURPLE_DARK)
        self.c_text.value = e["text"]
        foot = []
        if st.skipped:
            foot.append(f"+{st.skipped} message(s) identique(s) traité(s) automatiquement")
        if isinstance(item, acl.ACLMessage) and item.protocol:
            foot.append(f"protocole : {item.protocol}")
        self.c_foot.value = " · ".join(foot)
        if self.running:
            self.c_progress.visible = True
            self.c_progress.value = min(1.0, self.auto_t / AUTO_DELAY)

    # ================================================================== sniffer
    def filtered_log(self):
        log = list(self.world.platform.acc.log)
        if self.only_protocols:
            log = [m for m in log if m.performative in PROTOCOL_PERFS]
        return log

    def update_sniffer(self, force=False):
        log = self.filtered_log()[-22:]
        cur = self.stepper.current if self.stepper is not None else None
        sig = (id(self.world), self.world.platform.acc.total, id(cur), self.only_protocols)
        if sig == self._sig_sniffer and not force:
            return
        self._sig_sniffer = sig
        rows = []
        for msg in log:
            rec = msg.receivers[0] if len(msg.receivers) == 1 else f"{len(msg.receivers)} agents"
            col = PERF_COLORS.get(msg.performative, MUTED)
            rows.append(ft.Container(ft.Row([
                ft.Text(clock(msg.time), size=11, color=MUTED, width=38),
                ft.Text(f"{short(msg.sender)} → {short(rec)}", size=11, color=INK, width=150, no_wrap=True,
                        overflow=ft.TextOverflow.ELLIPSIS),
                ft.Container(ft.Text(msg.performative.replace("_PROPOSAL", "_PROP."), size=10,
                                     weight=ft.FontWeight.BOLD, font_family=FONT_BOLD, color=WHITE),
                             bgcolor=col, border_radius=4, width=112, height=16, alignment=ft.Alignment.CENTER),
                ft.Text(msg.short_content(30), size=11, color=MUTED, expand=True, no_wrap=True,
                        overflow=ft.TextOverflow.ELLIPSIS),
            ], spacing=6, vertical_alignment=ft.CrossAxisAlignment.CENTER),
                bgcolor="#FFF7D6" if msg is cur else None, border_radius=4, height=16.5,
                padding=ft.Padding.symmetric(horizontal=2)))
        self.sniff_col.controls = rows

    # ================================================================== diagramme de séquence
    def last_conversation(self):
        convs, order = {}, []
        for m in self.world.platform.acc.log:
            if m.protocol in (acl.PROTO_NEGOCIATION, acl.PROTO_CONTRACT_NET) and m.conversation_id:
                if m.conversation_id not in convs:
                    convs[m.conversation_id] = []
                    order.append(m.conversation_id)
                convs[m.conversation_id].append(m)
        for cid in reversed(order):
            if len(convs[cid]) >= 3:
                return convs[cid]
        return None

    def update_sequence(self, force=False):
        if self.stepper is not None:
            st = self.stepper
            sig = ("step", id(self.world), len(st.messages), id(st.current), self.waiting)
        else:
            msgs = self.last_conversation()
            sig = ("conv", id(self.world), msgs[0].conversation_id if msgs else None, len(msgs or []))
        if sig == self._sig_seq and not force:
            return
        self._sig_seq = sig
        pen = Pen()
        if self.stepper is not None:
            self.draw_step_sequence(pen)
        else:
            self.draw_conv_sequence(pen, msgs)
        self.seq_canvas.shapes = pen.s

    def lifelines(self, pen, parts, top, bottom, wbox=72):
        span_w = W - SIDE_X - 8
        span = (span_w - 96) / max(1, len(parts) - 1) if len(parts) > 1 else 0
        xs = {p: 48 + i * span for i, p in enumerate(parts)}
        for p_, x in xs.items():
            pen.line((x, top + 10), (x, bottom), LINE, 1)
            pen.rect(x - wbox / 2, top - 11, wbox, 22, fill="#EEF2F7", stroke=INK, radius=5)
            pen.text(x, top, short(p_), 11, INK, bold=True, align="center")
        return xs

    def seq_arrow(self, pen, xa, xb, y, col, label, thick=1.6):
        d = 1 if xb > xa else -1
        pen.line((xa, y), (xb - 6 * d, y), col, thick)
        pen.poly([(xb, y), (xb - 8 * d, y - 4.5), (xb - 8 * d, y + 4.5)], col)
        pen.text((xa + xb) / 2, y - 8, label, 10, col, bold=True, align="center")

    def draw_conv_sequence(self, pen, msgs):
        h = H - SEQ_Y - 8
        if not msgs:
            pen.text(14, 10, "Diagramme de séquence", 16, INK, bold=True)
            pen.text(14, 40, "En attente d'une négociation ou d'un Contract Net…", 12, MUTED)
            return
        proto = "Négociation du départ" if msgs[0].protocol == acl.PROTO_NEGOCIATION else \
            ("Contract Net (secours)" if msgs[0].conversation_id.startswith("secours") else "Contract Net")
        pen.text(14, 10, f"Diagramme de séquence — {proto}", 16, INK, bold=True)
        pen.text(14, 32, msgs[0].conversation_id, 11, MUTED)
        parts = []
        for m in msgs:
            for a in [m.sender] + m.receivers:
                if a not in parts:
                    parts.append(a)
        parts = parts[:7]
        top, bottom = 58, h - 10
        xs = self.lifelines(pen, parts, top, bottom)
        arrows = [(m, r) for m in msgs for r in m.receivers if m.sender in xs and r in xs][:15]
        step = min(18, (bottom - top - 26) / max(1, len(arrows)))
        for i, (m, r) in enumerate(arrows):
            y = top + 26 + i * step
            label = m.performative + (f" {m.content['prix']}" if "prix" in m.content else "") \
                + (f" coût={m.content['cout']}" if "cout" in m.content else "")
            self.seq_arrow(pen, xs[m.sender], xs[r], y, PERF_COLORS.get(m.performative, MUTED), label)

    def draw_step_sequence(self, pen):
        st = self.stepper
        h = H - SEQ_Y - 8
        title = self.guided.title if self.guided else "pas à pas"
        pen.text(14, 10, f"Diagramme de séquence — {title}", 16, INK, bold=True)
        msgs = st.messages
        if not msgs:
            pen.text(14, 40, "Les messages apparaîtront ici, étape par étape.", 12, MUTED)
            return
        n_pass = len({n for m in msgs for n in [m.sender] + m.receivers if n.startswith("Passager")})

        def key(name):
            return "Passagers" if name.startswith("Passager") and n_pass > 2 else name

        arrows = []
        for m in msgs:
            seen = set()
            for r in m.receivers:
                a = (key(m.sender), key(r))
                if a in seen or a[0] == a[1]:
                    continue
                seen.add(a)
                if arrows and arrows[-1][0] is not m and arrows[-1][1:3] == a \
                        and arrows[-1][0].performative == m.performative \
                        and arrows[-1][0].content.get("event") == m.content.get("event"):
                    arrows[-1][3] += 1                       # même flèche répétée : ×N
                    if m is st.current:
                        arrows[-1][0] = m
                    continue
                arrows.append([m, a[0], a[1], 1])
        arrows = arrows[-13:]
        parts = []
        for _, s_, r_, _ in arrows:
            for p_ in (s_, r_):
                if p_ not in parts:
                    parts.append(p_)
        parts = parts[:6]
        top, bottom = 50, h - 6
        xs = self.lifelines(pen, parts, top, bottom, wbox=80)
        arrows = [a for a in arrows if a[1] in xs and a[2] in xs]
        step = min(21, (bottom - top - 22) / max(1, len(arrows)))
        for i, (m, a, b, cnt) in enumerate(arrows):
            y = top + 26 + i * step
            col = PERF_COLORS.get(m.performative, MUTED)
            current = m is st.current and not self.waiting
            if current:
                pen.rect(8, y - 15, W - SIDE_X - 24, step + 2, fill="#FFF7D6", radius=4)
            ev = m.content.get("event") or m.content.get("action") or m.content.get("mission") or ""
            label = m.performative + (f" ({ev})" if ev else "") + (f" ×{cnt}" if cnt > 1 else "")
            if "cout" in m.content:
                label += f" {m.content['cout']}"
            self.seq_arrow(pen, xs[a], xs[b], y, col, label, 2.6 if current else 1.6)

    # ================================================================== fin de journée
    def show_end(self):
        summ = self.world.summary()
        lines = [f"Passagers servis : {summ['passagers_servis']}",
                 f"Passagers perdus : {summ['abandons']} ({summ['taux_abandon']} %)",
                 f"Attente moyenne : {summ['attente_moyenne_min']} min",
                 f"Profit moyen par taxi : {summ['profit_par_taxi_DH']} DH",
                 f"Négociations réussies : {summ['negociations_reussies']} / {summ['negociations']}",
                 f"Contract Net attribués : {summ['contract_net_attribues']}",
                 f"Pannes : {summ['pannes']} · secours réussis : {summ['secours_reussis']}",
                 f"Messages FIPA-ACL échangés : {summ['messages_ACL']}"]
        dlg = ft.AlertDialog(
            title=ft.Text("Fin de la journée (22:00)", weight=ft.FontWeight.BOLD, font_family=FONT_BOLD),
            content=ft.Column([ft.Text(l, size=15, weight=ft.FontWeight.BOLD, font_family=FONT_BOLD, color=INK) for l in lines]
                              + [ft.Text("Appuyez sur 1, 2 ou 3 pour un autre scénario.", size=12, color=MUTED)],
                              tight=True, spacing=8),
            actions=[ft.TextButton("Fermer", on_click=lambda e: self.page.pop_dialog())])
        self.page.show_dialog(dlg)


def run(scenario=2, seed=7, web=False, port=8550):
    """Lance l'application (fenêtre de bureau, ou navigateur avec web=True)."""
    async def main(page: ft.Page):
        page.window.width = 1420
        page.window.height = 900
        page.window.min_width = 800
        page.window.min_height = 500
        app = App(page, scenario=scenario, seed=seed)
        page.run_task(app.loop)

    assets = os.path.join(HERE, "assets")
    if web:
        ft.run(main, assets_dir=assets, view=ft.AppView.WEB_BROWSER, port=port, no_cdn=True)   # no_cdn : marche sans internet
    else:
        ft.run(main, assets_dir=assets)
