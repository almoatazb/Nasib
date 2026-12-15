#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Nasib — graphical interface (PyQt6).

    pip install PyQt6
    python nasib_gui.py

The window collects the settings that ``Nasib.py`` and ``nasib_validate.py`` read
from their command line and from the JSON configuration file, and starts them in a
separate process. Running them apart from the window keeps the window responsive,
returns the memory when a run ends, and lets Stop end a run. Nothing in the
analysis itself is changed by the interface.

Workflow (the same as in the README):
    1. Calibrate   ->  nasib_validate.py   (cross-text folds, open-set null, gap threshold)
    2. Analyse     ->  Nasib.py            (chunk votes, evidence levels, textual overlap)
"""
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

try:
    from PyQt6.QtCore import QLocale, QObject, QSettings, Qt, QTimer, QUrl, pyqtSignal
    from PyQt6.QtGui import (QAction, QColor, QDesktopServices, QFont, QKeySequence,
                             QShortcut, QSyntaxHighlighter, QTextCharFormat, QTextCursor)
    from PyQt6.QtWidgets import (
        QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
        QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView,
        QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
        QScrollArea, QSizePolicy, QSpinBox, QSplitter, QStatusBar, QTableWidget,
        QTableWidgetItem, QTabWidget, QTextEdit, QToolBar, QTreeWidget, QTreeWidgetItem,
        QVBoxLayout, QWidget)
except ImportError:  # pragma: no cover
    sys.stderr.write("The Nasib interface needs PyQt6:\n    pip install PyQt6\n")
    raise SystemExit(1)

TOOL_DIR = Path(__file__).resolve().parent
NASIB_PY = TOOL_DIR / "Nasib.py"
VALIDATE_PY = TOOL_DIR / "nasib_validate.py"


def _read_version():
    """Version string of Nasib.py, read as text (importing it would load numpy and the whole engine)."""
    try:
        m = re.search(r'^TOOL_VERSION\s*=\s*"([^"]+)"', NASIB_PY.read_text(encoding="utf-8"), re.M)
        if m:
            return m.group(1)
    except OSError:
        pass
    return "1.0.0"


VERSION = _read_version()
TOOL_NAME = "NASIB"
SUBTITLE = "Interpretable Arabic Authorship Attribution"
AUTHOR = "Almoataz B. Al-Said"
ORG = "Moataz Tools"
YEAR = "2026"

# Same structure as the Misbar palette; the accent is a calm indigo instead of teal.
C = {
    "bg":  "#F4F5F9", "bg2": "#E9ECF3", "bg3": "#FFFFFF",
    "bg4": "#DEE2EC", "inp": "#FFFFFF",
    "acc": "#4A5FA5", "acc2": "#394C8A", "ach": "#6577BA",
    "gold": "#8A5E1A",
    "grn": "#2E6B3E", "amb": "#8A5A00", "red": "#B03030",
    "pur": "#2F6F7E",
    "txt": "#1B1F2A", "tx2": "#464E62", "mut": "#858CA0",
    "bdr": "#C8CEDC", "bd2": "#A7AFC4", "sel": "#D8DFF2",
}

SS = f"""
QMainWindow,QWidget{{background:{C['bg']};color:{C['txt']};font-family:'Segoe UI','Noto Sans','DejaVu Sans',Arial;font-size:13px;}}
QMenuBar{{background:{C['bg2']};color:{C['txt']};border-bottom:1px solid {C['bdr']};padding:2px;}}
QMenuBar::item{{padding:5px 14px;border-radius:4px;}}
QMenuBar::item:selected{{background:{C['acc']};color:white;}}
QMenu{{background:{C['bg3']};border:1px solid {C['bdr']};border-radius:6px;padding:4px;color:{C['txt']};}}
QMenu::item{{padding:7px 20px;border-radius:4px;}}
QMenu::item:selected{{background:{C['sel']};color:{C['acc']};}}
QMenu::item:disabled{{color:{C['mut']};}}
QMenu::separator{{height:1px;background:{C['bdr']};margin:3px 8px;}}
QGroupBox{{background:{C['bg3']};border:1px solid {C['bdr']};border-radius:8px;
  margin-top:14px;padding:10px 10px 10px;
  font-size:11px;font-weight:bold;color:{C['acc']};letter-spacing:0.5px;}}
QGroupBox::title{{subcontrol-origin:margin;subcontrol-position:top left;
  left:12px;padding:0 6px;background:{C['bg3']};color:{C['acc']};}}
QPushButton{{background:{C['bg4']};color:{C['txt']};border:1px solid {C['bdr']};
  border-radius:6px;padding:7px 16px;font-weight:600;font-size:13px;}}
QPushButton:hover{{background:{C['acc']};color:white;border-color:{C['acc']};}}
QPushButton:disabled{{background:{C['bg2']};color:{C['mut']};border-color:{C['bdr']};}}
QPushButton#run{{background:{C['acc']};color:white;font-size:14px;font-weight:700;
  padding:9px 26px;border-radius:8px;min-width:140px;border:none;}}
QPushButton#run:hover{{background:{C['acc2']};color:white;}}
QPushButton#run:disabled{{background:{C['bg4']};color:{C['mut']};border:1px solid {C['bdr']};}}
QPushButton#cal{{background:white;color:{C['acc']};font-size:13px;font-weight:700;
  padding:9px 22px;border-radius:8px;min-width:110px;border:1px solid {C['acc']};}}
QPushButton#cal:hover{{background:{C['sel']};color:{C['acc2']};border-color:{C['acc2']};}}
QPushButton#cal:disabled{{background:{C['bg2']};color:{C['mut']};border:1px solid {C['bdr']};}}
QPushButton#stop{{background:white;color:{C['red']};font-size:13px;font-weight:600;
  padding:9px 22px;border-radius:8px;min-width:90px;border:1px solid {C['red']};}}
QPushButton#stop:hover{{background:{C['red']};color:white;}}
QPushButton#stop:disabled{{background:{C['bg2']};color:{C['mut']};border:1px solid {C['bdr']};}}
QPushButton#sec{{background:{C['bg2']};color:{C['tx2']};
  border:1px solid {C['bdr']};font-weight:normal;padding:5px 12px;}}
QPushButton#sec:hover{{background:{C['acc']};color:white;border-color:{C['acc']};}}
QPushButton#sec:disabled{{background:{C['bg2']};color:{C['mut']};}}
QLineEdit,QSpinBox,QDoubleSpinBox,QComboBox{{background:{C['inp']};border:1px solid {C['bd2']};
  border-radius:6px;padding:6px 10px;color:{C['txt']};font-size:13px;}}
QLineEdit:focus,QSpinBox:focus,QDoubleSpinBox:focus,QComboBox:focus{{border:2px solid {C['acc']};}}
QLineEdit:disabled,QSpinBox:disabled,QDoubleSpinBox:disabled,QComboBox:disabled{{background:{C['bg2']};color:{C['mut']};}}
QLineEdit#path{{font-size:12px;color:{C['tx2']};background:{C['inp']};}}
QComboBox::drop-down{{border:none;padding-right:8px;}}
QComboBox QAbstractItemView{{background:{C['bg3']};border:1px solid {C['bd2']};
  selection-background-color:{C['sel']};selection-color:{C['acc']};color:{C['txt']};padding:4px;}}
QTreeWidget,QTableWidget{{background:{C['inp']};border:1px solid {C['bdr']};border-radius:6px;
  alternate-background-color:{C['bg']};padding:3px;gridline-color:{C['bg4']};}}
QTreeWidget::item{{padding:4px 6px;}}
QTreeWidget::item:selected,QTableWidget::item:selected{{background:{C['sel']};color:{C['acc']};}}
QTableWidget::item{{padding:4px 6px;}}
QHeaderView::section{{background:{C['bg2']};color:{C['acc']};
  padding:7px 10px;border:none;border-right:1px solid {C['bdr']};
  border-bottom:2px solid {C['acc']};font-weight:700;font-size:11px;}}
QTextEdit,QPlainTextEdit{{background:{C['inp']};border:1px solid {C['bdr']};border-radius:6px;
  color:{C['txt']};font-family:'Consolas','DejaVu Sans Mono','Courier New',monospace;
  font-size:12px;padding:8px;}}
QProgressBar{{background:{C['bg4']};border:1px solid {C['bdr']};border-radius:5px;
  text-align:center;color:{C['acc2']};font-size:10px;font-weight:bold;min-height:16px;max-height:16px;}}
QProgressBar::chunk{{background:{C['acc']};border-radius:4px;}}
QTabWidget::pane{{border:1px solid {C['bdr']};border-radius:6px;
  background:{C['bg3']};top:-1px;}}
QTabBar::tab{{background:{C['bg2']};color:{C['tx2']};
  padding:8px 20px;border:1px solid {C['bdr']};border-bottom:none;
  border-radius:6px 6px 0 0;margin-right:2px;font-weight:600;font-size:12px;}}
QTabBar::tab:selected{{background:{C['bg3']};color:{C['acc']};border-bottom:3px solid {C['acc']};}}
QTabBar::tab:hover:!selected{{background:{C['bg4']};color:{C['txt']};}}
QScrollBar:vertical{{background:{C['bg2']};width:8px;margin:0;border-radius:4px;}}
QScrollBar::handle:vertical{{background:{C['bd2']};border-radius:4px;min-height:24px;}}
QScrollBar::handle:vertical:hover{{background:{C['acc']};}}
QScrollBar::add-line,QScrollBar::sub-line{{height:0;}}
QScrollBar:horizontal{{background:{C['bg2']};height:8px;border-radius:4px;}}
QScrollBar::handle:horizontal{{background:{C['bd2']};border-radius:4px;min-width:24px;}}
QCheckBox{{color:{C['txt']};spacing:8px;font-size:13px;}}
QCheckBox::indicator{{width:16px;height:16px;border:1px solid {C['bd2']};
  border-radius:4px;background:{C['inp']};}}
QCheckBox::indicator:checked{{background:{C['acc']};border-color:{C['acc2']};image:url(__TICK__);}}
QCheckBox:disabled{{color:{C['mut']};}}
QCheckBox::indicator:disabled{{background:{C['bg4']};border-color:{C['bdr']};image:none;}}
QToolTip{{background:{C['bg3']};color:{C['txt']};border:1px solid {C['bd2']};padding:4px 6px;}}
QStatusBar{{background:{C['bg2']};color:{C['tx2']};
  border-top:1px solid {C['bdr']};font-size:11px;padding:2px 10px;}}
QDialog{{background:{C['bg']};color:{C['txt']};}}
QSplitter::handle{{background:{C['bdr']};width:2px;}}
"""

_TICK = ""


def _stylesheet():
    return SS.replace("__TICK__", _TICK)


def _make_icons():
    """Draw the tick mark for check boxes and the window icon (no image files are shipped)."""
    global _TICK
    from PyQt6.QtGui import QIcon, QPainter, QPen, QPixmap
    from PyQt6.QtCore import QPointF, QRectF
    d = Path(tempfile.gettempdir()) / "nasib_gui_assets"
    d.mkdir(exist_ok=True)
    tick = d / "tick.png"
    pm = QPixmap(32, 32)
    pm.fill(Qt.GlobalColor.transparent)
    pt = QPainter(pm)
    pt.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor("white"), 4.2)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    pt.setPen(pen)
    pt.drawPolyline([QPointF(8, 17), QPointF(14, 23), QPointF(25, 10)])
    pt.end()
    pm.save(str(tick))
    _TICK = tick.as_posix()
    # Window icon: a rounded square with a small tree (a lineage: one source, two descendants).
    icon = QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256):
        ip = QPixmap(size, size)
        ip.fill(Qt.GlobalColor.transparent)
        q = QPainter(ip)
        q.setRenderHint(QPainter.RenderHint.Antialiasing)
        u = size / 64.0
        q.setPen(Qt.PenStyle.NoPen)
        q.setBrush(QColor(C["acc"]))
        q.drawRoundedRect(QRectF(2 * u, 2 * u, 60 * u, 60 * u), 14 * u, 14 * u)
        pen = QPen(QColor("white"), 4 * u)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        q.setPen(pen)
        q.setBrush(Qt.BrushStyle.NoBrush)
        q.drawPolyline([QPointF(18 * u, 46 * u), QPointF(18 * u, 32 * u), QPointF(46 * u, 32 * u),
                        QPointF(46 * u, 46 * u)])
        q.drawLine(QPointF(32 * u, 32 * u), QPointF(32 * u, 20 * u))
        q.setPen(Qt.PenStyle.NoPen)
        q.setBrush(QColor("white"))
        for cx, cy, r in ((32, 16, 6), (18, 48, 5), (46, 48, 5)):
            q.drawEllipse(QRectF((cx - r) * u, (cy - r) * u, 2 * r * u, 2 * r * u))
        q.end()
        icon.addPixmap(ip)
    return icon


# ──────────────────────────────── defaults and tables ────────────────────────────────
# Same defaults as configs/nasib_config.example.json and the command-line defaults.
FEATURES = [  # (config key, label, tooltip)
    ("ngram", "Word n-grams", "Overlap of word n-gram profiles."),
    ("function_words", "Function words", "Frequencies of the most frequent function words."),
    ("burrows", "Burrows’ Delta", "Delta on corpus-wide z-scores of the most frequent words."),
    ("sentence", "Sentence length", "Distribution of sentence lengths."),
    ("msttr", "MSTTR", "Mean segmental type-token ratio."),
    ("punctuation", "Punctuation", "Punctuation cadence."),
    ("morphology", "Morphological affixes", "Prefix and suffix patterns (no external analyzer)."),
    ("connectives", "Connectives", "Frequencies of discourse connectives."),
    ("word_lengths", "Word lengths", "Distribution of word lengths."),
    ("pos_proxies", "POS proxies", "Part-of-speech proxies from surface patterns."),
]
DEFAULT_WEIGHTS = dict(ngram=0.25, function_words=0.18, burrows=0.17, sentence=0.09, msttr=0.07,
                       punctuation=0.06, morphology=0.06, connectives=0.05, word_lengths=0.04,
                       pos_proxies=0.03)

DEFAULTS = dict(
    scoring="instance", aggregation="best", top_k=2, ngram_max=3, mfw_top_n=200, min_chars=500,
    min_profile_tokens=5000, norm_diacritics=True, norm_alef=True, norm_teh=True, norm_yeh=True,
    scope="all", group_regex=r"^(\d{2}) - ", internal_check=False,
    chunk=2000, max_probes=12, boot=2000, seed=42, dedup=0.2,
    baselines=True, svm=False, extras=True, evidence=True, preproc=False, text_level=False,
)
LIST_KEYS = ("aliases", "excluded", "editorial", "blocks", "markers")

# Keys of the JSON configuration that the window does not show; they are kept when a file is loaded and written back.
PASSTHROUGH_KEYS = ("translated_genres", "reference_label_patterns", "reference_file_patterns",
                    "unknown_translated_title_patterns", "min_tokens_measurable", "min_tokens_stable")

SCORINGS = [("instance", "Instance  ·  best-matching reference text"), ("profile", "Profile  ·  merged author profile")]
AGGREGATIONS = [("best", "Best file"), ("mean", "Mean of files"), ("topk_mean", "Mean of top-k files"),
                ("median", "Median of files")]

LEVELS = {  # key -> (label, foreground, background)
    "strong": ("STRONG", C["grn"], "#E3F0E7"),
    "supported": ("SUPPORTED", C["pur"], "#DFEEF1"),
    "leaning": ("LEANING", C["amb"], "#F6EBD3"),
    "indicative": ("INDICATIVE", C["acc"], "#E1E6F5"),
    "inconclusive": ("INCONCLUSIVE", C["tx2"], "#E9ECF3"),
    "no_match": ("NO MATCH", C["red"], "#F5E1E1"),
    "uncalibrated": ("UNCALIBRATED", C["mut"], "#EEF0F4"),
}

CITATION = ("Al-Said, A. B. (2026). Nasib: a multi-feature stylometric framework for Arabic "
            f"authorship attribution (Version {VERSION}) [Computer software]. "
            "https://github.com/almoatazb/Nasib")

_FOLD = re.compile(r"fold\s+(?P<n>\d+)/(?P<t>\d+)")
_OPEN = re.compile(r"open-set:\s*author removed")
_STAMP = re.compile(r"^\s*\[\d{2}:\d{2}:\d{2}\]\s*")
_STEP = re.compile(r"\[\d{2}:\d{2}:\d{2}\]\s+>>\s+(?P<step>.+?)\s*$")
_OUTDIR = re.compile(r"Output dir\s*:\s*(?P<d>.+?)/?\s*$")
_AUTHOR_HDR = re.compile(r"المؤلف\s*[:：]\s*(.+)")


def _open_path(path):
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


def _fmt_secs(s):
    s = int(s)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


class _Bridge(QObject):
    log = pyqtSignal(str)
    progress = pyqtSignal(int, str)       # percent (-1: unknown), label
    step = pyqtSignal(str)
    scanned = pyqtSignal(dict)
    finished = pyqtSignal(int)


class LogHL(QSyntaxHighlighter):
    def __init__(self, doc):
        super().__init__(doc)
        self._rules = []

        def r(pattern, colour, bold=False):
            fmt = QTextCharFormat()
            fmt.setForeground(QColor(colour))
            if bold:
                fmt.setFontWeight(QFont.Weight.Bold)
            self._rules.append((re.compile(pattern), fmt))

        r(r">>\s.*", C["pur"], True)
        r(r"\s+OK\s{2}.*", C["grn"])
        r(r"^\[(ERROR|STOP)\].*|^\s*ERROR:.*|Traceback.*|\w*Error:.*", C["red"], True)
        r(r"\s!!\s.*|^\[WARN\].*", C["amb"], True)
        r(r"^\[(DONE)\].*", C["grn"], True)
        r(r"^\[INFO\].*", C["acc"])
        r(r"EVIDENCE LEVEL.*|TOP-RANKED CANDIDATE.*", C["acc2"], True)
        r(r"\[\d{2}:\d{2}:\d{2}\]", C["gold"])

    def highlightBlock(self, text):
        for pattern, fmt in self._rules:
            for m in pattern.finditer(text):
                self.setFormat(m.start(), m.end() - m.start(), fmt)


class StatCard(QFrame):
    def __init__(self, label, val="—", color=None):
        super().__init__()
        color = color or C["acc"]
        self.setStyleSheet(
            f"QFrame{{background:{C['bg3']};border:1px solid {C['bdr']};"
            f"border-top:3px solid {color};border-radius:7px;}}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(1)
        self._v = QLabel(val)
        self._v.setStyleSheet(f"font-size:20px;font-weight:700;color:{color};background:transparent;border:none;")
        self._v.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl = QLabel(label.upper())
        lbl.setStyleSheet(f"font-size:9px;color:{C['mut']};font-weight:600;letter-spacing:0.8px;"
                          "background:transparent;border:none;")
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self._v)
        lay.addWidget(lbl)

    def set(self, v):
        self._v.setText(v)


class AboutDlg(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"About {TOOL_NAME.title()}")
        self.setMinimumWidth(540)
        self.setStyleSheet(_stylesheet())
        lay = QVBoxLayout(self)
        lay.setContentsMargins(26, 20, 26, 16)
        lay.setSpacing(10)
        t = QLabel(f"{TOOL_NAME}  v{VERSION}")
        t.setStyleSheet(f"font-size:24px;font-weight:900;color:{C['acc']};letter-spacing:4px;"
                        "background:transparent;border:none;")
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(t)
        sub = QLabel(SUBTITLE)
        sub.setStyleSheet(f"font-size:13px;color:{C['tx2']};background:transparent;border:none;")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(sub)
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet(f"color:{C['acc']};")
        lay.addWidget(sep)
        for k, v in [("Author", AUTHOR), ("Affiliation", "Kuwait University / Cairo University"),
                     ("Organization", ORG), ("Year", YEAR), ("Licence", "MIT"),
                     ("Source", "github.com/almoatazb/Nasib")]:
            row = QHBoxLayout()
            kl = QLabel(f"{k}:")
            kl.setStyleSheet(f"color:{C['mut']};font-weight:bold;min-width:110px;background:transparent;border:none;")
            vl = QLabel(v)
            vl.setStyleSheet("background:transparent;border:none;")
            row.addWidget(kl)
            row.addWidget(vl)
            row.addStretch()
            lay.addLayout(row)
        note = QLabel("Levels describe how consistently the stylistic evidence points to one candidate. "
                      "They are not probabilities of authorship; attributions are hypotheses for "
                      "philological corroboration.")
        note.setWordWrap(True)
        note.setStyleSheet(f"color:{C['tx2']};font-size:11px;background:transparent;border:none;margin-top:6px;")
        lay.addWidget(note)
        hdr = QLabel("Please cite this tool:")
        hdr.setStyleSheet(f"color:{C['gold']};font-weight:bold;font-size:12px;"
                          "background:transparent;border:none;margin-top:8px;")
        lay.addWidget(hdr)
        cite = QTextEdit()
        cite.setReadOnly(True)
        cite.setFixedHeight(84)
        cite.setPlainText(CITATION)
        cite.setStyleSheet(f"background:{C['bg']};border:1px solid {C['bdr']};border-radius:6px;"
                           f"font-size:11px;color:{C['acc']};padding:8px;")
        lay.addWidget(cite)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)


class ListsDlg(QDialog):
    """Text lists of the configuration: aliases, excluded labels, editorial apparatus, markers."""

    PAGES = [
        ("aliases", "Author aliases",
         "One per line:   label  =>  canonical author name.\n"
         "Labels are matched after normalization; use it to merge spellings of one author."),
        ("excluded", "Excluded labels",
         "One regular expression per line. A label that matches is not an individual author "
         "(anonymous, scripture, collections) and is left out of the candidate pool."),
        ("editorial", "Editorial lines",
         "One regular expression per line. Lines that match are removed as editorial apparatus."),
        ("blocks", "Editorial blocks",
         "One block per line:   start_regex  =>  end_regex.   Everything from a start line "
         "to the next end line is removed."),
        ("markers", "Markers",
         "One distinctive word per line (# starts a comment). A plain word is matched with its prefixes, "
         "suffixes and inflection; =word matches that exact word only; re:pattern is a regular expression."),
    ]

    def __init__(self, parent, values):
        super().__init__(parent)
        self.setWindowTitle("Configuration lists")
        self.setMinimumSize(640, 460)
        self.setStyleSheet(_stylesheet())
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 14, 14, 12)
        self.tabs = QTabWidget()
        self.edits = {}
        for key, title, hint in self.PAGES:
            w = QWidget()
            wl = QVBoxLayout(w)
            wl.setContentsMargins(10, 10, 10, 10)
            note = QLabel(hint)
            note.setWordWrap(True)
            note.setStyleSheet(f"color:{C['tx2']};font-size:11px;background:transparent;border:none;")
            wl.addWidget(note)
            ed = QPlainTextEdit()
            ed.setPlainText(values.get(key, ""))
            ed.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
            self.edits[key] = ed
            wl.addWidget(ed, 1)
            self.tabs.addTab(w, title)
        lay.addWidget(self.tabs, 1)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self._ok)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)

    def _ok(self):
        try:
            _parse_lists({k: e.toPlainText() for k, e in self.edits.items()})
        except ValueError as e:
            QMessageBox.warning(self, "Configuration lists", str(e))
            return
        self.accept()

    def values(self):
        return {k: e.toPlainText().strip("\n") for k, e in self.edits.items()}


def _lines(text):
    return [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]


def _parse_lists(lists):
    """Text of the lists dialog -> configuration values. Raises ValueError with a readable message."""
    out = {}
    aliases = {}
    for ln in _lines(lists.get("aliases", "")):
        if "=>" not in ln:
            raise ValueError(f"Author aliases: the line “{ln[:60]}” needs the form  label  =>  canonical name.")
        a, b = (x.strip() for x in ln.split("=>", 1))
        if not a or not b:
            raise ValueError(f"Author aliases: the line “{ln[:60]}” has an empty side.")
        aliases[a] = b
    out["author_aliases"] = aliases
    for key, cfg_key, title in (("excluded", "candidate_exclude_patterns", "Excluded labels"),
                                ("editorial", "editorial_patterns", "Editorial lines")):
        pats = _lines(lists.get(key, ""))
        for p in pats:
            try:
                re.compile(p)
            except re.error as e:
                raise ValueError(f"{title}: “{p[:60]}” is not a valid regular expression ({e}).")
        out[cfg_key] = pats
    blocks = []
    for ln in _lines(lists.get("blocks", "")):
        if "=>" not in ln:
            raise ValueError(f"Editorial blocks: the line “{ln[:60]}” needs the form  start  =>  end.")
        a, b = (x.strip() for x in ln.split("=>", 1))
        for p in (a, b):
            try:
                re.compile(p)
            except re.error as e:
                raise ValueError(f"Editorial blocks: “{p[:60]}” is not a valid regular expression ({e}).")
        blocks.append([a, b])
    out["editorial_blocks"] = blocks
    out["markers"] = _lines(lists.get("markers", ""))
    return out


def _lists_to_text(cfg):
    """Configuration values -> text of the lists dialog."""
    return dict(
        aliases="\n".join(f"{k}  =>  {v}" for k, v in (cfg.get("author_aliases") or {}).items()),
        excluded="\n".join(cfg.get("candidate_exclude_patterns") or []),
        editorial="\n".join(cfg.get("editorial_patterns") or []),
        blocks="\n".join(f"{p[0]}  =>  {p[1]}" for p in (cfg.get("editorial_blocks") or [])),
        markers="\n".join(str(m) for m in (cfg.get("markers") or [])),
    )


# ───────────────────────────────────── main window ─────────────────────────────────────
class NasibWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{TOOL_NAME}  v{VERSION}  ·  {SUBTITLE}  |  Al-Said {YEAR}")
        self.setMinimumSize(1100, 680)
        self.resize(1300, 820)
        self.setStyleSheet(_stylesheet())
        self.setAcceptDrops(True)
        self._qs = QSettings(ORG, "Nasib")
        self._bridge = _Bridge()
        self._proc = None
        self._tmp_files = []
        self._queue = []
        self._job = None
        self._t0 = None
        self._stopped = False
        self._scan_token = 0
        self._scan = {}
        self._out_default = True
        self._lists = {k: "" for k in LIST_KEYS}
        self._extra_cfg = {}
        self._results_dir = None
        self._cal_dir = None
        self._p_max = 0
        self._counts = {}
        self._run_out = None
        self._bridge.log.connect(self._on_log)
        self._bridge.progress.connect(self._on_progress)
        self._bridge.step.connect(self._on_step)
        self._bridge.scanned.connect(self._on_scanned)
        self._bridge.finished.connect(self._on_finished)
        self._build_menu()
        self._build_toolbar()
        self._build_body()
        QShortcut(QKeySequence("F5"), self, self._run_analysis)
        QShortcut(QKeySequence("F6"), self, self._run_calibration)
        QShortcut(QKeySequence("F7"), self, self._run_both)
        QShortcut(QKeySequence("Escape"), self, self._stop)
        QShortcut(QKeySequence("Ctrl+L"), self, lambda: self.log_view.clear())
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._load_settings()
        self._on_scoring()
        self._on_scope()
        self._update_weight_total()
        self._update_lists_note()
        self._cal_changed()
        self._set_status("Ready  ·  choose a corpus folder, calibrate, then analyse", "green")

    # ───────────────────────────── menu & toolbar ─────────────────────────────
    def _act(self, menu, label, shortcut, slot):
        a = QAction(label, self)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
            a.setShortcutVisibleInContextMenu(True)
        a.triggered.connect(slot)
        menu.addAction(a)
        return a

    def _build_menu(self):
        mb = self.menuBar()
        fm = mb.addMenu("&File")
        self._act(fm, "Open Corpus Folder…", "Ctrl+O", self._browse_corpus)
        self._act(fm, "Set Output Folder…", "", self._browse_output)
        fm.addSeparator()
        self._act(fm, "Load Configuration…", "", self._load_config_file)
        self._act(fm, "Save Configuration…", "", self._save_config_file)
        fm.addSeparator()
        self._act(fm, "Save Log…", "Ctrl+S", self._save_log)
        fm.addSeparator()
        self._act(fm, "Quit", "Ctrl+Q", self.close)
        am = mb.addMenu("&Analysis")
        self._act_run = self._act(am, "Analyse Unknown Texts", "F5", self._run_analysis)
        self._act_cal = self._act(am, "Calibrate on Known Authors", "F6", self._run_calibration)
        self._act_both = self._act(am, "Calibrate, then Analyse", "F7", self._run_both)
        self._act_stop = self._act(am, "Stop", "Escape", self._stop)
        self._act_stop.setEnabled(False)
        am.addSeparator()
        self._act_boiler = self._act(am, "Find Shared Boilerplate Lines", "", self._run_boilerplate)
        self._act_audit = self._act(am, "Audit Author Labels", "", self._run_audit)
        am.addSeparator()
        self._act(am, "Restore Default Settings", "", self._restore_defaults)
        vm = mb.addMenu("&View")
        self._act(vm, "Clear Log", "Ctrl+L", lambda: self.log_view.clear())
        self._act(vm, "Log Tab", "", lambda: self.tabs.setCurrentIndex(0))
        self._act(vm, "Attribution Tab", "", lambda: self.tabs.setCurrentIndex(1))
        self._act(vm, "Calibration Tab", "", lambda: self.tabs.setCurrentIndex(2))
        self._act(vm, "Files Tab", "", lambda: self.tabs.setCurrentIndex(3))
        hm = mb.addMenu("&Help")
        self._act(hm, "README", "", lambda: self._open_tool_file("README.md"))
        self._act(hm, "About Nasib", "", lambda: AboutDlg(self).exec())

    def _build_toolbar(self):
        tb = QToolBar()
        tb.setMovable(False)
        tb.setStyleSheet(f"QToolBar{{background:{C['bg3']};border-bottom:1px solid {C['bdr']};"
                         "padding:6px 18px;spacing:10px;}")
        self.addToolBar(tb)
        title = QLabel(f"  {TOOL_NAME}  v{VERSION}")
        title.setStyleSheet(f"font-size:20px;font-weight:700;color:{C['acc']};letter-spacing:3px;"
                            "background:transparent;border:none;")
        tb.addWidget(title)
        sub = QLabel(f"&nbsp;&nbsp;{SUBTITLE}<br>&nbsp;&nbsp;{AUTHOR}&nbsp;&nbsp;·&nbsp;&nbsp;{ORG}&nbsp;&nbsp;·&nbsp;&nbsp;{YEAR}")
        sub.setStyleSheet(f"font-size:11px;color:{C['mut']};background:transparent;border:none;")
        tb.addWidget(sub)
        sp = QWidget()
        sp.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        sp.setStyleSheet("background:transparent;")
        tb.addWidget(sp)
        self.btn_cal = QPushButton("Calibrate")
        self.btn_cal.setObjectName("cal")
        self.btn_cal.setFixedHeight(36)
        self.btn_cal.setToolTip("Calibrate on the known authors: cross-text folds, open-set null, gap threshold  [F6]")
        self.btn_cal.clicked.connect(self._run_calibration)
        tb.addWidget(self.btn_cal)
        self.btn_run = QPushButton("▶  Analyse")
        self.btn_run.setObjectName("run")
        self.btn_run.setFixedHeight(36)
        self.btn_run.setToolTip("Attribute the unknown texts  [F5]")
        self.btn_run.clicked.connect(self._run_analysis)
        tb.addWidget(self.btn_run)
        self.btn_stop = QPushButton("■  Stop")
        self.btn_stop.setObjectName("stop")
        self.btn_stop.setFixedHeight(36)
        self.btn_stop.setEnabled(False)
        self.btn_stop.setToolTip("Stop the run  [Esc]")
        self.btn_stop.clicked.connect(self._stop)
        tb.addWidget(self.btn_stop)

    # ───────────────────────────────── body ──────────────────────────────────
    def _build_body(self):
        cw = QWidget()
        self.setCentralWidget(cw)
        root = QVBoxLayout(cw)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        spl = QSplitter(Qt.Orientation.Horizontal)
        spl.setHandleWidth(3)
        spl.addWidget(self._left())
        spl.addWidget(self._right())
        spl.setSizes([470, 830])
        spl.setStretchFactor(1, 1)
        root.addWidget(spl)
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self._status_lbl = QLabel()
        self._status_lbl.setStyleSheet("background:transparent;border:none;")
        self.status_bar.addWidget(self._status_lbl, 1)
        self._elapsed_lbl = QLabel("")
        self._elapsed_lbl.setStyleSheet(f"color:{C['mut']};background:transparent;border:none;")
        self.status_bar.addPermanentWidget(self._elapsed_lbl)

    def _lbl(self, t):
        l = QLabel(t)
        l.setStyleSheet(f"color:{C['acc']};font-size:10px;font-weight:bold;letter-spacing:1px;"
                        "background:transparent;border:none;")
        return l

    def _note(self, t):
        l = QLabel(t)
        l.setWordWrap(True)
        l.setStyleSheet(f"color:{C['tx2']};font-size:11px;background:transparent;border:none;")
        return l

    def _left(self):
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setMinimumWidth(470)
        sc.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        sc.setStyleSheet(f"QScrollArea{{border:none;background:{C['bg']};}}")
        w = QWidget()
        w.setStyleSheet(f"background:{C['bg']};")
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 8, 10)
        lay.setSpacing(6)
        lay.addWidget(self._paths_grp())
        lay.addWidget(self._scoring_grp())
        lay.addWidget(self._weights_grp())
        lay.addWidget(self._text_grp())
        lay.addWidget(self._candidates_grp())
        lay.addWidget(self._calib_grp())
        lay.addStretch()
        sc.setWidget(w)
        return sc

    def _path_row(self, lay, label, placeholder, slot):
        lay.addWidget(self._lbl(label))
        r = QHBoxLayout()
        r.setSpacing(6)
        e = QLineEdit()
        e.setObjectName("path")
        e.setPlaceholderText(placeholder)
        e.setFixedHeight(30)
        e.setMinimumWidth(60)
        r.addWidget(e)
        b = QPushButton("…")
        b.setObjectName("sec")
        b.setFixedSize(36, 30)
        b.clicked.connect(slot)
        r.addWidget(b)
        lay.addLayout(r)
        return e

    def _spin(self, lo, hi, tip=""):
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setFixedHeight(30)
        s.setToolTip(tip)
        s.setButtonSymbols(QSpinBox.ButtonSymbols.PlusMinus)
        return s

    def _paths_grp(self):
        grp = QGroupBox("CORPUS && OUTPUT")
        lay = QVBoxLayout(grp)
        lay.setContentsMargins(8, 12, 8, 8)
        lay.setSpacing(6)
        self.corpus_edit = self._path_row(lay, "CORPUS FOLDER",
                                          "Folder with UnknownTexts/ and KnownAuthors/", self._browse_corpus)
        self.corpus_edit.editingFinished.connect(self._corpus_changed)
        self.corpus_info = self._note("No folder selected.")
        lay.addWidget(self.corpus_info)
        self.output_edit = self._path_row(lay, "OUTPUT FOLDER", "Created if it does not exist", self._browse_output)
        self.output_edit.textEdited.connect(lambda _t: setattr(self, "_out_default", False))
        self.cal_edit = self._path_row(lay, "CALIBRATION FILE  (for analysis)",
                                       "nasib_calibration.json from a calibration run", self._browse_cal)
        self.cal_info = self._note("")
        lay.addWidget(self.cal_info)
        self.cal_edit.textChanged.connect(self._cal_changed)
        self.genre_edit = self._path_row(lay, "GENRE MAP  (optional)", "CSV with the columns file,genre",
                                         self._browse_genre)
        return grp

    def _scoring_grp(self):
        grp = QGroupBox("SCORING")
        g = QGridLayout(grp)
        g.setContentsMargins(8, 12, 8, 8)
        g.setSpacing(6)
        g.addWidget(self._lbl("AUTHOR SCORE"), 0, 0, 1, 2)
        self.scoring_combo = QComboBox()
        self.scoring_combo.setFixedHeight(30)
        self.scoring_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.scoring_combo.setMinimumContentsLength(10)
        for k, t in SCORINGS:
            self.scoring_combo.addItem(t, k)
        self.scoring_combo.currentIndexChanged.connect(self._on_scoring)
        g.addWidget(self.scoring_combo, 1, 0, 1, 2)
        g.addWidget(self._lbl("AGGREGATION"), 2, 0)
        g.addWidget(self._lbl("TOP-K"), 2, 1)
        self.agg_combo = QComboBox()
        self.agg_combo.setFixedHeight(30)
        self.agg_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.agg_combo.setMinimumContentsLength(8)
        for k, t in AGGREGATIONS:
            self.agg_combo.addItem(t, k)
        self.agg_combo.currentIndexChanged.connect(self._on_scoring)
        self.sp_topk = self._spin(1, 50, "Number of files averaged when the aggregation is “Mean of top-k files”.")
        g.addWidget(self.agg_combo, 3, 0)
        g.addWidget(self.sp_topk, 3, 1)
        self.scoring_note = self._note("")
        g.addWidget(self.scoring_note, 4, 0, 1, 2)
        g.addWidget(self._lbl("MAXIMUM N-GRAM ORDER"), 5, 0)
        g.addWidget(self._lbl("MOST FREQUENT WORDS (DELTA)"), 5, 1)
        self.sp_ngram = self._spin(1, 10, "Word n-grams of orders 1 to this value (the example configuration uses 3).")
        self.sp_mfw = self._spin(10, 5000, "Number of most frequent words used by Burrows’ Delta.")
        g.addWidget(self.sp_ngram, 6, 0)
        g.addWidget(self.sp_mfw, 6, 1)
        g.addWidget(self._lbl("MIN. CHARACTERS PER TEXT"), 7, 0)
        g.addWidget(self._lbl("MIN. TOKENS PER AUTHOR"), 7, 1)
        self.sp_minchars = self._spin(0, 1000000, "Texts shorter than this are not analysed.")
        self.sp_minprof = self._spin(0, 100000000,
                                     "An author whose reference texts hold fewer analysed tokens than this is left "
                                     "out of the candidate pool. 0 keeps every author.")
        g.addWidget(self.sp_minchars, 8, 0)
        g.addWidget(self.sp_minprof, 8, 1)
        return grp

    def _weights_grp(self):
        grp = QGroupBox("FEATURE WEIGHTS")
        g = QGridLayout(grp)
        g.setContentsMargins(8, 12, 8, 8)
        g.setSpacing(6)
        self.weight_sp = {}
        for i, (key, label, tip) in enumerate(FEATURES):
            r, c = divmod(i, 2)
            cell = QHBoxLayout()
            cell.setSpacing(6)
            l = QLabel(label)
            l.setStyleSheet("background:transparent;border:none;")
            l.setToolTip(tip)
            s = QDoubleSpinBox()
            s.setRange(0.0, 1.0)
            s.setSingleStep(0.01)
            s.setDecimals(2)
            s.setFixedHeight(28)
            s.setFixedWidth(118)
            s.setToolTip(tip)
            s.setButtonSymbols(QSpinBox.ButtonSymbols.PlusMinus)
            s.valueChanged.connect(self._update_weight_total)
            self.weight_sp[key] = s
            cell.addWidget(l, 1)
            cell.addWidget(s)
            g.addLayout(cell, r, c)
        foot = QHBoxLayout()
        self.weight_total = QLabel("")
        self.weight_total.setStyleSheet("background:transparent;border:none;font-size:11px;")
        foot.addWidget(self.weight_total, 1)
        b = QPushButton("Reset weights")
        b.setObjectName("sec")
        b.setFixedHeight(26)
        b.clicked.connect(self._reset_weights)
        foot.addWidget(b)
        g.addLayout(foot, 5, 0, 1, 2)
        g.setColumnStretch(0, 1)
        g.setColumnStretch(1, 1)
        return grp

    def _text_grp(self):
        grp = QGroupBox("TEXT NORMALIZATION")
        g = QGridLayout(grp)
        g.setContentsMargins(8, 12, 8, 8)
        g.setSpacing(5)
        self.cb_diac = QCheckBox("Remove diacritics")
        self.cb_alef = QCheckBox("Unify alef forms")
        self.cb_teh = QCheckBox("Unify teh marbuta / heh")
        self.cb_yeh = QCheckBox("Unify yeh / alef maksura")
        for cb, tip in ((self.cb_diac, "Strips Arabic diacritics before the features are extracted."),
                        (self.cb_alef, "Maps alef with hamza or madda to a bare alef."),
                        (self.cb_teh, "Maps teh marbuta to heh."),
                        (self.cb_yeh, "Maps alef maksura to yeh.")):
            cb.setToolTip(tip)
        g.addWidget(self.cb_diac, 0, 0)
        g.addWidget(self.cb_alef, 0, 1)
        g.addWidget(self.cb_teh, 1, 0)
        g.addWidget(self.cb_yeh, 1, 1)
        return grp

    def _candidates_grp(self):
        grp = QGroupBox("CANDIDATES && LISTS")
        lay = QVBoxLayout(grp)
        lay.setContentsMargins(8, 12, 8, 8)
        lay.setSpacing(6)
        lay.addWidget(self._lbl("CANDIDATE SCOPE"))
        self.scope_combo = QComboBox()
        self.scope_combo.setFixedHeight(30)
        self.scope_combo.addItem("All authors", "all")
        self.scope_combo.addItem("Same group only  (from the file-name prefix)", "same_group")
        self.scope_combo.currentIndexChanged.connect(self._on_scope)
        lay.addWidget(self.scope_combo)
        lay.addWidget(self._lbl("GROUP PATTERN  (REGULAR EXPRESSION)"))
        self.group_edit = QLineEdit()
        self.group_edit.setObjectName("path")
        self.group_edit.setFixedHeight(30)
        self.group_edit.setToolTip("Captures the group code in a file name such as  03 - 0420 - title.txt.")
        lay.addWidget(self.group_edit)
        self.scope_note = self._note("")
        lay.addWidget(self.scope_note)
        row = QHBoxLayout()
        self.lists_note = self._note("")
        row.addWidget(self.lists_note, 1)
        b = QPushButton("Edit lists…")
        b.setObjectName("sec")
        b.setFixedHeight(28)
        b.setToolTip("Author aliases, excluded labels, editorial lines and blocks, markers")
        b.clicked.connect(self._edit_lists)
        row.addWidget(b)
        lay.addLayout(row)
        self.cb_internal = QCheckBox("Also run the legacy leave-one-out check")
        self.cb_internal.setToolTip("Adds verification.json and robustness.json to the analysis. "
                                    "Calibration is the evaluation to report.")
        lay.addWidget(self.cb_internal)
        return grp

    def _calib_grp(self):
        grp = QGroupBox("CALIBRATION RUN")
        g = QGridLayout(grp)
        g.setContentsMargins(8, 12, 8, 8)
        g.setSpacing(6)
        g.addWidget(self._lbl("CHUNK (TOKENS)"), 0, 0)
        g.addWidget(self._lbl("PROBES PER TEXT"), 0, 1)
        self.sp_chunk = self._spin(200, 20000, "Chunk length in tokens. Analysis and calibration must use the same value.")
        self.sp_probes = self._spin(1, 500, "Maximum number of probe chunks drawn from each known text.")
        g.addWidget(self.sp_chunk, 1, 0)
        g.addWidget(self.sp_probes, 1, 1)
        g.addWidget(self._lbl("BOOTSTRAP RESAMPLES"), 2, 0)
        g.addWidget(self._lbl("RANDOM SEED"), 2, 1)
        self.sp_boot = self._spin(0, 100000, "Cluster bootstrap resamples for the intervals.")
        self.sp_seed = self._spin(0, 2147483647, "Seed of all random draws; the same seed gives the same run.")
        g.addWidget(self.sp_boot, 3, 0)
        g.addWidget(self.sp_seed, 3, 1)
        g.addWidget(self._lbl("NEAR-DUPLICATE LIMIT"), 4, 0, 1, 2)
        self.sp_dedup = QDoubleSpinBox()
        self.sp_dedup.setRange(0.0, 1.0)
        self.sp_dedup.setSingleStep(0.05)
        self.sp_dedup.setDecimals(2)
        self.sp_dedup.setFixedHeight(30)
        self.sp_dedup.setButtonSymbols(QSpinBox.ButtonSymbols.PlusMinus)
        self.sp_dedup.setToolTip("Same-author files sharing at least this fraction of 8-word n-grams with the "
                                 "held-out file are removed from that fold’s reference. 0 turns it off.")
        g.addWidget(self.sp_dedup, 5, 0)
        self.cb_base = QCheckBox("Baseline methods  (Delta, cosine, character n-grams)")
        self.cb_svm = QCheckBox("Linear SVM baseline  (needs scikit-learn)")
        self.cb_extra = QCheckBox("Instance and hubness variants")
        self.cb_evid = QCheckBox("Exclusivity evidence")
        self.cb_pre = QCheckBox("Preprocessing ablation")
        self.cb_tl = QCheckBox("Text-level decision experiment")
        self.cb_tl.setToolTip("Closed and open conditions by text length; slower.")
        for i, cb in enumerate((self.cb_base, self.cb_svm, self.cb_extra, self.cb_evid, self.cb_pre, self.cb_tl)):
            g.addWidget(cb, 6 + i, 0, 1, 2)
        g.addWidget(self._note("Baselines, SVM and variants make the run longer; switch them off for a quick calibration."),
                    12, 0, 1, 2)
        return grp

    def _right(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(8, 10, 10, 10)
        lay.setSpacing(8)
        strip = QFrame()
        strip.setStyleSheet(f"QFrame{{background:{C['bg3']};border:1px solid {C['bdr']};border-radius:8px;}}")
        sl = QVBoxLayout(strip)
        sl.setContentsMargins(14, 10, 14, 10)
        sl.setSpacing(6)
        top = QHBoxLayout()
        self.step_lbl = QLabel("Idle")
        self.step_lbl.setStyleSheet(f"font-size:13px;font-weight:600;color:{C['txt']};background:transparent;border:none;")
        self.step_time = QLabel("")
        self.step_time.setStyleSheet(f"font-size:12px;color:{C['mut']};background:transparent;border:none;")
        top.addWidget(self.step_lbl, 1)
        top.addWidget(self.step_time)
        sl.addLayout(top)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        self.progress.setFormat("")
        sl.addWidget(self.progress)
        lay.addWidget(strip)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._log_tab(), "Log")
        self.tabs.addTab(self._attr_tab(), "Attribution")
        self.tabs.addTab(self._calib_tab(), "Calibration")
        self.tabs.addTab(self._files_tab(), "Files")
        lay.addWidget(self.tabs, 1)
        return w

    def _log_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        self._hl = LogHL(self.log_view.document())
        lay.addWidget(self.log_view, 1)
        row = QHBoxLayout()
        row.addStretch()
        for text, slot in (("Copy", self._copy_log), ("Save…", self._save_log),
                           ("Clear", lambda: self.log_view.clear())):
            b = QPushButton(text)
            b.setObjectName("sec")
            b.setFixedHeight(28)
            b.clicked.connect(slot)
            row.addWidget(b)
        lay.addLayout(row)
        return w

    def _attr_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)
        cards = QGridLayout()
        cards.setSpacing(8)
        self.cards = {}
        spec = [("texts", "Texts analysed", C["acc"]), ("cand", "Candidates", C["acc"]),
                ("chance", "Chance level 1/K", C["gold"]), ("strong", "Strong", C["grn"]),
                ("supported", "Supported / leaning", C["pur"]), ("elapsed", "Run time", C["pur"])]
        for i, (k, label, col) in enumerate(spec):
            c = StatCard(label, "—", col)
            self.cards[k] = c
            cards.addWidget(c, 0, i)
        lay.addLayout(cards)
        self.results_note = self._note("The results of the last analysis appear here.")
        lay.addWidget(self.results_note)
        spl = QSplitter(Qt.Orientation.Vertical)
        spl.setHandleWidth(3)
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["Text", "Tokens", "Analysis", "Top candidate", "Chunk share",
                                              "Gap", "Evidence level", "Overlap"])
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        hh = self.table.horizontalHeader()
        hh.setStretchLastSection(False)
        RM = QHeaderView.ResizeMode
        for col, mode in enumerate((RM.Interactive, RM.ResizeToContents, RM.ResizeToContents, RM.Interactive,
                                    RM.ResizeToContents, RM.ResizeToContents, RM.ResizeToContents, RM.Stretch)):
            hh.setSectionResizeMode(col, mode)
        self.table.setColumnWidth(0, 140)
        self.table.setColumnWidth(3, 170)
        self.table.itemSelectionChanged.connect(self._show_report)
        spl.addWidget(self.table)
        self.report_view = QTextEdit()
        self.report_view.setReadOnly(True)
        self.report_view.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        self.report_view.setPlaceholderText("Select a text to read its attribution report.")
        spl.addWidget(self.report_view)
        spl.setSizes([240, 300])
        lay.addWidget(spl, 1)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.btn_report = QPushButton("Open Selected Report")
        self.btn_snap = QPushButton("Open Snapshot")
        self.btn_folder = QPushButton("Open Results Folder")
        for b, slot in ((self.btn_report, self._open_selected_report),
                        (self.btn_snap, lambda: self._open_res("00_Snapshot.txt")),
                        (self.btn_folder, lambda: self._open_res(""))):
            b.setObjectName("sec")
            b.setFixedHeight(30)
            b.setEnabled(False)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch()
        lay.addLayout(row)
        return w

    def _calib_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)
        cards = QGridLayout()
        cards.setSpacing(8)
        self.ccards = {}
        spec = [("cand", "Candidates", C["acc"]), ("chance", "Chance 1/K", C["gold"]),
                ("acc", "Cross-text acc.", C["grn"]), ("gap", "Gap threshold", C["pur"]),
                ("nulltop", "Null top-1", C["pur"]), ("nullgap", "Null gap", C["pur"])]
        for i, (k, label, col) in enumerate(spec):
            c = StatCard(label, "—", col)
            self.ccards[k] = c
            cards.addWidget(c, 0, i)
        lay.addLayout(cards)
        self.calib_note = self._note("The results of the last calibration appear here.")
        lay.addWidget(self.calib_note)
        self.mtable = QTableWidget(0, 7)
        self.mtable.setHorizontalHeaderLabels(["Method", "Probes", "Micro accuracy", "95% interval",
                                               "Macro (authors)", "MRR", "Files correct"])
        self.mtable.setAlternatingRowColors(True)
        self.mtable.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.mtable.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.mtable.verticalHeader().setVisible(False)
        mh = self.mtable.horizontalHeader()
        mh.setStretchLastSection(False)
        mh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in range(1, 7):
            mh.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        lay.addWidget(self.mtable, 1)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.btn_usecal = QPushButton("Use This Calibration for Analysis")
        self.btn_calfolder = QPushButton("Open Calibration Folder")
        self.btn_usecal.setObjectName("sec")
        self.btn_calfolder.setObjectName("sec")
        for b in (self.btn_usecal, self.btn_calfolder):
            b.setFixedHeight(30)
            b.setEnabled(False)
            row.addWidget(b)
        self.btn_usecal.clicked.connect(self._use_calibration)
        self.btn_calfolder.clicked.connect(lambda: self._cal_dir and _open_path(self._cal_dir))
        row.addStretch()
        lay.addLayout(row)
        return w

    def _files_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)
        self.files_note = self._note("Output files of the last runs appear here. Double-click an item to open it.")
        lay.addWidget(self.files_note)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Output", "Files"])
        self.tree.setAlternatingRowColors(True)
        self.tree.setRootIsDecorated(True)
        self.tree.setColumnWidth(0, 440)
        self.tree.itemDoubleClicked.connect(self._open_item)
        lay.addWidget(self.tree, 1)
        return w

    # ──────────────────────────── settings & helpers ────────────────────────────
    def _set_status(self, text, kind="green"):
        col = {"green": C["grn"], "amber": C["amb"], "red": C["red"], "grey": C["mut"]}.get(kind, C["grn"])
        self._status_lbl.setText(f"<span style='color:{col}'>●</span>&nbsp; {text}")

    def _weights_state(self):
        return {k: round(s.value(), 4) for k, s in self.weight_sp.items()}

    def _widgets_state(self):
        return dict(
            scoring=self.scoring_combo.currentData(), aggregation=self.agg_combo.currentData(),
            top_k=self.sp_topk.value(), ngram_max=self.sp_ngram.value(), mfw_top_n=self.sp_mfw.value(),
            min_chars=self.sp_minchars.value(), min_profile_tokens=self.sp_minprof.value(),
            norm_diacritics=self.cb_diac.isChecked(), norm_alef=self.cb_alef.isChecked(),
            norm_teh=self.cb_teh.isChecked(), norm_yeh=self.cb_yeh.isChecked(),
            scope=self.scope_combo.currentData(), group_regex=self.group_edit.text(),
            internal_check=self.cb_internal.isChecked(), chunk=self.sp_chunk.value(),
            max_probes=self.sp_probes.value(), boot=self.sp_boot.value(), seed=self.sp_seed.value(),
            dedup=round(self.sp_dedup.value(), 2), baselines=self.cb_base.isChecked(),
            svm=self.cb_svm.isChecked(), extras=self.cb_extra.isChecked(), evidence=self.cb_evid.isChecked(),
            preproc=self.cb_pre.isChecked(), text_level=self.cb_tl.isChecked())

    def _apply_state(self, s, weights=None):
        def setc(combo, data):
            combo.setCurrentIndex(max(combo.findData(data), 0))
        setc(self.scoring_combo, s["scoring"])
        setc(self.agg_combo, s["aggregation"])
        self.sp_topk.setValue(int(s["top_k"]))
        self.sp_ngram.setValue(int(s["ngram_max"]))
        self.sp_mfw.setValue(int(s["mfw_top_n"]))
        self.sp_minchars.setValue(int(s["min_chars"]))
        self.sp_minprof.setValue(int(s["min_profile_tokens"]))
        self.cb_diac.setChecked(bool(s["norm_diacritics"]))
        self.cb_alef.setChecked(bool(s["norm_alef"]))
        self.cb_teh.setChecked(bool(s["norm_teh"]))
        self.cb_yeh.setChecked(bool(s["norm_yeh"]))
        setc(self.scope_combo, s["scope"])
        self.group_edit.setText(str(s["group_regex"]))
        self.cb_internal.setChecked(bool(s["internal_check"]))
        self.sp_chunk.setValue(int(s["chunk"]))
        self.sp_probes.setValue(int(s["max_probes"]))
        self.sp_boot.setValue(int(s["boot"]))
        self.sp_seed.setValue(int(s["seed"]))
        self.sp_dedup.setValue(float(s["dedup"]))
        self.cb_base.setChecked(bool(s["baselines"]))
        self.cb_svm.setChecked(bool(s["svm"]))
        self.cb_extra.setChecked(bool(s["extras"]))
        self.cb_evid.setChecked(bool(s["evidence"]))
        self.cb_pre.setChecked(bool(s["preproc"]))
        self.cb_tl.setChecked(bool(s["text_level"]))
        w = weights or DEFAULT_WEIGHTS
        for k, sp in self.weight_sp.items():
            sp.setValue(float(w.get(k, DEFAULT_WEIGHTS[k])))
        self._on_scoring()
        self._on_scope()
        self._update_weight_total()

    def _load_settings(self):
        st = dict(DEFAULTS)
        weights = dict(DEFAULT_WEIGHTS)
        try:
            saved = json.loads(self._qs.value("options", "{}"))
            for k in st:
                if k in saved and isinstance(saved[k], type(st[k])):
                    st[k] = saved[k]
            sw = json.loads(self._qs.value("weights", "{}"))
            for k in weights:
                if isinstance(sw.get(k), (int, float)):
                    weights[k] = float(sw[k])
            sl = json.loads(self._qs.value("lists", "{}"))
            for k in LIST_KEYS:
                if isinstance(sl.get(k), str):
                    self._lists[k] = sl[k]
            ex = json.loads(self._qs.value("extra", "{}"))
            if isinstance(ex, dict):
                self._extra_cfg = {k: v for k, v in ex.items() if k in PASSTHROUGH_KEYS}
        except Exception:
            pass
        self._apply_state(st, weights)
        corpus = str(self._qs.value("corpus", "") or "")
        output = str(self._qs.value("output", "") or "")
        self.genre_edit.setText(str(self._qs.value("genre", "") or ""))
        self.cal_edit.setText(str(self._qs.value("calibration", "") or ""))
        if corpus and Path(corpus).is_dir():
            self.corpus_edit.setText(corpus)
            self._corpus_changed(keep_output=bool(output))
        if output:
            self.output_edit.setText(output)
            self._out_default = False

    def _save_settings(self):
        try:
            self._qs.setValue("options", json.dumps(self._widgets_state()))
            self._qs.setValue("weights", json.dumps(self._weights_state()))
            self._qs.setValue("lists", json.dumps(self._lists, ensure_ascii=False))
            self._qs.setValue("extra", json.dumps(self._extra_cfg, ensure_ascii=False))
            self._qs.setValue("corpus", self.corpus_edit.text().strip())
            self._qs.setValue("output", self.output_edit.text().strip())
            self._qs.setValue("genre", self.genre_edit.text().strip())
            self._qs.setValue("calibration", self.cal_edit.text().strip())
        except Exception:
            pass

    def _restore_defaults(self):
        self._apply_state(dict(DEFAULTS), dict(DEFAULT_WEIGHTS))
        self._lists = {k: "" for k in LIST_KEYS}
        self._extra_cfg = {}
        self._update_lists_note()

    def _reset_weights(self):
        for k, sp in self.weight_sp.items():
            sp.setValue(DEFAULT_WEIGHTS[k])

    def _update_weight_total(self, *_):
        t = sum(s.value() for s in self.weight_sp.values())
        if t <= 0:
            self.weight_total.setText(f"<span style='color:{C['red']}'>Total 0.00 — at least one weight must be above zero.</span>")
        elif abs(t - 1.0) < 0.005:
            self.weight_total.setText(f"<span style='color:{C['grn']}'>Total {t:.2f}</span>")
        else:
            self.weight_total.setText(f"<span style='color:{C['tx2']}'>Total {t:.2f}  ·  weights are scaled to sum to 1 when the run starts.</span>")

    def _on_scoring(self, *_):
        profile = self.scoring_combo.currentData() == "profile"
        self.agg_combo.setEnabled(not profile)
        self.sp_topk.setEnabled((not profile) and self.agg_combo.currentData() == "topk_mean")
        if profile:
            self.scoring_note.setText("Profile scoring compares the unknown text with one merged profile per author; "
                                      "aggregation does not apply.")
        else:
            self.scoring_note.setText("An author’s score is that of its best-matching reference text unless "
                                      "another aggregation is chosen. Calibration and analysis must use the same setting.")

    def _on_scope(self, *_):
        same = self.scope_combo.currentData() == "same_group"
        self.group_edit.setEnabled(same)
        self.scope_note.setText(
            "Each unknown text is compared only with candidates of its own group. This prior lowers the number of "
            "candidates K and raises the chance level 1/K; read accuracies next to it." if same else
            "Every unknown text is compared with every candidate author.")

    def _update_lists_note(self):
        try:
            v = _parse_lists(self._lists)
            n = sum(len(v[k]) for k in v)
            parts = [f"{len(v['author_aliases'])} aliases", f"{len(v['candidate_exclude_patterns'])} excluded",
                     f"{len(v['editorial_patterns']) + len(v['editorial_blocks'])} editorial",
                     f"{len(v['markers'])} markers"]
            self.lists_note.setText("No lists set." if n == 0 else "  ·  ".join(parts))
        except ValueError:
            self.lists_note.setText("The saved lists need correcting.")
        if self._extra_cfg:
            self.lists_note.setText(self.lists_note.text() + f"  ·  {len(self._extra_cfg)} extra keys kept")

    def _edit_lists(self):
        dlg = ListsDlg(self, self._lists)
        if dlg.exec():
            self._lists = dlg.values()
            self._update_lists_note()

    # ───────────────────────────── configuration file ─────────────────────────────
    def _config_dict(self):
        """The JSON configuration that Nasib.py and nasib_validate.py read with --config."""
        s = self._widgets_state()
        lists = _parse_lists(self._lists)
        cfg = dict(self._extra_cfg)
        cfg.update(
            weights=self._weights_state(), scoring=s["scoring"],
            scoring_aggregation=("best" if s["scoring"] == "profile" else s["aggregation"]),
            scoring_top_k=s["top_k"], ngram_max=s["ngram_max"], mfw_top_n=s["mfw_top_n"],
            min_chars=s["min_chars"], min_profile_tokens=s["min_profile_tokens"],
            normalization=dict(diacritics=s["norm_diacritics"], alef=s["norm_alef"],
                               teh=s["norm_teh"], yeh=s["norm_yeh"]),
            candidate_scope=s["scope"], editorial_patterns=lists["editorial_patterns"],
            editorial_blocks=lists["editorial_blocks"], author_aliases=lists["author_aliases"],
            candidate_exclude_patterns=lists["candidate_exclude_patterns"], markers=lists["markers"])
        if s["scope"] == "same_group":
            cfg["group_regex"] = s["group_regex"]
        return cfg

    def _apply_config(self, cfg):
        st = self._widgets_state()
        weights = self._weights_state()
        known = {"weights", "scoring", "scoring_aggregation", "scoring_top_k", "ngram_max", "mfw_top_n",
                 "min_chars", "min_profile_tokens", "normalization", "candidate_scope", "group_regex",
                 "editorial_patterns", "editorial_blocks", "author_aliases", "candidate_exclude_patterns",
                 "markers"}
        bad = set(cfg) - known - set(PASSTHROUGH_KEYS)
        if bad:
            raise ValueError(f"Unknown configuration keys: {sorted(bad)}")
        if "weights" in cfg:
            if set(cfg["weights"]) != set(DEFAULT_WEIGHTS):
                raise ValueError("weights must define exactly: " + ", ".join(sorted(DEFAULT_WEIGHTS)))
            weights = {k: float(v) for k, v in cfg["weights"].items()}
        for key, dst in (("scoring", "scoring"), ("scoring_aggregation", "aggregation"),
                         ("scoring_top_k", "top_k"), ("ngram_max", "ngram_max"), ("mfw_top_n", "mfw_top_n"),
                         ("min_chars", "min_chars"), ("min_profile_tokens", "min_profile_tokens"),
                         ("candidate_scope", "scope"), ("group_regex", "group_regex")):
            if key in cfg:
                st[dst] = cfg[key]
        for key, dst in (("diacritics", "norm_diacritics"), ("alef", "norm_alef"), ("teh", "norm_teh"),
                         ("yeh", "norm_yeh")):
            if key in cfg.get("normalization", {}):
                st[dst] = bool(cfg["normalization"][key])
        self._lists = _lists_to_text(cfg) if any(k in cfg for k in (
            "author_aliases", "candidate_exclude_patterns", "editorial_patterns", "editorial_blocks",
            "markers")) else self._lists
        self._extra_cfg = {k: cfg[k] for k in PASSTHROUGH_KEYS if k in cfg}
        self._apply_state(st, weights)
        self._update_lists_note()

    def _load_config_file(self):
        f, _ = QFileDialog.getOpenFileName(self, "Load configuration", str(TOOL_DIR / "configs"),
                                           "JSON files (*.json);;All files (*)")
        if not f:
            return
        try:
            self._apply_config(json.loads(Path(f).read_text(encoding="utf-8")))
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Configuration", f"The configuration could not be loaded:\n{e}")
            return
        self._set_status(f"Configuration loaded  ·  {Path(f).name}", "green")

    def _save_config_file(self):
        try:
            cfg = self._config_dict()
        except ValueError as e:
            QMessageBox.warning(self, "Configuration", str(e))
            return
        f, _ = QFileDialog.getSaveFileName(self, "Save configuration", str(Path.home() / "nasib_config.json"),
                                           "JSON files (*.json)")
        if f:
            Path(f).write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
            self._set_status(f"Configuration saved  ·  {Path(f).name}", "green")

    # ─────────────────────────────── paths and corpus ───────────────────────────────
    def _browse_corpus(self):
        d = QFileDialog.getExistingDirectory(self, "Select corpus folder", self.corpus_edit.text() or str(Path.home()))
        if d:
            self.corpus_edit.setText(d)
            self._corpus_changed()

    def _browse_output(self):
        d = QFileDialog.getExistingDirectory(self, "Select output folder", self.output_edit.text() or str(Path.home()))
        if d:
            self.output_edit.setText(d)
            self._out_default = False

    def _browse_cal(self):
        f, _ = QFileDialog.getOpenFileName(self, "Calibration file", self.cal_edit.text() or self.output_edit.text()
                                           or str(Path.home()), "Calibration (nasib_calibration.json);;JSON files (*.json)")
        if f:
            self.cal_edit.setText(f)

    def _browse_genre(self):
        f, _ = QFileDialog.getOpenFileName(self, "Genre map", self.genre_edit.text() or str(Path.home()),
                                           "CSV files (*.csv);;All files (*)")
        if f:
            self.genre_edit.setText(f)

    def _cal_changed(self, *_):
        t = self.cal_edit.text().strip()
        if not t:
            self.cal_info.setText("Without a calibration file the analysis ranks the candidates but gives no "
                                  "evidence level.")
        elif Path(t).is_file():
            self.cal_info.setText("")
        else:
            self.cal_info.setText(f"<span style='color:{C['red']}'>This file was not found.</span>")

    def _corpus_changed(self, keep_output=False):
        text = self.corpus_edit.text().strip()
        if not text:
            self.corpus_info.setText("No folder selected.")
            return
        p = Path(text)
        if self._out_default and not keep_output and p.is_dir():
            self.output_edit.setText(str(p.parent / "Nasib_Output"))
        self.corpus_info.setText("Scanning…")
        self._scan_token += 1
        token = self._scan_token
        threading.Thread(target=self._do_scan, args=(p, token), daemon=True).start()

    def _do_scan(self, root, token):
        info = dict(token=token, ok=False)
        try:
            if root.is_dir():
                unk, kn = root / "UnknownTexts", root / "KnownAuthors"
                tr, ref = root / "UnknownTranslated", root / "ReferenceTexts"
                n_unk = len(list(unk.glob("*.txt"))) if unk.is_dir() else 0
                n_tr = len(list(tr.glob("*.txt"))) if tr.is_dir() else 0
                n_ref = len(list(ref.glob("*.txt"))) if ref.is_dir() else 0
                subdirs = [d for d in sorted(kn.iterdir()) if d.is_dir()] if kn.is_dir() else []
                flat = sorted(kn.glob("*.txt")) if kn.is_dir() else []
                if subdirs:
                    mode, n_known = "folders", sum(len(list(d.glob("*.txt"))) for d in subdirs)
                    n_auth = len(subdirs)
                elif flat:
                    mode, n_known = "flat", len(flat)
                    names = set()
                    for fp in flat:
                        try:
                            with open(fp, "r", encoding="utf-8-sig", errors="replace") as fh:
                                m = _AUTHOR_HDR.search(fh.read(2048))
                            if m:
                                names.add(m.group(1).strip())
                        except OSError:
                            pass
                    n_auth = len(names)
                else:
                    mode, n_known, n_auth = "none", 0, 0
                info.update(ok=True, has_unk=unk.is_dir(), has_known=kn.is_dir(), n_unknown=n_unk + n_tr,
                            n_translated=n_tr, n_reference=n_ref, mode=mode, n_known=n_known, n_authors=n_auth)
        except Exception:
            pass
        self._bridge.scanned.emit(info)

    def _on_scanned(self, info):
        if info.get("token") != self._scan_token:
            return
        self._scan = info
        if not info.get("ok"):
            self.corpus_info.setText(f"<span style='color:{C['red']}'>This folder was not found.</span>")
            return
        miss = [n for n, ok in (("UnknownTexts", info["has_unk"]), ("KnownAuthors", info["has_known"])) if not ok]
        if miss:
            self.corpus_info.setText(f"<span style='color:{C['amb']}'>Missing folder: {', '.join(miss)}.</span>")
            return
        mode = {"flat": "flat files, author from the header", "folders": "one folder per author",
                "none": "no .txt files"}[info["mode"]]
        parts = [f"{info['n_unknown']:,} unknown", f"{info['n_known']:,} known texts",
                 f"{info['n_authors']:,} authors ({mode})"]
        if info["n_translated"]:
            parts.append(f"{info['n_translated']:,} translated")
        if info["n_reference"]:
            parts.append(f"{info['n_reference']:,} reference")
        self.corpus_info.setText("  ·  ".join(parts))

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            p = Path(u.toLocalFile())
            if p.is_dir():
                self.corpus_edit.setText(str(p))
                self._corpus_changed()
                break

    def _open_tool_file(self, name):
        p = TOOL_DIR / name
        if p.exists():
            _open_path(p)
        else:
            QMessageBox.information(self, "Nasib", f"{name} was not found next to the program.")

    # ───────────────────────────────── running ─────────────────────────────────
    def _running(self):
        return self._proc is not None and self._proc.poll() is None

    def _busy(self, on):
        for b in (self.btn_run, self.btn_cal):
            b.setEnabled(not on)
        self.btn_stop.setEnabled(on)
        for a in (self._act_run, self._act_cal, self._act_both, self._act_boiler, self._act_audit):
            a.setEnabled(not on)
        self._act_stop.setEnabled(on)

    def _check_scripts(self):
        for p in (NASIB_PY, VALIDATE_PY):
            if not p.is_file():
                QMessageBox.critical(self, "Nasib", f"{p.name} was not found next to the program:\n{TOOL_DIR}")
                return False
        return True

    def _validate(self, need_unknown, need_cal=False):
        """Checks the paths and settings; returns (corpus, out, config path) or None."""
        if not self._check_scripts():
            return None
        corpus = Path(self.corpus_edit.text().strip() or ".")
        if not self.corpus_edit.text().strip() or not corpus.is_dir():
            QMessageBox.warning(self, "Corpus folder", "Select an existing corpus folder.")
            return None
        if not (corpus / "KnownAuthors").is_dir():
            QMessageBox.warning(self, "Corpus folder",
                                "The corpus folder needs a KnownAuthors folder (and an UnknownTexts folder for the analysis).")
            return None
        if need_unknown and not (corpus / "UnknownTexts").is_dir():
            QMessageBox.warning(self, "Corpus folder", "The corpus folder needs an UnknownTexts folder.")
            return None
        out_text = self.output_edit.text().strip()
        if not out_text:
            QMessageBox.warning(self, "Output folder", "Select an output folder.")
            return None
        out = Path(out_text)
        try:
            ro, rc = out.resolve(), corpus.resolve()
            if ro == rc or rc in ro.parents:
                QMessageBox.warning(self, "Output folder",
                                    "The output folder must not be the corpus folder or inside it: "
                                    "its files would be read as part of the corpus.")
                return None
        except Exception:
            pass
        genre = self.genre_edit.text().strip()
        if genre and not Path(genre).is_file():
            QMessageBox.warning(self, "Genre map", "The genre map file was not found.")
            return None
        if sum(s.value() for s in self.weight_sp.values()) <= 0:
            QMessageBox.warning(self, "Feature weights", "At least one feature weight must be above zero.")
            return None
        if self.scope_combo.currentData() == "same_group":
            try:
                if re.compile(self.group_edit.text()).groups < 1:
                    raise re.error("the pattern needs one capturing group")
            except re.error as e:
                QMessageBox.warning(self, "Group pattern", f"The group pattern is not usable: {e}.")
                return None
        try:
            cfg = self._config_dict()
        except ValueError as e:
            QMessageBox.warning(self, "Configuration lists", str(e))
            return None
        fd, path = tempfile.mkstemp(prefix="nasib_cfg_", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh, ensure_ascii=False)
        self._tmp_files.append(path)
        return corpus, out, path

    def _confirm_overwrite(self, d, label):
        if d.is_dir() and any(d.iterdir()):
            r = QMessageBox.question(self, "Output folder",
                                     f"The {label} folder already contains files. Files of the same name "
                                     "will be overwritten.\n\nRun anyway?",
                                     QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                     QMessageBox.StandardButton.No)
            return r == QMessageBox.StandardButton.Yes
        return True

    def _validate_argv(self, corpus, cal_dir, cfg_path, extra=()):
        s = self._widgets_state()
        argv = [sys.executable, "-u", str(VALIDATE_PY), "--corpus", str(corpus), "--out", str(cal_dir),
                "--config", cfg_path, "--chunk", str(s["chunk"]), "--max-probes", str(s["max_probes"]),
                "--boot", str(s["boot"]), "--seed", str(s["seed"]), "--dedup", str(s["dedup"]),
                "--ngram-max", str(s["ngram_max"]), "--scoring", s["scoring"]]
        if s["scoring"] == "instance":
            argv += ["--scoring-aggregation", s["aggregation"], "--scoring-top-k", str(s["top_k"])]
        genre = self.genre_edit.text().strip()
        if genre:
            argv += ["--genre-map", genre]
        for flag, on in (("--no-baselines", not s["baselines"]), ("--no-svm", not s["svm"]),
                         ("--no-extras", not s["extras"]), ("--no-evidence", not s["evidence"]),
                         ("--preproc-ablation", s["preproc"]), ("--text-level", s["text_level"])):
            if on:
                argv.append(flag)
        return argv + list(extra)

    def _analysis_argv(self, corpus, out, cfg_path):
        argv = [sys.executable, "-u", str(NASIB_PY), "--corpus", str(corpus), "--out", str(out),
                "--config", cfg_path]
        cal = self.cal_edit.text().strip()
        if cal:
            argv += ["--calibration", cal]
        genre = self.genre_edit.text().strip()
        if genre:
            argv += ["--genre-map", genre]
        if self.cb_internal.isChecked():
            argv.append("--internal-check")
        return argv

    def _run_calibration(self):
        if self._running():
            return
        v = self._validate(need_unknown=False)
        if v is None:
            return
        corpus, out, cfg = v
        cal_dir = out / "Calibration"
        if not self._confirm_overwrite(cal_dir, "calibration"):
            return
        self._start([dict(kind="cal", label="Calibration", argv=self._validate_argv(corpus, cal_dir, cfg),
                          cal_dir=cal_dir)])

    def _run_analysis(self):
        if self._running():
            return
        v = self._validate(need_unknown=True)
        if v is None:
            return
        corpus, out, cfg = v
        cal = self.cal_edit.text().strip()
        if cal and not Path(cal).is_file():
            QMessageBox.warning(self, "Calibration file", "The calibration file was not found.")
            return
        if not cal:
            r = QMessageBox.question(self, "Calibration",
                                     "No calibration file is selected. The analysis will rank the candidates "
                                     "but give no evidence level.\n\nRun the analysis anyway?",
                                     QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                     QMessageBox.StandardButton.No)
            if r != QMessageBox.StandardButton.Yes:
                return
        self._start([dict(kind="ana", label="Analysis", argv=self._analysis_argv(corpus, out, cfg), out=out)])

    def _run_both(self):
        if self._running():
            return
        v = self._validate(need_unknown=True)
        if v is None:
            return
        corpus, out, cfg = v
        cal_dir = out / "Calibration"
        if not self._confirm_overwrite(cal_dir, "calibration"):
            return
        self._start([
            dict(kind="cal", label="Calibration", argv=self._validate_argv(corpus, cal_dir, cfg), cal_dir=cal_dir),
            dict(kind="ana", label="Analysis", argv=None, out=out, corpus=corpus, cfg=cfg, after_cal=True)])

    def _run_boilerplate(self):
        self._run_utility("--find-boilerplate", "Boilerplate search")

    def _run_audit(self):
        self._run_utility("--audit-authors", "Author audit")

    def _run_utility(self, flag, label):
        if self._running():
            return
        v = self._validate(need_unknown=False)
        if v is None:
            return
        corpus, out, cfg = v
        argv = [sys.executable, "-u", str(VALIDATE_PY), "--corpus", str(corpus), "--out", str(out / "Utilities"),
                "--config", cfg, flag]
        genre = self.genre_edit.text().strip()
        if genre:
            argv += ["--genre-map", genre]
        self._start([dict(kind="util", label=label, argv=argv)])

    def _start(self, jobs):
        self._queue = list(jobs)
        self._stopped = False
        self._t0 = time.time()
        self._save_settings()
        self.log_view.clear()
        self.tabs.setCurrentIndex(0)
        self._busy(True)
        self._timer.start(1000)
        self._next_job()

    def _next_job(self):
        if not self._queue:
            return
        job = self._queue.pop(0)
        if job["argv"] is None:  # analysis that follows a calibration: it needs the new calibration file
            cal_file = getattr(self, "_last_cal_file", None)
            if not cal_file:
                self._on_log("[ERROR] The calibration did not write a calibration file; the analysis was not started.")
                self._finish_all(1)
                return
            self.cal_edit.setText(str(cal_file))
            job["argv"] = self._analysis_argv(job["corpus"], job["out"], job["cfg"])
        self._job = job
        self._p_max = 0
        self._counts = dict(loaded=0, profiled=0, analyzing=0, open=0)
        self._run_out = None
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
        kw = {}
        if os.name == "nt":
            kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            kw["start_new_session"] = True
        try:
            self._proc = subprocess.Popen(job["argv"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          env=env, cwd=str(TOOL_DIR), **kw)
        except Exception as e:
            QMessageBox.critical(self, "Nasib", f"The run could not be started:\n{e}")
            self._finish_all(1)
            return
        self._on_log(f"[INFO] {datetime.now():%H:%M:%S}  {job['label']} started")
        self._on_log(f"[INFO] Corpus: {self.corpus_edit.text().strip()}")
        self.progress.setRange(0, 0)
        self.progress.setFormat("")
        self.step_lbl.setText(f"{job['label']}  ·  starting…")
        self._set_status(f"{job['label']} running", "amber")
        threading.Thread(target=self._read_proc, args=(self._proc,), daemon=True).start()

    def _read_proc(self, proc):
        buf = b""
        while True:
            chunk = proc.stdout.read1(4096) if hasattr(proc.stdout, "read1") else proc.stdout.read(4096)
            if not chunk:
                break
            buf += chunk
            parts = re.split(rb"[\r\n]", buf)
            buf = parts.pop()
            for part in parts:
                self._handle_line(part.decode("utf-8", "replace").rstrip())
        if buf.strip():
            self._handle_line(buf.decode("utf-8", "replace").rstrip())
        self._bridge.finished.emit(proc.wait())

    def _bump(self, pct, label):
        self._p_max = max(self._p_max, pct)
        self._bridge.progress.emit(self._p_max, label)

    def _handle_line(self, line):
        if not line.strip():
            return
        kind = (self._job or {}).get("kind")
        m = _OUTDIR.search(line)
        if m and kind == "ana":
            self._run_out = m.group("d")
        if kind == "cal":
            m = _FOLD.search(line)
            sc = self._scan
            if m:
                n, t = int(m["n"]), max(int(m["t"]), 1)
                self._bump(int(55 * n / t), f"Closed-set folds   {n:,} / {t:,}")
                self._bridge.step.emit(f"Calibration  ·  closed-set fold {n} of {t}")
                if n >= t:
                    self._bridge.log.emit(line)
                return
            if _OPEN.search(line):
                self._counts["open"] += 1
                k = self._counts["open"]
                tot = max(sc.get("n_authors", 0) or 1, k)
                self._bump(66 + int(26 * k / tot), f"Open-set holdout   {k:,} / {tot:,}")
                self._bridge.step.emit("Calibration  ·  open-set holdout")
                return
            body = _STAMP.sub("", line).strip()
            low = body.lower()
            for key, pct in (("metrics", 58), ("nested", 62), ("calibration basis", 66), ("suggested gap", 93),
                             ("calibration written", 94), ("normalization", 96), ("error analysis", 97),
                             ("file diagnostics", 98), ("done", 100)):
                if low.startswith(key):
                    self._bump(pct, "")
                    self._bridge.step.emit(f"Calibration  ·  {body[:70]}")
                    break
        elif kind == "ana":
            s = _STEP.search(line)
            sc = self._scan
            if s:
                step = s["step"]
                self._bridge.step.emit(step)
                for key, pct in (("Phase 1b", 58), ("Phase 3", 93), ("Phase 4", 97)):
                    if step.startswith(key):
                        self._bump(pct, "")
                        break
            if re.search(r"\.\.\s+Loaded:", line):
                self._counts["loaded"] += 1
                if sc.get("mode") == "flat":
                    tot = max(sc.get("n_known", 0), self._counts["loaded"])
                    self._bump(5 + int(50 * self._counts["loaded"] / tot), f"Profiling texts   {self._counts['loaded']:,} / {tot:,}")
            elif re.search(r"\.\.\s+Profiled:\s+[^']", line) and sc.get("mode") == "folders":
                self._counts["profiled"] += 1
                tot = max(sc.get("n_authors", 0), self._counts["profiled"])
                self._bump(5 + int(50 * self._counts["profiled"] / tot), f"Profiling authors   {self._counts['profiled']:,} / {tot:,}")
            elif re.search(r"\.\.\s+Analyzing:", line):
                self._counts["analyzing"] += 1
                tot = max(sc.get("n_unknown", 0), self._counts["analyzing"])
                self._bump(60 + int(30 * (self._counts["analyzing"] - 1) / tot),
                           f"Unknown texts   {self._counts['analyzing']:,} / {tot:,}")
        self._bridge.log.emit(line)

    def _on_log(self, text):
        cur = self.log_view.textCursor()
        cur.movePosition(QTextCursor.MoveOperation.End)
        cur.insertText(text + "\n")
        bar = self.log_view.verticalScrollBar()
        if bar.value() >= bar.maximum() - 40:
            bar.setValue(bar.maximum())

    def _on_progress(self, pct, label):
        if pct >= 0:
            self.progress.setRange(0, 100)
            self.progress.setValue(pct)
            if label:
                self.progress.setFormat(label)

    def _on_step(self, step):
        self.step_lbl.setText(step)

    def _tick(self):
        if self._t0:
            el = _fmt_secs(time.time() - self._t0)
            self.step_time.setText(el)
            self._elapsed_lbl.setText(f"Elapsed {el}")

    def _stop(self):
        if not self._running():
            return
        self._stopped = True
        self._queue = []
        self._on_log(f"[STOP] {datetime.now():%H:%M:%S}  Stop requested")
        self._set_status("Stopping…", "amber")
        self._kill_tree(self._proc)

    @staticmethod
    def _kill_tree(proc):
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            else:
                import signal
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _on_finished(self, code):
        job = self._job or {}
        self._proc = None
        if self._stopped:
            self._on_log(f"[STOP] {job.get('label', 'Run')} stopped after {_fmt_secs(time.time() - self._t0)}. "
                         "Files already written remain in the output folder.")
            self._finish_all(None)
            return
        if code != 0:
            self._on_log(f"[ERROR] {job.get('label', 'Run')} did not finish (exit status {code}). See the messages above.")
            self._finish_all(code)
            return
        kind = job.get("kind")
        if kind == "cal":
            self._cal_dir = job["cal_dir"]
            f = self._cal_dir / "nasib_calibration.json"
            self._last_cal_file = f if f.is_file() else None
            self._load_calibration(self._cal_dir)
            if self._last_cal_file and not self._queue:
                self.cal_edit.setText(str(self._last_cal_file))
        elif kind == "ana":
            res = None
            if self._run_out:
                cand = Path(self._run_out)
                if not cand.is_absolute():
                    cand = TOOL_DIR / cand
                if cand.is_dir():
                    res = cand
            if res is None and job.get("out") and Path(job["out"]).is_dir():
                runs = sorted(Path(job["out"]).glob("Nasib_Results_*"), key=lambda p: p.stat().st_mtime)
                res = runs[-1] if runs else None
            self._results_dir = res
            self._load_results(time.time() - self._t0)
        self._on_log(f"[DONE] {job.get('label', 'Run')} finished")
        if self._queue:
            self._next_job()
        else:
            self._finish_all(0)

    def _finish_all(self, code):
        self._timer.stop()
        self._queue = []
        elapsed = time.time() - self._t0 if self._t0 else 0
        self._busy(False)
        self.progress.setRange(0, 100)
        self.progress.setFormat("")
        for p in self._tmp_files:
            try:
                os.remove(p)
            except OSError:
                pass
        self._tmp_files = []
        self._load_files()
        if self._stopped:
            self.progress.setValue(0)
            self.step_lbl.setText("Stopped")
            self._set_status("Stopped", "amber")
        elif code == 0:
            self.progress.setValue(100)
            self.step_lbl.setText("Finished")
            self._set_status(f"Finished in {_fmt_secs(elapsed)}", "green")
            kind = (self._job or {}).get("kind")
            if kind == "ana":
                self.tabs.setCurrentIndex(1)
            elif kind == "cal":
                self.tabs.setCurrentIndex(2)
        else:
            self.progress.setValue(0)
            self.step_lbl.setText("Not finished")
            self._set_status("The run did not finish. See the log.", "red")

    # ───────────────────────────────── results ─────────────────────────────────
    def _reset_results(self):
        for c in self.cards.values():
            c.set("—")
        self.table.setRowCount(0)
        self.report_view.clear()

    @staticmethod
    def _read_json(path):
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _load_results(self, elapsed):
        self._reset_results()
        res = self._results_dir
        self.cards["elapsed"].set(_fmt_secs(elapsed))
        if res is None or not res.is_dir():
            self.results_note.setText("No results folder was found for this run.")
            return
        rows = []
        assess = self._read_json(res / "assessment.json")
        if isinstance(assess, list):
            for a in assess:
                rows.append(self._row_from_assessment(a))
        known = {r["file"] for r in rows}
        data = self._read_json(res / "results.json")
        if isinstance(data, list):
            for d in data:
                if d.get("filename") in known:
                    continue
                top = (d.get("results") or [{}])[0]
                rows.append(dict(file=d.get("filename", "?"), tokens="—", regime=d.get("status") or "—",
                                 top=top.get("author", "No match"), share="—", gap="—", level="uncalibrated",
                                 level_text="NOT ASSESSED", overlap="—", stem=Path(d.get("filename", "?")).stem))
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            vals = [r["file"], r["tokens"], r["regime"], r["top"], r["share"], r["gap"], r["level_text"], r["overlap"]]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(str(v))
                if j in (1, 5):
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if j == 6:
                    _lab, fg, bg = LEVELS.get(r["level"], LEVELS["uncalibrated"])
                    it.setForeground(QColor(fg))
                    it.setBackground(QColor(bg))
                    f = it.font()
                    f.setBold(True)
                    it.setFont(f)
                if j == 7 and v == "flagged":
                    it.setForeground(QColor(C["amb"]))
                    f = it.font()
                    f.setBold(True)
                    it.setFont(f)
                if j == 0:
                    it.setData(Qt.ItemDataRole.UserRole, r["stem"])
                self.table.setItem(i, j, it)
        self.table.resizeRowsToContents()
        n_strong = sum(1 for r in rows if r["level"] == "strong" and r["level_text"] == "STRONG")
        n_supp = sum(1 for r in rows if r["level"] in ("supported", "leaning") and r["level_text"] in ("SUPPORTED", "LEANING"))
        self.cards["texts"].set(f"{len(rows):,}")
        self.cards["strong"].set(str(n_strong))
        self.cards["supported"].set(str(n_supp))
        pool = next((a.get("candidate_pool") for a in (assess or []) if a.get("candidate_pool")), None)
        if pool:
            self.cards["cand"].set(f"{pool:,}")
            self.cards["chance"].set(f"{1.0 / pool:.1%}")
        self.results_note.setText(f"{len(rows):,} texts in {res}. Select a row to read its report; "
                                  "levels describe consistency of the stylistic evidence, not probability of authorship.")
        for b in (self.btn_folder,):
            b.setEnabled(True)
        self.btn_snap.setEnabled((res / "00_Snapshot.txt").is_file())
        if rows:
            self.table.selectRow(0)

    @staticmethod
    def _row_from_assessment(a):
        regime = a.get("regime", "—")
        lvl = a.get("level", "uncalibrated")
        rank = a.get("whole_text_ranking") or []
        row = dict(file=a.get("file", "?"), stem=Path(a.get("file", "?")).stem, tokens=f"{a.get('n_tokens', 0):,}",
                   regime={"authored": "Votes", "translated": "Translation",
                           "below_threshold": "Too short"}.get(regime, regime),
                   top=(rank[0][0] if rank else "—"), share="—",
                   gap=(f"{a['whole_text_gap']:.3f}" if a.get("whole_text_gap") is not None else "—"),
                   level=lvl, level_text=LEVELS.get(lvl, LEVELS["uncalibrated"])[0],
                   overlap="flagged" if a.get("textual_overlaps") else "—")
        if regime == "below_threshold":
            row.update(level="inconclusive", level_text="TOO SHORT", top="—", gap="—")
        elif regime == "translated":
            row.update(level="indicative", level_text="TRANSLATION", top="—", gap="—")
        elif a.get("modal"):
            row["top"] = a["modal"]
            if a.get("modal_share") is not None:
                lo, hi = a.get("modal_share_wilson") or [None, None]
                row["share"] = f"{a['modal_share']:.0%}" + (f"  ({lo:.2f}–{hi:.2f})" if lo is not None else "")
        return row

    def _show_report(self):
        it = self.table.item(self.table.currentRow(), 0) if self.table.currentRow() >= 0 else None
        self.btn_report.setEnabled(False)
        if it is None or self._results_dir is None:
            return
        p = self._results_dir / f"{it.data(Qt.ItemDataRole.UserRole)}_report.txt"
        if p.is_file():
            try:
                self.report_view.setPlainText(p.read_text(encoding="utf-8", errors="replace"))
                self.btn_report.setEnabled(True)
                return
            except OSError:
                pass
        self.report_view.setPlainText("No report file was written for this text.")

    def _open_selected_report(self):
        it = self.table.item(self.table.currentRow(), 0)
        if it is not None and self._results_dir is not None:
            p = self._results_dir / f"{it.data(Qt.ItemDataRole.UserRole)}_report.txt"
            if p.is_file():
                _open_path(p)

    def _open_res(self, name):
        if self._results_dir is None:
            return
        p = self._results_dir / name if name else self._results_dir
        if p.exists():
            _open_path(p)

    def _load_calibration(self, d):
        for c in self.ccards.values():
            c.set("—")
        self.mtable.setRowCount(0)
        val = self._read_json(d / "validation.json") or {}
        cal = self._read_json(d / "nasib_calibration.json") or {}
        pool = val.get("pool") or {}
        if pool.get("candidates"):
            self.ccards["cand"].set(f"{pool['candidates']:,}")
            self.ccards["chance"].set(f"{pool.get('chance', 1 / pool['candidates']):.1%}")
        table = val.get("table") or []
        prim = next((r for r in table if r.get("method") == "nasib:primary"), table[0] if table else None)
        if prim:
            self.ccards["acc"].set(f"{prim['micro']:.1%}")
        if cal.get("gap_strong") is not None:
            self.ccards["gap"].set(f"{cal['gap_strong']:.3f}")
        osn = val.get("open_set") or {}
        if osn.get("top1_mean") is not None:
            self.ccards["nulltop"].set(f"{osn['top1_mean']:.3f}")
        if osn.get("gap_mean") is not None:
            self.ccards["nullgap"].set(f"{osn['gap_mean']:.3f}")
        self.mtable.setRowCount(len(table))
        for i, r in enumerate(table):
            ci = r.get("micro_ci") or [None, None]
            vals = [r.get("method", ""), r.get("n_probes", ""), f"{r['micro']:.3f}",
                    (f"{ci[0]:.3f} – {ci[1]:.3f}" if ci[0] is not None else "—"),
                    f"{r['macro_author']:.3f}" if r.get("macro_author") is not None else "—",
                    f"{r['mrr']:.3f}" if r.get("mrr") is not None else "—",
                    f"{r.get('file_correct', '—')} / {r.get('n_files', '—')}"]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(str(v))
                if j in (1, 2, 4, 5):
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if r.get("method") == "nasib:primary":
                    f = it.font()
                    f.setBold(True)
                    it.setFont(f)
                self.mtable.setItem(i, j, it)
        has = (d / "nasib_calibration.json").is_file()
        self.calib_note.setText(
            f"Calibration written to {d}. " + ("Cross-text accuracy is read next to the chance level 1/K; "
                                                "the thresholds are specific to this corpus, chunk length and scoring setting."
                                                if has else "No nasib_calibration.json was written."))
        self.btn_usecal.setEnabled(has)
        self.btn_calfolder.setEnabled(d.is_dir())

    def _use_calibration(self):
        if self._cal_dir and (self._cal_dir / "nasib_calibration.json").is_file():
            self.cal_edit.setText(str(self._cal_dir / "nasib_calibration.json"))
            self._set_status("Calibration file set for the analysis", "green")

    def _load_files(self):
        self.tree.clear()
        n_all = 0
        for d in (self._cal_dir, self._results_dir):
            if d is None or not Path(d).is_dir():
                continue
            d = Path(d)
            n = sum(1 for q in d.rglob("*") if q.is_file())
            n_all += n
            root = QTreeWidgetItem([f"{d.parent.name}/{d.name}", f"{n:,}"])
            root.setData(0, Qt.ItemDataRole.UserRole, str(d))
            root.setForeground(0, QColor(C["acc"]))
            self.tree.addTopLevelItem(root)
            for sub in sorted(d.iterdir()):
                if sub.is_dir():
                    k = sum(1 for q in sub.rglob("*") if q.is_file())
                    ch = QTreeWidgetItem([sub.name, f"{k:,}"])
                else:
                    ch = QTreeWidgetItem([sub.name, ""])
                ch.setData(0, Qt.ItemDataRole.UserRole, str(sub))
                root.addChild(ch)
            root.setExpanded(True)
        self.files_note.setText(f"{n_all:,} output files. Double-click an item to open it." if n_all
                                else "Output files of the last runs appear here.")

    def _open_item(self, item, _col):
        p = item.data(0, Qt.ItemDataRole.UserRole)
        if p:
            _open_path(p)

    # ─────────────────────────────────── log ───────────────────────────────────
    def _copy_log(self):
        QApplication.clipboard().setText(self.log_view.toPlainText())

    def _save_log(self):
        f, _ = QFileDialog.getSaveFileName(self, "Save log", str(Path.home() / "nasib_log.txt"), "Text files (*.txt)")
        if f:
            Path(f).write_text(self.log_view.toPlainText(), encoding="utf-8")

    def closeEvent(self, e):
        if self._running():
            r = QMessageBox.question(self, "Nasib", "A run is in progress. Stop it and close?",
                                     QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                     QMessageBox.StandardButton.No)
            if r != QMessageBox.StandardButton.Yes:
                e.ignore()
                return
            self._stopped = True
            self._queue = []
            self._kill_tree(self._proc)
        self._save_settings()
        e.accept()


def main():
    # Western digits and a decimal point in every number field, whatever the system language is
    QLocale.setDefault(QLocale(QLocale.Language.English, QLocale.Country.UnitedStates))
    app = QApplication(sys.argv)
    app.setApplicationName("Nasib")
    app.setOrganizationName(ORG)
    app.setWindowIcon(_make_icons())
    win = NasibWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
