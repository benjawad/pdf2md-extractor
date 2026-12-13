"""Politique tableaux : une représentation canonique fidèle + une vue RAG, et un arbitre explicite.

Constats :
- CND p03 (lecture sur crop) : le tableau à cellules fusionnées verticalement est juste (C2), mais les `rowspan` sont
  dépliés dans le Markdown (« Entraînement direct » répété 12 fois). Le contenu est correct, la
  fidélité au document ne l'est plus (8-gram vs couche texte : 446 pour la lecture sur crop contre 972 pour LightOn
  brut et 944 pour LandingAI sur cette page) et les répétitions gonflent les chunks.
- fr-bench long_table : 82 % des échecs sont « cellule trouvée mais en-tête / voisin faux » : c'est la
  structure (th, spans, alignement) qui casse, pas la lecture.
- OmniDocBench : TEDS 73,2 sur les pages à spans contre 78,1 sans spans.

Politique :
1. la sortie canonique d'un tableau est son HTML avec `rowspan`/`colspan` (jamais dépliés) ;
2. la vue RAG (une ligne = un enregistrement « en-tête : valeur ») est produite à part, pour l'index ;
3. l'arbitre VLM / grille native compare des grilles dépliées (pour comparer cellule à cellule) mais ne
   remplace le HTML que si la grille native est plus cohérente (même jeu de valeurs, valeurs mieux
   alignées) ; sinon on garde le HTML VLM et on trace le désaccord.
"""
from __future__ import annotations

import html as _html
import re
from dataclasses import dataclass
from html.parser import HTMLParser


@dataclass
class Cell:
    text: str
    rowspan: int = 1
    colspan: int = 1
    is_header: bool = False


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[Cell]] = []
        self._row: list[Cell] | None = None
        self._cell: Cell | None = None
        self._buf: list[str] = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th"):
            self._cell = Cell("", int(a.get("rowspan") or 1), int(a.get("colspan") or 1), tag == "th")
            self._buf = []
        elif tag == "br" and self._cell is not None:
            self._buf.append(" ")

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._cell.text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
            self._row.append(self._cell)
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None

    def handle_data(self, data):
        if self._cell is not None:
            self._buf.append(data)


def parse_html_table(html_fragment: str) -> list[list[Cell]]:
    p = _TableParser()
    p.feed(html_fragment)
    return p.rows


def expand_grid(rows: list[list[Cell]]) -> list[list[str]]:
    """Grille rectangulaire dépliée (chaque position reçoit le texte de la cellule qui la couvre)."""
    grid: dict[tuple[int, int], str] = {}
    for r, row in enumerate(rows):
        c = 0
        for cell in row:
            while (r, c) in grid:
                c += 1
            for dr in range(max(1, cell.rowspan)):
                for dc in range(max(1, cell.colspan)):
                    grid[(r + dr, c + dc)] = cell.text
            c += max(1, cell.colspan)
    if not grid:
        return []
    n_r = max(r for r, _ in grid) + 1
    n_c = max(c for _, c in grid) + 1
    return [[grid.get((r, c), "") for c in range(n_c)] for r in range(n_r)]


def to_canonical_html(rows: list[list[Cell]]) -> str:
    out = ["<table>"]
    for row in rows:
        out.append("<tr>")
        for cell in row:
            tag = "th" if cell.is_header else "td"
            attrs = ""
            if cell.rowspan > 1:
                attrs += f' rowspan="{cell.rowspan}"'
            if cell.colspan > 1:
                attrs += f' colspan="{cell.colspan}"'
            out.append(f"<{tag}{attrs}>{_html.escape(cell.text, quote=False)}</{tag}>")
        out.append("</tr>")
    out.append("</table>")
    return "".join(out)


def rag_records(rows: list[list[Cell]], *, caption: str = "") -> list[str]:
    """Vue RAG : une phrase « en-tête : valeur ; … » par ligne de données (spans dépliés ici seulement)."""
    grid = expand_grid(rows)
    if not grid:
        return []
    n_head = 0
    for row in rows:
        if row and all(c.is_header for c in row):
            n_head += 1
        else:
            break
    n_head = max(1, n_head)
    headers = []
    for c in range(len(grid[0])):
        parts = []
        for r in range(n_head):
            t = grid[r][c]
            if t and (not parts or parts[-1] != t):
                parts.append(t)
        headers.append(" / ".join(parts) or f"col{c + 1}")
    recs = []
    for r in range(n_head, len(grid)):
        pairs = [f"{h} : {v}" for h, v in zip(headers, grid[r]) if v]
        if pairs:
            recs.append((f"[{caption}] " if caption else "") + " ; ".join(pairs))
    return recs


def grid_to_cells(grid: list[list[str]], *, header_rows: int = 1, span_cols: int = 2) -> list[list[Cell]]:
    """
    Grille dépliée (cellules fusionnées recopiées, convention `NativeLayerVerifier`) -> cellules à spans :
    les répétitions verticales consécutives des `span_cols` premières colonnes redeviennent des `rowspan`.
    """
    n_r = len(grid)
    if not n_r:
        return []
    covered: set[tuple[int, int]] = set()
    rows: list[list[Cell]] = []
    for r in range(n_r):
        row: list[Cell] = []
        for c, val in enumerate(grid[r]):
            if (r, c) in covered:
                continue
            span = 1
            if c < span_cols and r >= header_rows and val:
                while r + span < n_r and c < len(grid[r + span]) and grid[r + span][c] == val:
                    covered.add((r + span, c))
                    span += 1
            row.append(Cell(val, rowspan=span, colspan=1, is_header=r < header_rows))
        rows.append(row)
    return rows


def _num_positions(grid: list[list[str]]) -> dict[str, set[int]]:
    pos: dict[str, set[int]] = {}
    for row in grid:
        for c, v in enumerate(row):
            for tok in re.findall(r"\d+(?:[.,]\d+)?", v):
                pos.setdefault(tok, set()).add(c)
    return pos


@dataclass
class TableDecision:
    use: str  # "vlm" | "native"
    reason: str
    agreement: float


def arbitrate(vlm_rows: list[list[Cell]], native_grid: list[list[str]] | None, *, min_value_overlap: float = 0.85) -> TableDecision:
    """
    Choisit entre le tableau VLM et la grille native PyMuPDF (`find_tables`).
    La grille native n'est retenue que si : mêmes valeurs (>= 85 % des nombres en commun), même nombre de
    colonnes, et au moins une valeur que le VLM place dans une autre colonne (cas p03, rowspan faux).
    """
    if not native_grid:
        return TableDecision("vlm", "pas de grille native", 0.0)
    vg = expand_grid(vlm_rows)
    if not vg:
        return TableDecision("native", "tableau VLM vide", 0.0)
    vpos, npos = _num_positions(vg), _num_positions(native_grid)
    common = set(vpos) & set(npos)
    union = set(vpos) | set(npos)
    overlap = len(common) / max(1, len(union))
    if overlap < min_value_overlap:
        return TableDecision("vlm", f"valeurs trop différentes ({overlap:.0%})", overlap)
    if len(vg[0]) != len(native_grid[0]):
        return TableDecision("vlm", f"colonnes différentes ({len(vg[0])} vs {len(native_grid[0])})", overlap)
    moved = [v for v in common if not (vpos[v] & npos[v])]
    if moved:
        return TableDecision("native", f"{len(moved)} valeur(s) dans une autre colonne côté VLM (ex. {sorted(moved)[:3]})", overlap)
    return TableDecision("vlm", "accord VLM / grille native", overlap)


__all__ = [
    "Cell", "parse_html_table", "expand_grid", "grid_to_cells", "to_canonical_html", "rag_records",
    "arbitrate", "TableDecision",
]
