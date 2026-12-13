"""Traitement des tableaux HTML/Markdown, spans, alignement KV/sous-colonnes, exposants et ancrage PyMuPDF."""

import re
from collections import Counter
from dataclasses import dataclass
from html import escape
from html.parser import HTMLParser

from .cleaning import replace_html_sup_sub, wrap_orphan_html_table_tags
from .figures import _clean_vis_field
from .taxonomy import (
    ACCENTED_CHARS,
    COL_START_NORM_RE,
    NORM_EXTRACT_RE,
    NUMERIC_TOKEN_RE,
    _REF_ID_PAT,
    strip_accents,
)

TABLE_BAND_ROW_RE = re.compile(
    r"^\|\s*[^|\n]+\|\s*Illustrations?\s*\(\d+\s+croquis\b.*$",
    re.MULTILINE | re.I,
)

_NUMERIC_COL_HDR_RE = re.compile(
    r"(?:\bniveau\s*\d|\blevel\s*\d|\b(?:h|%|map|heures?|hours?|dur[ée]e|mois|months?|min|max|val|score|note|total)\b"
    r"|(?:\(\s*(?:h|%|mm|cm|m|hz|khz|mhz|db|t|s)\s*\)))",
    re.I,
)

_PURE_NUM_CELL_RE = re.compile(
    r"^[<>≤≥~≈±]?\s*[+-]?\d+(?:[.,\s]\d+)*(?:\s*(?:%|h|mm|cm|m|hz|khz|mhz|db|t|s|ans?|mois|jours?))?(?:\s*[a-z])?$",
    re.I,
)

_SUBCOL_CODE_PAT = re.compile(r"^(?:[A-Z]{0,3}\d{2,4}(?:[.-]\d+)*|\d{3,4})$")

_PHYS_UNIT_TBL_RE = re.compile(
    r"(?:\((?:T|Hz|kHz|MHz|GHz|m|mm|cm|Pa|V|mV|A|mA|W|Ω|s|K|dB)\)|Ω|sensibilit[ée]|fr[ée]quence|conductivit[ée]|r[ée]sistivit[ée]|champ\s+magn)",
    re.I,
)

@dataclass
class TableCell:
    """Cellule canonique d'un tableau (texte, statut en-tête <th>, rowspan, colspan)."""

    text: str
    is_th: bool = False
    rowspan: int = 1
    colspan: int = 1


class _SimpleHTMLTableParser(HTMLParser):
    """Fallback stdlib si BeautifulSoup n'est pas installé dans l'environnement local de test."""

    def __init__(self):
        super().__init__()
        self.rows: list[list[tuple[str, int, int]]] = []
        self.cell_rows: list[list[TableCell]] = []
        self._cur_row: list[tuple[str, int, int]] = []
        self._cur_cell_row: list[TableCell] = []
        self._in_tr = False
        self._in_thead = False
        self._in_cell = False
        self._is_th = False
        self._cell_buf: list[str] = []
        self._rs = 1
        self._cs = 1

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]):
        t = tag.lower()
        ad = dict(attrs)
        if t == "thead":
            self._in_thead = True
        elif t == "tr":
            if self._cur_row and not self._in_tr:
                self.rows.append(self._cur_row)
                self.cell_rows.append(self._cur_cell_row)
                self._cur_row = []
                self._cur_cell_row = []
            self._in_tr = True
        elif t in ("td", "th"):
            if self._in_cell:
                self._flush_cell()
            self._in_cell = True
            self._is_th = (t == "th") or self._in_thead
            self._cell_buf = []
            self._rs = max(1, int(re.sub(r"\D", "", str(ad.get("rowspan") or 1)) or 1))
            self._cs = max(1, int(re.sub(r"\D", "", str(ad.get("colspan") or 1)) or 1))
        elif t == "br" and self._in_cell:
            self._cell_buf.append(" ")
        elif t in ("sup", "sub") and self._in_cell:
            self._cell_buf.append(f"<{t}>")

    def handle_endtag(self, tag: str):
        t = tag.lower()
        if t == "thead":
            self._in_thead = False
        elif t in ("sup", "sub") and self._in_cell:
            self._cell_buf.append(f"</{t}>")
        elif t in ("td", "th") and self._in_cell:
            self._flush_cell()
        elif t == "tr" and self._in_tr:
            if self._cur_row:
                self.rows.append(self._cur_row)
                self.cell_rows.append(self._cur_cell_row)
            self._cur_row = []
            self._cur_cell_row = []
            self._in_tr = False

    def handle_data(self, data: str):
        if self._in_cell:
            self._cell_buf.append(data)

    def _flush_cell(self):
        raw_val = replace_html_sup_sub("".join(self._cell_buf))
        raw_val = re.sub(r"!\[[^\]]*\]\([^\)]*\)", "", raw_val)
        raw_val = re.sub(r"</?div\b[^>]*>|<img\b[^>]*>", "", raw_val, flags=re.I)
        val = re.sub(r"\s+", " ", raw_val).strip().replace("|", r"\|")
        self._cur_row.append((val, self._rs, self._cs))
        self._cur_cell_row.append(TableCell(text=val, is_th=self._is_th, rowspan=self._rs, colspan=self._cs))
        self._in_cell = False
        self._is_th = False
        self._cell_buf = []

    def finalize(self) -> list[list[tuple[str, int, int]]]:
        if self._in_cell:
            self._flush_cell()
        if self._cur_row:
            self.rows.append(self._cur_row)
            self.cell_rows.append(self._cur_cell_row)
            self._cur_row = []
            self._cur_cell_row = []
        return self.rows

    def finalize_cells(self) -> list[list[TableCell]]:
        self.finalize()
        return self.cell_rows


@dataclass
class TableIR:
    """Représentation intermédiaire canonique d'un tableau (source unique pour HTML, Markdown et JSON)."""

    rows: list[list[TableCell]]

    @classmethod
    def from_html(cls, html_fragment: str) -> "TableIR":
        cleaned_html = replace_html_sup_sub(html_fragment)
        try:
            from bs4 import BeautifulSoup

            soup = BeautifulSoup(cleaned_html, "html.parser")
            table = soup.find("table") or soup
            parsed_rows: list[list[TableCell]] = []

            orphan_cells = [c for c in table.find_all(["th", "td"]) if c.find_parent("tr") is None]
            if orphan_cells:
                row0: list[TableCell] = []
                for cell in orphan_cells:
                    rs = max(1, int(re.sub(r"\D", "", str(cell.get("rowspan", 1))) or 1))
                    cs = max(1, int(re.sub(r"\D", "", str(cell.get("colspan", 1))) or 1))
                    raw_c = re.sub(r"!\[[^\]]*\]\([^\)]*\)", "", cell.get_text(" ", strip=True))
                    val = re.sub(r"\s+", " ", raw_c).strip().replace("|", r"\|")
                    is_th = (cell.name == "th") or (cell.find_parent("thead") is not None)
                    row0.append(TableCell(text=val, is_th=is_th, rowspan=rs, colspan=cs))
                parsed_rows.append(row0)

            for tr in table.find_all("tr"):
                in_thead = tr.find_parent("thead") is not None
                r_cells: list[TableCell] = []
                for cell in tr.find_all(["th", "td"]):
                    rs = max(1, int(re.sub(r"\D", "", str(cell.get("rowspan", 1))) or 1))
                    cs = max(1, int(re.sub(r"\D", "", str(cell.get("colspan", 1))) or 1))
                    raw_c = re.sub(r"!\[[^\]]*\]\([^\)]*\)", "", cell.get_text(" ", strip=True))
                    val = re.sub(r"\s+", " ", raw_c).strip().replace("|", r"\|")
                    is_th = (cell.name == "th") or in_thead
                    r_cells.append(TableCell(text=val, is_th=is_th, rowspan=rs, colspan=cs))
                if r_cells:
                    parsed_rows.append(r_cells)
            return cls(rows=parsed_rows)
        except ImportError:
            parser = _SimpleHTMLTableParser()
            parser.feed(cleaned_html)
            return cls(rows=parser.finalize_cells())

    @classmethod
    def from_markdown(cls, md_grid: str, *, header_rows: int = 1) -> "TableIR":
        """Construit un `TableIR` canonique propre depuis une grille Markdown réparée (préserve `<th>`)."""
        if not md_grid:
            return cls(rows=[])
        sep_re = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$")
        raw_rows: list[list[str]] = []
        for ln in md_grid.splitlines():
            s = ln.strip()
            if not s or not s.startswith("|") or sep_re.match(s):
                continue
            raw_rows.append(_pipe_cells(s))
        if not raw_rows:
            return cls(rows=[])
        n_cols = max(len(r) for r in raw_rows)
        n_hdr = max(1, min(int(header_rows), max(1, len(raw_rows) - 1)))
        parsed_rows: list[list[TableCell]] = []
        for r_idx, row in enumerate(raw_rows):
            padded = list(row) + [""] * (n_cols - len(row))
            is_th = r_idx < n_hdr
            parsed_rows.append([TableCell(text=c.strip(), is_th=is_th, rowspan=1, colspan=1) for c in padded])
        return cls(rows=parsed_rows)

    def to_tuples(self) -> list[list[tuple[str, int, int]]]:
        return [[(c.text, c.rowspan, c.colspan) for c in row] for row in self.rows]

    def apply_empty_corner_left_pad(self) -> bool:
        """Insère la cellule coin haut-gauche vide manquante en ligne 0 en préservant son statut `<th>`/`<td>`."""
        if not self.rows:
            return False
        row_spans = [sum(c.colspan for c in row) for row in self.rows]
        max_cols = max(row_spans) if row_spans else 0
        if max_cols >= 3 and len(self.rows) >= 3 and row_spans[0] == max_cols - 1 and self.rows[0] and self.rows[0][0].text.strip():
            body_full = [r for r, sp in zip(self.rows[1:], row_spans[1:]) if sp == max_cols]
            if len(body_full) >= max(2, int(0.6 * (len(self.rows) - 1))):
                c0_ok = sum(1 for r in body_full if r and r[0].text.strip())
                cl_ok = sum(1 for r in body_full if r and r[-1].text.strip())
                if c0_ok >= max(2, int(0.6 * len(body_full))) and cl_ok >= 1:
                    corner = TableCell(text="", is_th=self.rows[0][0].is_th, rowspan=1, colspan=1)
                    self.rows = [[corner] + self.rows[0]] + self.rows[1:]
                    return True
        return False

    def to_html(self) -> str:
        """Rend le tableau canonique en HTML fidèle (préserve `<th>`, `<td>`, `rowspan` et `colspan`)."""
        def _render_cell(cell: TableCell) -> str:
            tag = "th" if cell.is_th else "td"
            attrs = (f' rowspan="{cell.rowspan}"' if cell.rowspan > 1 else "") + (
                f' colspan="{cell.colspan}"' if cell.colspan > 1 else ""
            )
            txt = escape(cell.text.replace(r"\|", "|"), quote=False)
            return f"<{tag}{attrs}>{txt}</{tag}>"

        return "<table>" + "".join(
            "<tr>" + "".join(_render_cell(cell) for cell in row) + "</tr>" for row in self.rows
        ) + "</table>"

    def to_json_rows(self) -> list[list[dict]]:
        """Sérialise la structure canonique sans perte pour l'export JSON RAG."""
        return [
            [
                {
                    "text": c.text.replace(r"\|", "|"),
                    "is_th": c.is_th,
                    "rowspan": c.rowspan,
                    "colspan": c.colspan,
                }
                for c in row
            ]
            for row in self.rows
        ]

    def sync_from_repaired_markdown(self, md_grid: str) -> bool:
        """
        Synchronise les corrections textuelles (ancrage PyMuPDF, exposants scientifiques, alignement KV)
        depuis la grille Markdown réparée vers `TableIR.rows`.
        Retourne `False` si une réparation structurelle (fusion/suppression de colonne, déplacement de ligne
        incompatible avec un `rowspan`/`colspan`) rend le HTML brut obsolète.
        """
        if not self.rows or not md_grid:
            return False

        # Parse la grille Markdown en ignorant la ligne séparatrice `| --- |`
        sep_re = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$")
        md_rows: list[list[str]] = []
        for ln in md_grid.splitlines():
            s = ln.strip()
            if not s or not s.startswith("|") or sep_re.match(s):
                continue
            md_rows.append(_pipe_cells(s))
        if not md_rows:
            return False
        md_ncols = len(md_rows[0])
        if any(len(r) != md_ncols for r in md_rows):
            return False

        # Reconstruit exactement le mapping logique `(r_md, c_md) -> (src_r, src_c, dr, dc)` de html_tables_to_markdown
        grid_vals: list[list[str | None]] = []
        grid_meta: list[list[tuple[int, int, int, int] | None]] = []
        full_span_rows: set[int] = set()

        for r_idx, row_cells in enumerate(self.rows):
            while len(grid_vals) <= r_idx:
                grid_vals.append([])
                grid_meta.append([])
            c_idx = 0
            non_empty_in_tr = [c.text for c in row_cells if c.text.strip()]
            for src_c, cell in enumerate(row_cells):
                while c_idx < len(grid_vals[r_idx]) and grid_vals[r_idx][c_idx] is not None:
                    c_idx += 1
                is_full_row_span = cell.colspan > 1 and len(non_empty_in_tr) == 1 and bool(cell.text.strip())
                if is_full_row_span:
                    full_span_rows.add(r_idx)
                for dr in range(cell.rowspan):
                    while len(grid_vals) <= r_idx + dr:
                        grid_vals.append([])
                        grid_meta.append([])
                    vrow = grid_vals[r_idx + dr]
                    mrow = grid_meta[r_idx + dr]
                    while len(vrow) < c_idx + cell.colspan:
                        vrow.append(None)
                        mrow.append(None)
                    for dc in range(cell.colspan):
                        vrow[c_idx + dc] = cell.text if dc == 0 else ""
                        mrow[c_idx + dc] = (r_idx, src_c, dr, dc)
                c_idx += cell.colspan

        if not grid_vals:
            return False
        n_cols = max(len(r) for r in grid_vals)
        raw_vals = [[(c or "").strip() for c in r] + [""] * (n_cols - len(r)) for r in grid_vals]
        raw_meta = [r + [None] * (n_cols - len(r)) for r in grid_meta]

        indexed = [
            (idx, r_v, r_m)
            for idx, (r_v, r_m) in enumerate(zip(raw_vals, raw_meta))
            if any(c for c in r_v)
        ]
        if not indexed:
            return False

        non_banner = [r_v for idx, r_v, _ in indexed if idx not in full_span_rows] or [r_v for _, r_v, _ in indexed]
        keep_cols = [c for c in range(n_cols) if c == 0 or any(r[c] for r in non_banner)]
        if keep_cols:
            indexed = [(idx, [r_v[c] for c in keep_cols], [r_m[c] for c in keep_cols]) for idx, r_v, r_m in indexed]
            n_cols = len(keep_cols)

        # Même dépilage des titres préfixes pleine largeur que `html_tables_to_markdown`
        while len(indexed) > 1 and n_cols > 1:
            idx0, r0, _ = indexed[0]
            looks_like_cont = bool(re.match(r"^[a-zà-ÿ(,]", r0[0]))
            single_filled_col0 = (
                bool(r0[0])
                and not looks_like_cont
                and all(not c for c in r0[1:])
                and any(sum(1 for c in rr if c) >= 2 for _, rr, _ in indexed[1:4])
            )
            if ((idx0 in full_span_rows or len(set(r0)) == 1) and r0[0] and not looks_like_cont) or single_filled_col0:
                indexed.pop(0)
            else:
                break

        # Si le nombre de colonnes ou de lignes a changé structurellement (ex: `repair_table_subcolumn_shifts`,
        # insertion d'en-tête normatif ou suppression de lignes), le HTML brut ne reflète plus la grille réparée.
        if md_ncols != n_cols or len(md_rows) != len(indexed):
            return False

        updates: dict[tuple[int, int], str] = {}
        # Passe 1 : collecter les nouvelles valeurs sur les cellules ancres (dr == 0, dc == 0)
        for pos_r, (orig_idx, r_v, r_m) in enumerate(indexed):
            is_banner = pos_r > 0 and n_cols > 1 and (
                (orig_idx in full_span_rows and bool(r_v[0]) and all(not c for c in r_v[1:]))
                or (len(set(r_v)) == 1 and bool(r_v[0]))
            )
            for c_i in range(n_cols):
                md_val = md_rows[pos_r][c_i].strip()
                meta_cell = r_m[c_i]
                if meta_cell is None:
                    if md_val:
                        return False
                    continue
                src_r, src_c, dr, dc = meta_cell
                if dr == 0 and dc == 0:
                    clean_val = md_val
                    if is_banner and c_i == 0 and clean_val.startswith("**") and clean_val.endswith("**") and len(clean_val) > 4:
                        inner = clean_val[2:-2].strip()
                        if inner == self.rows[src_r][src_c].text.strip().strip("* "):
                            clean_val = self.rows[src_r][src_c].text.strip()
                    if clean_val != self.rows[src_r][src_c].text.strip():
                        updates[(src_r, src_c)] = clean_val

        # Passe 2 : vérifier qu'aucune cellule fusionnée (dr > 0 ou dc > 0) n'a divergé de son ancre
        for pos_r, (_, _, r_m) in enumerate(indexed):
            for c_i in range(n_cols):
                meta_cell = r_m[c_i]
                if meta_cell is None:
                    continue
                src_r, src_c, dr, dc = meta_cell
                if dr == 0 and dc == 0:
                    continue
                md_val = md_rows[pos_r][c_i].strip()
                anchor_val = updates.get((src_r, src_c), self.rows[src_r][src_c].text.strip())
                if dc > 0:
                    if md_val and md_val != anchor_val:
                        return False
                elif dr > 0:
                    if md_val and md_val != anchor_val:
                        return False

        for (src_r, src_c), new_text in updates.items():
            self.rows[src_r][src_c].text = new_text
        return True

class TableProcessor:
    """Convertit, structure, répare et ancre orthographiquement les tableaux HTML et Markdown."""

    @staticmethod
    def _prepend_normative_header_if_needed(rows: list[list[str]], n_cols: int) -> list[list[str]]:
        """Ajoute un en-tête synthétique sur les tableaux de normes sans ligne de titre (ou commençant par une suite)."""
        if not rows or n_cols < 2:
            return rows
        first = rows[0]
        first_c0 = first[0].strip()
        is_norm_row0 = bool(COL_START_NORM_RE.match(first_c0))
        multi_norm_hdr = sum(1 for c in first if COL_START_NORM_RE.match(c.strip())) >= 2
        partial_span_hdr = n_cols >= 4 and is_norm_row0 and any(not c.strip() for c in first[1:])
        explicit_subhdr = len(rows) >= 2 and bool(
            re.match(
                r"^(?:reference|r[ée]f[ée]rence|referenz|designation|d[ée]signation|code|normes?|standards?|m[ée]thodes?|methods?|niveaux?|quality)\b",
                strip_accents(rows[1][0].strip()).lower(),
            )
        )
        if multi_norm_hdr or partial_span_hdr or explicit_subhdr:
            return rows

        looks_like_cont = (
            not is_norm_row0
            and len(rows) >= 2
            and (all(not c.strip() for c in first[1:]) or bool(re.match(r"^[a-zà-ÿ]", first_c0)))
            and sum(1 for r in rows[1:5] if COL_START_NORM_RE.match(r[0].strip())) >= 2
        )
        if not (is_norm_row0 or looks_like_cont):
            return rows

        col1_samples = [r[1].strip() for r in rows[:6] if len(r) > 1 and r[1].strip()]
        if n_cols == 2:
            hdr = ["Référence", "Intitulé"]
        elif n_cols == 3 and col1_samples and all(len(c) <= 15 for c in col1_samples):
            hdr = ["Référence", "Date", "Intitulé"]
        else:
            hdr = ["Référence", "Intitulé"] + [f"Col {i}" for i in range(3, n_cols + 1)]
        hdr = hdr[:n_cols] + [""] * max(0, n_cols - len(hdr))
        return [hdr, *rows]

    @staticmethod
    def _pipe_cells(line: str) -> list[str]:
        line = line.strip().removeprefix("|")
        if line.endswith("|") and not line.endswith(r"\|"):
            line = line[:-1]
        return [cell.strip() for cell in re.split(r"(?<!\\)\|", line)]

    @staticmethod
    def fill_markdown_table_rowspans(md: str) -> str:
        """
        Nettoie, réaligne et propage les tableaux Markdown canoniques :
        1. Réaligne les colonnes opérateurs (`x`/`×`, `=`) dans les bons de commande / grilles de calcul.
        2. Répare tout décalage à droite d'une colonne sur les lignes à code en col 0 (ex: ISO-6520-1 p. 19).
        3. Propage les vrais rowspan en col 0 uniquement si >= 2 autres colonnes sont non vides.
        4. Propage la dernière colonne commune sur les tableaux de niveaux qualité B/C/D.
        """
        lines = md.splitlines()
        out: list[str] = []
        i = 0
        sep_re = re.compile(r"^\|\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|\s*$")
        code_pat = re.compile(r"^(?:[A-Z]{0,3}\d{2,4}(?:[.-]\d+)*|\d{3,4})$")

        while i < len(lines):
            if i + 1 < len(lines) and lines[i].lstrip().startswith("|") and sep_re.match(lines[i + 1].strip()):
                hdr_cells = _pipe_cells(lines[i])
                n_cols = len(hdr_cells)
                j = i + 2
                parsed: list[list[str]] = []
                while j < len(lines) and lines[j].lstrip().startswith("|"):
                    dl = lines[j].strip()
                    if not sep_re.match(dl):
                        cells = _pipe_cells(dl)
                        if len(cells) < n_cols:
                            cells += [""] * (n_cols - len(cells))
                        parsed.append(cells)
                    j += 1

                n_cols = max(map(len, [hdr_cells, *parsed]))
                hdr_cells.extend([""] * (n_cols - len(hdr_cells)))
                for row in parsed:
                    row.extend([""] * (n_cols - len(row)))

                # Nettoie les cellules placeholder `[image]`/`[img]` et supprime les lignes purement placeholder
                cleaned_parsed: list[list[str]] = []
                for row in parsed:
                    had_img_placeholder = any(c.casefold() in ("[image]", "[img]") for c in row)
                    if had_img_placeholder:
                        row = ["" if c.casefold() in ("[image]", "[img]") else c for c in row]
                        if all(not c for c in row[1:]):
                            continue
                    cleaned_parsed.append(row)
                parsed = cleaned_parsed

                # Deux repères indépendants doivent confirmer le même déplacement (shift arbitraire > 0 ou < 0).
                def operators(cells: list[str]) -> list[str]:
                    return [cell.casefold().replace("×", "x") for cell in cells]

                header = operators(hdr_cells)
                is_form = header.count("x") == header.count("=") == 1
                if is_form:
                    mul, eq = header.index("x"), header.index("=")
                    for row in parsed:
                        markers = operators(row)
                        if markers.count("x") != 1 or markers.count("=") != 1:
                            continue
                        start = markers.index("x")
                        shift = mul - start
                        if start >= markers.index("=") or shift != eq - markers.index("="):
                            continue
                        if shift > 0 and all(not c for c in row[-shift:]):
                            row[start:] = [""] * shift + row[start:-shift]
                        elif shift < 0 and all(not c for c in row[mul:start]):
                            row[mul:] = row[start:] + [""] * (-shift)

                # Fusionne une colonne de cases à cocher orpheline en col 0 (`☐` | `Titre`) avec col 1 si hdr_cells[1] est vide
                _checkbox_marks = {"☐", "□", "☑", "☒", "✓", "[ ]", "[x]", "[X]", "- [ ]", "- [x]"}
                if parsed and n_cols >= 3 and not hdr_cells[1].strip():
                    cb_data_rows = [r for r in parsed if any(c.strip() for c in r[1:])]
                    if cb_data_rows and (
                        sum(1 for r in cb_data_rows if r[0].strip() in _checkbox_marks and bool(r[1].strip())) / len(cb_data_rows)
                    ) >= 0.50:
                        for r in parsed:
                            if any(c.strip() for c in r[1:]):
                                r[0] = f"{r[0].strip()} {r[1].strip()}".strip()
                                r[1] = ""

                # Supprime les colonnes intermédiaires entièrement vides (en-tête + toutes lignes) après alignement
                if parsed and n_cols >= 3:
                    keep_cols = [
                        c for c in range(n_cols)
                        if c == 0 or hdr_cells[c].strip() or any(r[c].strip() for r in parsed)
                    ]
                    if len(keep_cols) >= 2 and len(keep_cols) < n_cols:
                        hdr_cells = [hdr_cells[c] for c in keep_cols]
                        parsed = [[r[c] for c in keep_cols] for r in parsed]
                        n_cols = len(keep_cols)

                # Fusionne les paires de colonnes complémentaires (en-tête seul vs valeurs seules, ex: tableaux booktabs 3 cols p. 12)
                if not is_form and n_cols >= 3 and len(parsed) >= 3:
                    changed_comp = True
                    while changed_comp and n_cols >= 3:
                        changed_comp = False
                        for c_idx in range(1, n_cols - 1):
                            h_cur, h_nxt = hdr_cells[c_idx].strip(), hdr_cells[c_idx + 1].strip()
                            col_cur_cnt = sum(1 for r in parsed if r[c_idx].strip())
                            col_nxt_cnt = sum(1 for r in parsed if r[c_idx + 1].strip())
                            if not h_cur and h_nxt and col_nxt_cnt == 0 and col_cur_cnt >= 2:
                                hdr_cells[c_idx] = hdr_cells[c_idx + 1]
                                drop_col = c_idx + 1
                                changed_comp = True
                            elif h_cur and not h_nxt and col_cur_cnt == 0 and col_nxt_cnt >= 2:
                                for r in parsed:
                                    r[c_idx] = r[c_idx + 1]
                                drop_col = c_idx + 1
                                changed_comp = True
                            if changed_comp:
                                hdr_cells.pop(drop_col)
                                for r in parsed:
                                    r.pop(drop_col)
                                n_cols -= 1
                                break

                # 1. Détecte si col 0 est majoritairement une colonne de codes et corrige le décalage à droite
                filled_c0 = ([hdr_cells[0]] if hdr_cells and hdr_cells[0] else []) + [r[0] for r in parsed if r[0]]
                col0_is_codes = len(filled_c0) >= 2 and (
                    sum(1 for c in filled_c0 if code_pat.match(c)) / len(filled_c0)
                ) >= 0.45

                if not is_form and n_cols >= 3 and col0_is_codes:
                    for idx_r, r in enumerate(parsed):
                        if not r[0] and r[1] and code_pat.match(r[1]):
                            parsed[idx_r] = r[1:] + [""]

                # 2. Propagation des vrais rowspan en colonne 0 (hors bannières et notes mono-colonne)
                last_col0 = ""
                for r in parsed:
                    is_banner = bool(r[0]) and all(not c for c in r[1:])
                    if is_banner:
                        last_col0 = ""
                        continue
                    if r[0]:
                        last_col0 = r[0]
                    elif last_col0 and not is_form:
                        non_empty_rest = sum(1 for c in r[1:] if c)
                        if non_empty_rest >= 2 and not (col0_is_codes and code_pat.match(r[1])):
                            r[0] = last_col0

                # 3. Propagation dernière colonne sur les tables de niveaux qualité B/C/D
                if not is_form and n_cols >= 3 and len(parsed) >= 2:
                    if all(re.fullmatch(r"[B-D]", r[0]) for r in parsed):
                        if parsed[0][-1] and all(not r[-1] for r in parsed[1:]):
                            for r in parsed[1:]:
                                r[-1] = parsed[0][-1]

                out.append("| " + " | ".join(hdr_cells) + " |")
                out.append("| " + " | ".join(["---"] * n_cols) + " |")
                for r in parsed:
                    out.append("| " + " | ".join(r) + " |")
                i = j
            else:
                out.append(lines[i])
                i += 1

        return repair_table_subcolumn_shifts("\n".join(out))

    @staticmethod
    def normalize_markdown_pipe_tables(md: str) -> str:
        """Canonicalise les tableaux Markdown avec ou sans barres externes en `| A | B |` à colonnes uniformes."""
        sep_re = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$")
        lines = md.splitlines()
        out: list[str] = []
        i = 0

        while i < len(lines):
            if i + 1 < len(lines) and "|" in lines[i] and sep_re.match(lines[i + 1]):
                raw_rows: list[list[str]] = []

                raw_rows.append(_pipe_cells(lines[i]))
                k = i + 2
                while k < len(lines) and "|" in lines[k] and lines[k].strip():
                    if not sep_re.match(lines[k]):
                        raw_rows.append(_pipe_cells(lines[k]))
                    k += 1

                raw_rows = [r for r in raw_rows if any(c for c in r)]
                if raw_rows:
                    n_cols = max(len(r) for r in raw_rows)
                    rows = [r + [""] * (n_cols - len(r)) for r in raw_rows]
                    keep_cols = [c for c in range(n_cols) if any(r[c] for r in rows)]
                    if keep_cols:
                        rows = [[r[c] for c in keep_cols] for r in rows]
                        n_cols = len(keep_cols)
                    if n_cols >= 2:
                        rows = _prepend_normative_header_if_needed(rows, n_cols)
                        out.append("| " + " | ".join(rows[0]) + " |")
                        out.append("| " + " | ".join(["---"] * n_cols) + " |")
                        for r in rows[1:]:
                            out.append("| " + " | ".join(r) + " |")
                        i = k
                        continue
            out.append(lines[i])
            i += 1

        return "\n".join(out)

    @staticmethod
    def recover_flat_normative_table(md: str, strict: bool = False) -> str:
        """
        Si un répertoire normatif sans bordures a été transcrit en lignes plates
        (ex: `NF EN 584-2 (A 09-217-2) Essais non destructifs...`), le structure en tableau Markdown 2 colonnes.
        Exclut les listes bibliographiques/références en prose séparées par virgule (`ISO 3452-1, Title...`).
        """
        if "| ---" in md:
            return md
        lines = [l.strip() for l in md.splitlines() if l.strip()]
        min_hits = 4 if strict else 3
        min_ratio = 0.65 if strict else 0.45
        if len(lines) < min_hits:
            return md
        if strict and any(l.startswith("#") for l in lines):
            return md

        norm_line_re = re.compile(
            r"^((?:NF|prEN|Pr\s*ENV|ENV|EN|ISO|FD\s*CR|FD|XP|CEN|ASTM|ASME|DIN|MIL|[A-Z]\s*0[459][.-]\d{3})"
            r"(?:[ \t]+(?:EN|ISO|CEI|IEC|CR|ENV|TS|TR|Teil|[A-Z]{1,3}(?=[ \t]+\d)|\d[\d.:-]*|[A-Z]\d[\d.:-]*)){0,4}"
            r"(?:[ \t]*\([A-Z]\s*\d{2}[.-]\d{3}(?:[.-]\d+)*\))?)"
            r"[ \t]+(?:[–—-][ \t]+)?(.{8,})$"
        )
        valid_hits = 0
        for l in lines:
            m = norm_line_re.match(l)
            if m:
                code_part, desc_part = m.group(1).strip(), m.group(2).strip()
                if not any(ch.isdigit() for ch in code_part):
                    continue
                if code_part.endswith(",") or desc_part.startswith(","):
                    continue
                valid_hits += 1

        if valid_hits < min_hits or valid_hits / len(lines) < min_ratio:
            return md

        rows: list[list[str]] = [["Référence", "Intitulé"]]
        for l in lines:
            m = norm_line_re.match(l)
            if m and any(ch.isdigit() for ch in m.group(1)) and not m.group(1).endswith(",") and not m.group(2).lstrip().startswith(","):
                rows.append([m.group(1).strip().replace("|", r"\|"), m.group(2).strip().replace("|", r"\|")])
            elif len(l) <= 75 and not l.endswith("."):
                clean_h = l.strip("*#> ").strip()
                rows.append([f"**{clean_h}**", ""])
            elif len(rows) > 1:
                rows[-1][1] = (rows[-1][1] + " " + l.replace("|", r"\|")).strip()

        if len(rows) <= 2:
            return md
        return "\n".join(
            [
                "| Référence | Intitulé |",
                "| --- | --- |",
                *("| " + " | ".join(r) + " |" for r in rows[1:]),
            ]
        )

    @staticmethod
    def _parse_html_table_rows(html_fragment: str) -> list[list[tuple[str, int, int]]]:
        """Extrait les lignes HTML sous forme `(texte, rowspan, colspan)` sans injecter de LaTeX sur les ordinaux."""
        return TableIR.from_html(html_fragment).to_tuples()

    @staticmethod
    def _should_left_pad_empty_corner_row0(rows_values: list[list[str]], n_cols: int) -> bool:
        """Détecte une ligne d'en-tête 0 privée de sa cellule vide en coin haut-gauche (longueur n_cols - 1)."""
        if len(rows_values) < 3 or n_cols < 3:
            return False
        r0 = rows_values[0]
        if len(r0) != n_cols - 1 or not r0 or not (r0[0] or "").strip():
            return False
        body_full = [r for r in rows_values[1:] if len(r) == n_cols]
        if len(body_full) < max(2, int(0.6 * (len(rows_values) - 1))):
            return False
        col0_filled = sum(1 for r in body_full if (r[0] or "").strip())
        last_filled = sum(1 for r in body_full if (r[n_cols - 1] or "").strip())
        return col0_filled >= max(2, int(0.6 * len(body_full))) and last_filled >= 1

    @staticmethod
    def record_table_structure(
        block: dict,
        completion: str,
        *,
        enable_canonical_table_ir: bool = True,
    ) -> None:
        """Associe un `TableIR` canonique (préservant `<th>`, `rowspan`, `colspan`, avec fallback propre Markdown)."""
        meta = block.setdefault("extraction_meta", {})
        meta.pop("benchmark_table", None)
        meta.pop("_split_table_html_fragments", None)
        fragments = re.findall(r"<table\b[^>]*>.*?</table\s*>", completion or "", re.I | re.S)
        grids = re.findall(r"(?m)^\|[^\n]*\|(?:\n\|[^\n]*\|)+", block.get("content", ""))
        if len(grids) != 1 or "| ---" not in grids[0]:
            if len(grids) > 1 and fragments:
                meta["_split_table_html_fragments"] = fragments
            return

        ir = TableIR.from_html(fragments[0]) if len(fragments) == 1 else TableIR(rows=[])
        if ir.rows:
            ir.apply_empty_corner_left_pad()
            if enable_canonical_table_ir:
                if ir.sync_from_repaired_markdown(grids[0]):
                    meta["benchmark_table"] = {
                        "markdown": grids[0],
                        "html": ir.to_html(),
                        "json_rows": ir.to_json_rows(),
                    }
                    return
                # Niveau 2 (fallback propre) : reconstruit `TableIR` depuis la grille Markdown réparée
                # pour ne jamais laisser `has_bt=False` ni réinjecter un HTML brut obsolète.
                src_hdr_rows = sum(1 for row in ir.rows[:2] if row and all(c.is_th for c in row)) or 1
                fb_ir = TableIR.from_markdown(grids[0], header_rows=src_hdr_rows)
                if fb_ir.rows:
                    meta["benchmark_table"] = {
                        "markdown": grids[0],
                        "html": fb_ir.to_html(),
                        "json_rows": fb_ir.to_json_rows(),
                    }
                return
            meta["benchmark_table"] = {"markdown": grids[0], "html": ir.to_html()}
            return

        # Fallback si le VLM a directement émis un tableau Markdown pipe propre sans balises `<table>`
        if enable_canonical_table_ir:
            fb_ir = TableIR.from_markdown(grids[0], header_rows=1)
            if fb_ir.rows:
                meta["benchmark_table"] = {
                    "markdown": grids[0],
                    "html": fb_ir.to_html(),
                    "json_rows": fb_ir.to_json_rows(),
                }

    @staticmethod
    def html_tables_to_markdown(text: str) -> str:
        """Convertit les <table> HTML (y compris tronqués ou <tr>/<td> orphelins) en Markdown propre."""
        text = wrap_orphan_html_table_tags(text)
        if "<table" in text.lower() and "</table>" not in text.lower():
            text = text + "\n</table>"
        if "<table" not in text.lower():
            return fill_markdown_table_rowspans(
                re.sub(r"</?(?:tr|td|th|thead|tbody|table)\b[^>]*>", " ", text, flags=re.I).strip()
            )

        def convert_one(match: re.Match) -> str:
            parsed_rows = _parse_html_table_rows(match.group(0))
            if not parsed_rows:
                return ""

            grid: list[list[str | None]] = []
            full_span_rows: set[int] = set()

            for r_idx, tr_cells in enumerate(parsed_rows):
                while len(grid) <= r_idx:
                    grid.append([])
                c_idx = 0
                non_empty_in_tr = [v for v, _, _ in tr_cells if v.strip()]
                for val, rs, cs in tr_cells:
                    while c_idx < len(grid[r_idx]) and grid[r_idx][c_idx] is not None:
                        c_idx += 1
                    is_full_row_span = cs > 1 and len(non_empty_in_tr) == 1 and bool(val.strip())
                    if is_full_row_span:
                        full_span_rows.add(r_idx)

                    for dr in range(rs):
                        while len(grid) <= r_idx + dr:
                            grid.append([])
                        row = grid[r_idx + dr]
                        while len(row) < c_idx + cs:
                            row.append(None)
                        for dc in range(cs):
                            row[c_idx + dc] = val if dc == 0 else ""
                    c_idx += cs

            if not grid:
                return ""
            n_cols = max(len(r) for r in grid)
            if _should_left_pad_empty_corner_row0([[(c or "").strip() for c in r] for r in grid], n_cols):
                grid[0] = [""] + grid[0]
            raw_grid_rows = [[(c or "").strip() for c in r] + [""] * (n_cols - len(r)) for r in grid]
            indexed_rows = [(idx, r) for idx, r in enumerate(raw_grid_rows) if any(c for c in r)]
            if not indexed_rows:
                return ""

            non_banner_rows = [r for idx, r in indexed_rows if idx not in full_span_rows] or [r for _, r in indexed_rows]
            keep_cols = [c for c in range(n_cols) if c == 0 or any(r[c] for r in non_banner_rows)]
            if keep_cols:
                indexed_rows = [(idx, [r[c] for c in keep_cols]) for idx, r in indexed_rows]
                n_cols = len(keep_cols)

            prefix_titles: list[str] = []
            while len(indexed_rows) > 1 and n_cols > 1:
                idx0, r0 = indexed_rows[0]
                looks_like_cont = bool(re.match(r"^[a-zà-ÿ(,]", r0[0]))
                single_filled_col0 = (
                    bool(r0[0])
                    and not looks_like_cont
                    and all(not c for c in r0[1:])
                    and any(sum(1 for c in rr if c) >= 2 for _, rr in indexed_rows[1:4])
                )
                if ((idx0 in full_span_rows or len(set(r0)) == 1) and r0[0] and not looks_like_cont) or single_filled_col0:
                    prefix_titles.append(indexed_rows.pop(0)[1][0].strip("* "))
                else:
                    break

            cleaned_rows: list[list[str]] = []
            for pos_r, (orig_idx, r) in enumerate(indexed_rows):
                is_banner = (orig_idx in full_span_rows and bool(r[0]) and all(not c for c in r[1:])) or (
                    len(set(r)) == 1 and bool(r[0])
                )
                if pos_r > 0 and n_cols > 1 and is_banner:
                    cleaned_rows.append([f"**{r[0].strip('* ')}**"] + [""] * (n_cols - 1))
                else:
                    cleaned_rows.append(r)
            rows = _prepend_normative_header_if_needed(cleaned_rows, n_cols)

            md_tbl = "\n".join(
                [
                    "| " + " | ".join(rows[0]) + " |",
                    "| " + " | ".join(["---"] * n_cols) + " |",
                    *("| " + " | ".join(r) + " |" for r in rows[1:]),
                ]
            )
            md_tbl = fill_markdown_table_rowspans(md_tbl)
            prefix = "".join(f"> **{t}**\n\n" for t in prefix_titles)
            return "\n\n" + prefix + md_tbl + "\n\n"

        out = re.sub(r"<table\b.*?</table>", convert_one, text, flags=re.DOTALL | re.IGNORECASE)
        out = re.sub(r"</?(?:tr|td|th|thead|tbody|table)\b[^>]*>", " ", out, flags=re.I)
        out = re.sub(r"(> \*\*[^\n]+\*\*)\s*\n+\1", r"\1", out)
        m_top = re.match(r"^\s*> \*\*([^\n*]+)\*\*\s*\n+", out)
        if m_top and f"| **{m_top.group(1).strip()}** |" in out[m_top.end() :]:
            out = out[m_top.end() :]
        return re.sub(r"\n{3,}", "\n\n", out).strip()

    @staticmethod
    def reconcile_table_top_caption(
        md: str,
        crop_pdf_words: list[tuple[float, float, float, float, str]],
        reg_bbox: tuple[float, float, float, float] | None = None,
    ) -> str:
        """Déplace une rubrique uniquement si deux lignes adjacentes du tableau encadrent son titre dans le PDF."""
        m = re.match(r"^>\s*\*\*([^\n*]+)\*\*\s*\n+(?=\|)", md)
        if not m or not crop_pdf_words:
            return md

        def words(text: str) -> list[str]:
            return re.findall(r"[^\W_]+", strip_accents(text).casefold())

        title = m.group(1).strip()
        rest = md[m.end():].splitlines()
        table_end = next((i for i, line in enumerate(rest) if not line.startswith("|")), len(rest))
        if table_end < 4:
            return md
        title_tokens = words(title)
        if not title_tokens:
            return md
        region_words = crop_pdf_words
        if reg_bbox:
            x0, y0, x1, y1 = reg_bbox
            region_words = [
                w for w in crop_pdf_words
                if x0 - 2 <= (w[0] + w[2]) / 2 <= x1 + 2 and y0 - 2 <= (w[1] + w[3]) / 2 <= y1 + 2
            ]

        # Groupe par ligne de base, avec une tolérance relative à la taille des glyphes.
        lines = []
        for w in sorted(region_words, key=lambda w: (w[3], w[0])):
            if not lines or w[3] - lines[-1][0][3] > 0.35 * (w[3] - w[1]):
                lines.append([])
            lines[-1].append(w)
        printed = [words(" ".join(w[4] for w in sorted(line, key=lambda w: w[0]))) for line in lines]
        titles = [i for i, tokens in enumerate(printed) if tokens == title_tokens]
        if len(titles) != 1:
            return md
        first_cells = [words(_pipe_cells(line)[0]) for line in rest[2:table_end]]
        if title_tokens in first_cells:
            return md
        locations = []
        for cell in first_cells:
            matches = [i for i, tokens in enumerate(printed) if cell and tokens[:len(cell)] == cell]
            locations.append(matches[0] if len(matches) == 1 else None)
        boundaries = [
            i for i in range(1, len(locations))
            if locations[i - 1] is not None and locations[i] is not None
            and locations[i - 1] < titles[0] < locations[i]
        ]
        known = [i for i in locations if i is not None]
        if len(boundaries) != 1 or any(b <= a for a, b in zip(known, known[1:])):
            return md

        cols = len(_pipe_cells(rest[0]))
        rest.insert(2 + boundaries[0], "| " + " | ".join([f"**{title}**"] + [""] * (cols - 1)) + " |")
        return "\n".join(rest)

    @staticmethod
    def _norm_kv_table_key(s: str) -> str:
        """Normalise une clé de colonne 1 de tableau (`$C_{11}$`, `C11`, `Density (g/cm^3)`) pour appariement géométrique."""
        txt = strip_accents(s or "")
        txt = re.sub(r"\\(?:mathrm|mathbf|mathit|text|textbf|boldsymbol)\s*", "", txt)
        txt = txt.replace("$", "").replace("*", "")
        return re.sub(r"[^a-z0-9]+", "", txt.casefold())

    @staticmethod
    def _right_col_num_tokens(s: str) -> list[str]:
        """Extrait les valeurs numériques d'une cellule de droite en ignorant les indices d'un symbole (ex: $C'_{11}$)."""
        clean = strip_accents(s or "").replace(",", ".")
        clean = re.sub(r"([A-Za-z]['’]*)\s*_\s*\{?[A-Za-z0-9]+\}?", r"\1", clean)
        clean = re.sub(r"\b[Cc]['’]*\d{2}\b", "C", clean)
        return re.findall(r"\d+(?:\.\d+)?", clean)

    @staticmethod
    def _group_pdf_words_for_kv_table(
        crop_pdf_words: list[tuple[float, float, float, float, str]],
        reg_bbox: tuple[float, float, float, float] | None = None,
    ) -> tuple[list[dict], float | None]:
        """Regroupe les mots PyMuPDF d'un tableau en lignes horizontales séparées par gouttière de colonne."""
        if not crop_pdf_words:
            return [], None
        region_words = crop_pdf_words
        if reg_bbox:
            x0, y0, x1, y1 = reg_bbox
            region_words = [
                w for w in crop_pdf_words
                if x0 - 4.0 <= (w[0] + w[2]) / 2.0 <= x1 + 4.0 and y0 - 4.0 <= (w[1] + w[3]) / 2.0 <= y1 + 4.0
            ]
        if len(region_words) < 6:
            return [], None

        # Regroupe par ligne via le point médian vertical (préserve exposants/indices sur la même ligne physique)
        raw_lines: list[tuple[float, list[tuple[float, float, float, float, str]]]] = []
        for w in sorted(region_words, key=lambda it: ((it[1] + it[3]) / 2.0, it[0])):
            w_mid = (w[1] + w[3]) / 2.0
            w_h = max(1.0, w[3] - w[1])
            placed = False
            if raw_lines:
                core_mid, prev_words = raw_lines[-1]
                # Vérifie proximité verticale avec le cœur de ligne et recouvrement y
                y_ov = min(max(pw[3] for pw in prev_words), w[3]) - max(min(pw[1] for pw in prev_words), w[1])
                if abs(w_mid - core_mid) <= 5.5 and y_ov >= 1.5:
                    prev_words.append(w)
                    if w_h >= 6.0:
                        normal_mids = [(pw[1] + pw[3]) / 2.0 for pw in prev_words if (pw[3] - pw[1]) >= 6.0]
                        if normal_mids:
                            raw_lines[-1] = (sum(normal_mids) / len(normal_mids), prev_words)
                    placed = True
            if not placed:
                raw_lines.append((w_mid, [w]))

        # Identifie les gouttières franches >= 25 pt pour estimer le bord gauche de la colonne de valeurs
        gap_right_xs: list[float] = []
        split_candidates: list[list[tuple[float, float, float, float, str]]] = []
        for _, rwords in raw_lines:
            rw = sorted(rwords, key=lambda it: it[0])
            split_candidates.append(rw)
            best_gap = 0.0
            best_rx0 = None
            for a, b in zip(rw, rw[1:]):
                g = b[0] - a[2]
                if g > best_gap:
                    best_gap = g
                    best_rx0 = b[0]
            if best_gap >= 25.0 and best_rx0 is not None:
                gap_right_xs.append(best_rx0)

        if len(gap_right_xs) < 4:
            return [], None
        gap_right_xs.sort()
        right_col_x0 = gap_right_xs[len(gap_right_xs) // 2]

        pdf_rows: list[dict] = []
        for rw in split_candidates:
            left_w = [w for w in rw if ((w[0] + w[2]) / 2.0) < right_col_x0 - 15.0]
            right_w = [w for w in rw if ((w[0] + w[2]) / 2.0) >= right_col_x0 - 15.0]
            left_txt = " ".join(w[4] for w in left_w).strip()
            right_txt = " ".join(w[4] for w in right_w).strip()
            pdf_rows.append(
                {
                    "left_txt": left_txt,
                    "left_key": _norm_kv_table_key(left_txt),
                    "right_txt": right_txt,
                    "right_nums": _right_col_num_tokens(right_txt),
                }
            )
        return pdf_rows, right_col_x0

    @staticmethod
    def _analyze_native_kv_table_alignment(
        md: str,
        crop_pdf_words: list[tuple[float, float, float, float, str]],
        reg_bbox: tuple[float, float, float, float] | None = None,
    ) -> dict | None:
        """Compare un tableau Markdown à 2 colonnes aux lignes PyMuPDF pour repérer tout décalage vertical."""
        sep_re = re.compile(r"^\|\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|\s*$")
        lines = md.splitlines()
        start_idx = next(
            (i for i in range(len(lines) - 1) if lines[i].lstrip().startswith("|") and sep_re.match(lines[i + 1].strip())),
            None,
        )
        if start_idx is None:
            return None
        end_idx = start_idx + 2
        while end_idx < len(lines) and lines[end_idx].lstrip().startswith("|"):
            end_idx += 1

        hdr_cells = _pipe_cells(lines[start_idx])
        data_rows = [_pipe_cells(ln) for ln in lines[start_idx + 2 : end_idx] if not sep_re.match(ln.strip())]
        if len(hdr_cells) >= 3:
            collapsed_tbl = fill_markdown_table_rowspans("\n".join(lines[start_idx : end_idx]))
            collapsed_lines = [ln for ln in collapsed_tbl.splitlines() if ln.strip().startswith("|")]
            if len(collapsed_lines) >= 3:
                hdr_cells = _pipe_cells(collapsed_lines[0])
                data_rows = [_pipe_cells(ln) for ln in collapsed_lines[2:] if not sep_re.match(ln.strip())]
        if len(hdr_cells) != 2:
            return None
        for r in data_rows:
            while len(r) < 2:
                r.append("")
        if len(data_rows) < 4:
            return None

        pdf_rows, right_col_x0 = _group_pdf_words_for_kv_table(crop_pdf_words, reg_bbox)
        if not pdf_rows or right_col_x0 is None:
            return None

        matched_md_to_pdf: dict[int, int] = {}
        for r_idx, row in enumerate(data_rows):
            mk = _norm_kv_table_key(row[0])
            if not mk:
                continue
            exact_hits = [pi for pi, pr in enumerate(pdf_rows) if pr["left_key"] == mk]
            if len(exact_hits) == 1:
                matched_md_to_pdf[r_idx] = exact_hits[0]
            elif len(mk) >= 4:
                pref_hits = [pi for pi, pr in enumerate(pdf_rows) if pr["left_key"].startswith(mk) or mk.startswith(pr["left_key"]) and len(pr["left_key"]) >= 4]
                if len(pref_hits) == 1:
                    matched_md_to_pdf[r_idx] = pref_hits[0]

        if len(matched_md_to_pdf) < 4:
            return None

        md_right_num_sets = {tuple(_right_col_num_tokens(r[1])) for r in data_rows if _right_col_num_tokens(r[1])}
        shifted_mismatches = 0
        for r_idx, p_idx in matched_md_to_pdf.items():
            md_cell_raw = data_rows[r_idx][1]
            md_nums = _right_col_num_tokens(md_cell_raw)
            pdf_nums = pdf_rows[p_idx]["right_nums"]
            # Évite les faux positifs sur les exposants scientifiques LaTeX ($10^{-12}$ à $10^{4}$ vs PyMuPDF `10–12 à 104`)
            if md_nums != pdf_nums and ("10^" in md_cell_raw or "10^{" in md_cell_raw) and "".join(md_nums) == "".join(pdf_nums):
                continue
            if md_nums != pdf_nums and pdf_nums:
                # Soit la valeur PDF est apparue sur une autre ligne (décalage), soit le VLM l'a remplacée/ommise
                if tuple(pdf_nums) in md_right_num_sets or not md_nums:
                    shifted_mismatches += 1
                elif r_idx + 1 < len(data_rows) and _right_col_num_tokens(data_rows[r_idx + 1][1]) == pdf_nums:
                    shifted_mismatches += 1
                else:
                    shifted_mismatches += 1

        return {
            "lines": lines,
            "start_idx": start_idx,
            "end_idx": end_idx,
            "hdr_cells": hdr_cells,
            "data_rows": data_rows,
            "pdf_rows": pdf_rows,
            "matched_md_to_pdf": matched_md_to_pdf,
            "shifted_mismatches": shifted_mismatches,
        }

    @staticmethod
    def detect_native_table_row_shift(
        md: str,
        crop_pdf_words: list[tuple[float, float, float, float, str]],
        reg_bbox: tuple[float, float, float, float] | None = None,
    ) -> bool:
        """Détecte un décalage vertical >= 2 lignes entre clés (col 1) et valeurs PDF réelles (col 2)."""
        info = _analyze_native_kv_table_alignment(md, crop_pdf_words, reg_bbox)
        return bool(info and info["shifted_mismatches"] >= 2)

    @staticmethod
    def reconcile_native_table_row_alignment(
        md: str,
        crop_pdf_words: list[tuple[float, float, float, float, str]],
        reg_bbox: tuple[float, float, float, float] | None = None,
    ) -> str:
        """Réaligne déterministement un tableau clé-valeur natif décalé verticalement en s'appuyant sur les lignes PDF."""
        info = _analyze_native_kv_table_alignment(md, crop_pdf_words, reg_bbox)
        if not info or info["shifted_mismatches"] < 2:
            return md

        data_rows: list[list[str]] = info["data_rows"]
        pdf_rows: list[dict] = info["pdf_rows"]
        matched_md_to_pdf: dict[int, int] = info["matched_md_to_pdf"]
        pdf_to_md = {pi: ri for ri, pi in matched_md_to_pdf.items()}

        use_latex_math = any("$" in r[1] or "\\pm" in r[1] for r in data_rows)
        vlm_val_by_nums: dict[tuple[str, ...], str] = {}
        vlm_sym_by_letters: dict[str, str] = {}
        for row in data_rows:
            c1 = row[1].strip()
            if not c1:
                continue
            nums = tuple(_right_col_num_tokens(c1))
            if nums:
                vlm_val_by_nums.setdefault(nums, c1)
            else:
                letters = _norm_kv_table_key(c1)
                if letters:
                    vlm_sym_by_letters.setdefault(letters, c1)

        def _format_pdf_right_cell(raw_right: str) -> str:
            s = re.sub(r"\s+", " ", raw_right).strip()
            if not s:
                return ""
            # Nettoyage des glyphes typographiques PyMuPDF (`C’ ij` -> `$C'_{ij}$`, `±` -> `\pm`)
            s_clean = re.sub(r"([A-Za-z])([’']{1,2})\s+([a-z]{1,3})\b", r"\1\2_{\3}", s)
            if "±" in s_clean and use_latex_math:
                s_math = s_clean.replace("±", r"\pm")
                return f"${s_math}$"
            return s_clean

        hdr_key = _norm_kv_table_key(info["hdr_cells"][0])
        body_start_p = min(matched_md_to_pdf.values())
        if body_start_p > 0 and _norm_kv_table_key(pdf_rows[0]["left_txt"]) == hdr_key:
            body_start_p = max(1, body_start_p)

        # Identifie une éventuelle note/ligne symbolique finale déjà présente dans les lignes VLM
        trailing_sym_rows = [
            r for r in data_rows
            if (not r[0].strip() or _norm_kv_table_key(r[0]) not in {pr["left_key"] for pr in pdf_rows})
            and any(_right_col_num_tokens(c) for c in r)
        ]

        repaired_rows: list[list[str]] = []
        for p_idx in range(body_start_p, len(pdf_rows)):
            pr = pdf_rows[p_idx]
            if p_idx in pdf_to_md:
                r_idx = pdf_to_md[p_idx]
                col0 = data_rows[r_idx][0]
                md_c1 = data_rows[r_idx][1].strip()
                p_nums = tuple(pr["right_nums"])
                md_nums = tuple(_right_col_num_tokens(md_c1))

                if p_nums and md_nums == p_nums and md_c1:
                    col1 = md_c1
                elif p_nums and p_nums in vlm_val_by_nums:
                    col1 = vlm_val_by_nums[p_nums]
                elif not p_nums and pr["right_txt"]:
                    p_let = _norm_kv_table_key(pr["right_txt"])
                    col1 = vlm_sym_by_letters.get(p_let, _format_pdf_right_cell(pr["right_txt"]))
                elif md_c1 and not pr["right_nums"]:
                    col1 = md_c1
                else:
                    col1 = _format_pdf_right_cell(pr["right_txt"])
                repaired_rows.append([col0, col1])
            elif not pr["left_txt"] and pr["right_txt"]:
                # Ligne finale uniquement à droite (ex: C''ij ≈ 2.5% C'ij)
                p_nums = tuple(pr["right_nums"])
                matched_sym = next(
                    (
                        r[0] if not r[1].strip() else r[1]
                        for r in trailing_sym_rows
                        if tuple(_right_col_num_tokens(r[0] + " " + r[1])) == p_nums
                    ),
                    None,
                )
                col1 = matched_sym.strip("* ") if matched_sym else _format_pdf_right_cell(pr["right_txt"])
                repaired_rows.append(["", col1])

        if not repaired_rows:
            return md

        out_tbl = [
            "| " + " | ".join(info["hdr_cells"]) + " |",
            "| --- | --- |",
            *("| " + " | ".join(r) + " |" for r in repaired_rows),
        ]
        new_lines = info["lines"][: info["start_idx"]] + out_tbl + info["lines"][info["end_idx"] :]
        return "\n".join(new_lines)

    @staticmethod
    def repair_table_subcolumn_shifts(md: str) -> str:
        """
        Auto-réparation déterministe des sous-colonnes décalées dans les tableaux Markdown :
        1. Lignes en débordement où col 0 + col 1 sont deux clés textuelles/codes (ex: `LT` + `B Méthode par pression`,
           ou `504` + `5041`) poussant les valeurs dans une colonne de droite vide : fusion en col 0 (`A — B`)
           et décalage des valeurs d'une colonne vers la gauche (+ suppression de la colonne de droite devenue vide).
        2. Lignes de suite de tableau de codes normatifs décalées à gauche (col 0 = prose longue, dernière col vide) :
           décalage d'une colonne vers la droite avec propagation du code parent.
        """
        if not md or "| ---" not in md:
            return md
        lines = md.splitlines()
        out: list[str] = []
        sep_re = re.compile(r"^\|\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|\s*$")
        i = 0

        while i < len(lines):
            if i + 1 < len(lines) and lines[i].lstrip().startswith("|") and sep_re.match(lines[i + 1].strip()):
                hdr_cells = _pipe_cells(lines[i])
                j = i + 2
                raw_rows: list[list[str]] = []
                while j < len(lines) and lines[j].lstrip().startswith("|"):
                    dl = lines[j].strip()
                    if not sep_re.match(dl):
                        raw_rows.append(_pipe_cells(dl))
                    j += 1

                n_cols = max([len(hdr_cells), *(len(r) for r in raw_rows)] or [0])
                if n_cols < 4 or not raw_rows:
                    out.extend(lines[i:j])
                    i = j
                    continue

                hdr_cells = hdr_cells + [""] * (n_cols - len(hdr_cells))
                parsed = [r + [""] * (n_cols - len(r)) for r in raw_rows]

                hdr_empty_tail = not hdr_cells[-1].strip()
                tail_empty_cnt = sum(1 for r in parsed if not r[-1].strip())
                tail_nonempty_cnt = len(parsed) - tail_empty_cnt
                has_spare_tail = (
                    (hdr_empty_tail and tail_nonempty_cnt >= 1)
                    or (tail_empty_cnt >= max(2, int(0.45 * len(parsed))) and tail_nonempty_cnt >= 1)
                )

                col1_num_cnt = sum(1 for r in parsed if _PURE_NUM_CELL_RE.match(r[1].strip()))
                col1_is_numeric = bool(_NUMERIC_COL_HDR_RE.search(hdr_cells[1])) or (
                    len(parsed) >= 3 and (col1_num_cnt / len(parsed)) >= 0.50
                )
                filled_c0 = ([hdr_cells[0].strip()] if hdr_cells[0].strip() else []) + [r[0].strip() for r in parsed if r[0].strip()]
                col0_is_codes = len(filled_c0) >= 2 and (
                    sum(1 for c in filled_c0 if _SUBCOL_CODE_PAT.match(c)) / len(filled_c0)
                ) >= 0.40

                changed = False
                if has_spare_tail:
                    for r in parsed:
                        c0, c1, c_last = r[0].strip(), r[1].strip(), r[-1].strip()
                        if not (c0 and c1 and c_last):
                            continue
                        is_num_overflow = (
                            col1_is_numeric
                            and not _PURE_NUM_CELL_RE.match(c1)
                            and len(re.findall(r"[A-Za-zÀ-ÿ]{2,}", c1)) >= 1
                            and bool(_PURE_NUM_CELL_RE.match(c_last))
                        )
                        is_dual_code_overflow = (
                            col0_is_codes
                            and bool(_SUBCOL_CODE_PAT.match(c0))
                            and bool(_SUBCOL_CODE_PAT.match(c1))
                            and not _SUBCOL_CODE_PAT.match(r[2].strip())
                        )
                        if is_num_overflow or is_dual_code_overflow:
                            r[0] = c0 if c0 == c1 else f"{c0} — {c1}"
                            r[1:-1] = r[2:]
                            r[-1] = ""
                            changed = True

                    if changed and hdr_empty_tail and all(not r[-1].strip() for r in parsed):
                        hdr_cells.pop()
                        for r in parsed:
                            r.pop()
                        n_cols -= 1

                # Cas C : tableau trilingue de codes (4 cols) où une ligne de description a perdu sa col 0 (décalée à gauche)
                if col0_is_codes and n_cols == 4:
                    last_code = hdr_cells[0].strip() if _SUBCOL_CODE_PAT.match(hdr_cells[0].strip()) else ""
                    for r in parsed:
                        c0 = r[0].strip()
                        if _SUBCOL_CODE_PAT.match(c0):
                            last_code = c0
                            continue
                        if (
                            last_code
                            and not r[3].strip()
                            and len(c0) >= 18
                            and len(r[1].strip()) >= 12
                            and len(r[2].strip()) >= 12
                            and not c0.lower().startswith("illustration")
                        ):
                            r[3] = r[2]
                            r[2] = r[1]
                            r[1] = r[0]
                            r[0] = last_code
                            changed = True

                if changed:
                    out.append("| " + " | ".join(hdr_cells) + " |")
                    out.append("| " + " | ".join(["---"] * n_cols) + " |")
                    for r in parsed:
                        out.append("| " + " | ".join(r) + " |")
                else:
                    out.extend(lines[i:j])
                i = j
            else:
                out.append(lines[i])
                i += 1

        return "\n".join(out)

    @staticmethod
    def detect_table_subcolumn_shift(md: str) -> list[str]:
        """
        Détecte dans `table_row_alignment_ok` tout tableau présentant encore :
        - une colonne d'en-tête vide à droite contenant des nombres ;
        - ou une colonne numérique (`Niveau 1`, `h`, `%`, `mAP`) contenant du texte alphabétique long.
        """
        issues: list[str] = []
        if not md or "| ---" not in md:
            return issues
        lines = md.splitlines()
        sep_re = re.compile(r"^\|\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|\s*$")
        i = 0
        while i < len(lines):
            if i + 1 < len(lines) and lines[i].lstrip().startswith("|") and sep_re.match(lines[i + 1].strip()):
                hdr_cells = _pipe_cells(lines[i])
                j = i + 2
                parsed: list[list[str]] = []
                while j < len(lines) and lines[j].lstrip().startswith("|"):
                    dl = lines[j].strip()
                    if not sep_re.match(dl):
                        parsed.append(_pipe_cells(dl))
                    j += 1
                n_cols = max([len(hdr_cells), *(len(r) for r in parsed)] or [0])
                if n_cols >= 3 and len(parsed) >= 2:
                    hdr_cells = hdr_cells + [""] * (n_cols - len(hdr_cells))
                    parsed = [r + [""] * (n_cols - len(r)) for r in parsed]

                    # 1. Colonne d'en-tête vide à droite contenant des nombres (exclut les en-têtes multi-lignes `colspan`, ex: Tableau 5 ISO 9712)
                    if not hdr_cells[-1].strip():
                        first_is_subhdr = (
                            bool(parsed)
                            and not parsed[0][0].strip()
                            and bool(parsed[0][-1].strip())
                            and not _PURE_NUM_CELL_RE.match(parsed[0][-1].strip())
                        )
                        if not first_is_subhdr:
                            num_tail = sum(1 for r in parsed if _PURE_NUM_CELL_RE.match(r[-1].strip()))
                            empty_tail = sum(1 for r in parsed if not r[-1].strip())
                            if num_tail >= 1 and empty_tail >= 1:
                                issues.append(f"colonne d'en-tête vide à droite avec {num_tail} valeur(s) numérique(s)")

                    # 2. Colonne numérique contenant du texte alphabétique long
                    for c_idx in range(1, n_cols):
                        h_txt = hdr_cells[c_idx].strip()
                        non_empty_c = [r[c_idx].strip() for r in parsed if r[c_idx].strip()]
                        if not non_empty_c:
                            continue
                        num_ratio = sum(1 for v in non_empty_c if _PURE_NUM_CELL_RE.match(v)) / len(non_empty_c)
                        is_num_col = bool(_NUMERIC_COL_HDR_RE.search(h_txt)) and num_ratio >= 0.45
                        if not is_num_col and len(non_empty_c) >= 4 and num_ratio >= 0.70:
                            is_num_col = True
                        if is_num_col:
                            bad_alpha = [
                                v for v in non_empty_c
                                if not _PURE_NUM_CELL_RE.match(v)
                                and len(v) >= 8
                                and len(re.findall(r"[A-Za-zÀ-ÿ]{2,}", v)) >= 2
                                and not re.search(r"\d", v)
                                and not re.match(r"^(?:not\s+defined|not\s+required|non\s+d[ée]fini|aucun)", v, re.I)
                            ]
                            if bad_alpha:
                                issues.append(f"texte long '{bad_alpha[0][:30]}' dans colonne numérique '{h_txt or c_idx}'")
                i = j
            else:
                i += 1
        return issues

    @staticmethod
    def _norm_exp_match_key(s: str) -> str:
        s_n = strip_accents(s).lower()
        s_n = re.sub(r"[–—−]", "-", s_n)
        return re.sub(r"\s+", " ", s_n).strip()

    @staticmethod
    def restore_table_scientific_exponents(
        md: str,
        page_dict: dict | None = None,
        reg_bbox: tuple[float, float, float, float] | None = None,
    ) -> str:
        """
        Protège et restaure les exposants scientifiques aplatis (`10–12 à 104`, `10–5 à 102` -> `$10^{-12}$ à $10^{4}$`)
        dans les cellules de tableaux :
        - en croisant prioritairement les spans PyMuPDF (`y0` plus haut et `size` plus petite que la base `10`) ;
        - avec un filet de secours prudent uniquement sur plages scientifiques univoques en contexte d'unité physique.
        """
        if not md or "| ---" not in md:
            return md

        # 1. Reconstruit les lignes avec exposants vérifiés depuis les spans PyMuPDF
        line_repl_map: dict[str, str] = {}
        if page_dict and reg_bbox:
            rx0, ry0, rx1, ry1 = reg_bbox
            for blk in page_dict.get("blocks") or []:
                if blk.get("type") != 0:
                    continue
                bb = blk.get("bbox") or (0, 0, 0, 0)
                if bb[2] < rx0 - 6.0 or bb[0] > rx1 + 6.0 or bb[3] < ry0 - 6.0 or bb[1] > ry1 + 6.0:
                    continue
                for ln in blk.get("lines") or []:
                    spans = [sp for sp in (ln.get("spans") or []) if sp.get("text", "")]
                    if len(spans) < 2:
                        continue
                    flat_parts: list[str] = []
                    latex_parts: list[str] = []
                    had_sup = False
                    k = 0
                    while k < len(spans):
                        sp = spans[k]
                        stxt = sp.get("text", "")
                        if k + 1 < len(spans):
                            nxt = spans[k + 1]
                            ntxt = nxt.get("text", "").strip()
                            sp_y0, nxt_y0 = float(sp["bbox"][1]), float(nxt["bbox"][1])
                            sp_sz, nxt_sz = float(sp.get("size", 0.0)), float(nxt.get("size", 0.0))
                            m_base = re.search(r"(^|[^\d])10\s*$", stxt)
                            if (
                                m_base
                                and re.fullmatch(r"[+\-–—−]?\d{1,2}", ntxt)
                                and nxt_y0 < sp_y0 - 0.4
                                and sp_sz > 0
                                and nxt_sz < sp_sz * 0.94
                            ):
                                exp_clean = re.sub(r"[–—−]", "-", ntxt)
                                prefix = stxt[: m_base.start() + len(m_base.group(1))]
                                flat_parts.append(stxt + nxt.get("text", ""))
                                latex_parts.append(f"{prefix}$10^{{{exp_clean}}}$")
                                had_sup = True
                                k += 2
                                continue
                        flat_parts.append(stxt)
                        latex_parts.append(stxt)
                        k += 1
                    if had_sup:
                        flat_s = re.sub(r"\s+", " ", "".join(flat_parts)).strip()
                        latex_s = re.sub(r"\s+", " ", "".join(latex_parts)).strip()
                        key = _norm_exp_match_key(flat_s)
                        if key:
                            line_repl_map[key] = latex_s

        has_phys_ctx = bool(_PHYS_UNIT_TBL_RE.search(md))
        sci_range_re = re.compile(
            r"\b10([–—−-])(\d{1,2})\s+(à|a|to)\s+10(?:([–—−-])(\d{1,2})|([1-9]))\b",
            re.I,
        )
        sci_to_one_re = re.compile(
            r"\b10([–—−-])(\d{1,2})\s+(à|a|to)\s+(1)\b",
            re.I,
        )

        def _fix_cell(cell: str) -> str:
            c = cell.strip()
            if not c or "10^" in c or "10^{" in c:
                return cell
            ckey = _norm_exp_match_key(c)
            if ckey in line_repl_map:
                return line_repl_map[ckey]
            if has_phys_ctx:
                c2 = sci_range_re.sub(
                    lambda m: (
                        f"$10^{{-{m.group(2)}}}$ {m.group(3)} $10^{{-{m.group(5)}}}$"
                        if m.group(4)
                        else f"$10^{{-{m.group(2)}}}$ {m.group(3)} $10^{{{m.group(6)}}}$"
                    ),
                    c,
                )
                c2 = sci_to_one_re.sub(
                    lambda m: f"$10^{{-{m.group(2)}}}$ {m.group(3)} {m.group(4)}",
                    c2,
                )
                return c2
            return cell

        out_lines: list[str] = []
        sep_re = re.compile(r"^\|\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|\s*$")
        for ln in md.splitlines():
            if ln.lstrip().startswith("|") and not sep_re.match(ln.strip()):
                cells = _pipe_cells(ln)
                new_cells = [_fix_cell(c) for c in cells]
                if new_cells != cells:
                    out_lines.append("| " + " | ".join(new_cells) + " |")
                    continue
            out_lines.append(ln)
        return "\n".join(out_lines)

    @staticmethod
    def attach_table_illustration_bands_to_table(
        tbl_md: str,
        tbl_bbox: tuple[float, float, float, float],
        band_results: list[dict],
        page_blocks: list[dict] | None = None,
    ) -> tuple[str, list[dict]]:
        """
        Rattache les analyses de bandes de croquis directement après la ligne de code normative correspondante
        (ex: `5011` -> 4 croquis, `5012` -> 2 croquis, `2014` en ligne 0 de suite) :
        - préserve les lignes texte existantes du tableau strictement intactes (sans jamais les réécrire/découper) ;
        - donne priorité absolue au `ref_code` explicite lu sur le croquis s'il existe en colonne 1 ;
        - renseigne aussi les blocs `figure_asset` liés (`parent_table_ref`, `content`, `structured_data`).
        """
        if not tbl_md or "| ---" not in tbl_md or not band_results:
            return tbl_md, []

        lines = tbl_md.splitlines()
        sep_re = re.compile(r"^\|\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|\s*$")
        sep_idx = next((idx for idx in range(1, len(lines)) if sep_re.match(lines[idx].strip())), -1)
        if sep_idx < 1:
            return tbl_md, []

        hdr_idx = sep_idx - 1
        hdr_cells = _pipe_cells(lines[hdr_idx])
        n_cols = len(hdr_cells)
        if n_cols < 2:
            return tbl_md, []

        end_idx = sep_idx + 1
        while end_idx < len(lines) and lines[end_idx].lstrip().startswith("|"):
            end_idx += 1

        # Conserve les lignes originales brutes intactes (sans jamais les re-découper ni décaler les colonnes)
        raw_data_lines: list[str] = []
        parsed_col0: list[str] = []
        for dl in lines[sep_idx + 1 : end_idx]:
            if sep_re.match(dl.strip()):
                continue
            raw_data_lines.append(dl)
            cells = _pipe_cells(dl)
            parsed_col0.append(cells[0].strip() if cells else "")

        code_pat = re.compile(r"^(?:[A-Z]{0,3}\d{2,4}(?:[.-]\d+)*|\d{3,4})$")
        code_rows: list[tuple[int, str]] = []
        hdr_c0 = hdr_cells[0].strip()
        if code_pat.match(hdr_c0):
            # Tableau de suite sans ligne d'en-tête répétée (ex: `| 2014 | linear porosity | ... |`)
            code_rows.append((-1, hdr_c0))
        for r_i, c0 in enumerate(parsed_col0):
            # Extrait le code de tête même après fusion `504 — 5041`
            c0_parts = [p.strip() for p in re.split(r"\s*[—–/]\s*", c0) if p.strip()]
            matched_code = next((p for p in reversed(c0_parts) if code_pat.match(p)), "")
            if matched_code:
                code_rows.append((r_i, matched_code))
                if len(c0_parts) > 1 and code_pat.match(c0_parts[0]) and c0_parts[0] != matched_code:
                    code_rows.append((r_i, c0_parts[0]))

        if not code_rows:
            return tbl_md, []

        ty0, ty1 = tbl_bbox[1], tbl_bbox[3]
        tbl_h = max(1.0, ty1 - ty0)
        code_set_ordered = list(code_rows)
        total_visual_rows = max(1, len(raw_data_lines) + (1 if hdr_c0 and code_pat.match(hdr_c0) else 0))

        insertions: dict[int, list[str]] = {}
        attached_records: list[dict] = []

        for bres in sorted(band_results, key=lambda b: (b["band_bbox"][1], b["band_bbox"][0])):
            parsed = bres.get("parsed") or {}
            if not isinstance(parsed, dict):
                continue

            # Priorité absolue au `ref_code` explicite lu sur les croquis (`sketches[i].ref_code`), puis `ref_codes`
            raw_codes: list[str] = []
            for sk in parsed.get("sketches") or []:
                if isinstance(sk, dict) and _clean_vis_field(sk.get("ref_code")):
                    raw_codes.append(_clean_vis_field(sk.get("ref_code")))
            for c in parsed.get("ref_codes") or []:
                cc = _clean_vis_field(c)
                if cc and cc not in raw_codes:
                    raw_codes.append(cc)

            target_r_idx: int | None = None
            target_code: str = ""
            # Passe 1 : correspondance exacte prioritaire dans la colonne 1 (y compris ligne d'en-tête `-1`)
            for rc in raw_codes:
                rc_clean = re.sub(r"\s+", "", rc)
                for r_i, tbl_code in code_set_ordered:
                    if tbl_code == rc_clean:
                        target_r_idx = r_i
                        target_code = tbl_code
                        break
                if target_r_idx is not None:
                    break

            # Passe 2 : correspondance préfixe/sous-chaîne uniquement si aucune correspondance exacte
            if target_r_idx is None:
                for rc in raw_codes:
                    rc_clean = re.sub(r"\s+", "", rc)
                    for r_i, tbl_code in code_set_ordered:
                        if rc_clean and (rc_clean in tbl_code or tbl_code in rc_clean):
                            target_r_idx = r_i
                            target_code = tbl_code
                            break
                    if target_r_idx is not None:
                        break

            # Passe 3 : proximité Y uniquement si aucun code explicite n'a été lu/trouvé en colonne 1
            if target_r_idx is None:
                band_cy = (bres["band_bbox"][1] + bres["band_bbox"][3]) / 2.0
                rel_y = max(0.0, min(1.0, (band_cy - ty0) / tbl_h))
                offset = -1 if (hdr_c0 and code_pat.match(hdr_c0)) else 0
                approx_r = rel_y * total_visual_rows + offset
                earlier = [(r_i, tc) for r_i, tc in code_set_ordered if r_i <= approx_r]
                target_r_idx, target_code = earlier[-1] if earlier else code_set_ordered[0]

            sketches = [
                sk for sk in (parsed.get("sketches") or [])
                if isinstance(sk, dict) and _clean_vis_field(sk.get("description"))
            ]
            sketch_cnt = max(
                int(parsed.get("sketch_count") or 0),
                len(sketches),
                int(bres.get("expected_count") or 0),
            )
            summary = _clean_vis_field(parsed.get("summary")).replace("|", r"\|")
            if sketches:
                sk_parts = [
                    f"{idx_s}. {_clean_vis_field(sk.get('description')).replace('|', r'\|')}"
                    for idx_s, sk in enumerate(sketches, 1)
                ]
                body_desc = " ; ".join(sk_parts)
            elif summary:
                body_desc = summary
            else:
                continue

            assets = [str(a) for a in (bres.get("asset_paths") or []) if a]
            asset_suffix = f" ({', '.join(assets)})" if assets else ""
            label_hdr = (
                f"Illustrations ({sketch_cnt} croquis — repère {target_code})"
                if sketch_cnt > 1
                else f"Illustration ({sketch_cnt} croquis — repère {target_code})"
            )
            cell_txt = f"{label_hdr} : {body_desc}{asset_suffix}"

            sub_row_cells = [target_code, cell_txt] + [""] * (n_cols - 2)
            sub_row_line = "| " + " | ".join(sub_row_cells) + " |"

            # Si rattaché à la ligne de tête `-1`, insérer après d'éventuelles lignes de suite sans code
            ins_key = target_r_idx
            if ins_key == -1:
                first_code_data_idx = next((ri for ri, _ in code_set_ordered if ri >= 0), len(raw_data_lines))
                ins_key = first_code_data_idx - 1
            insertions.setdefault(ins_key, []).append(sub_row_line)

            rec = {
                "ref_code": target_code,
                "sketch_count": sketch_cnt,
                "sketches": sketches,
                "summary": summary,
                "assets": assets,
            }
            attached_records.append(rec)

            if page_blocks is not None:
                pic_slots = list(bres.get("pic_slots") or [])
                for idx_p, p_slot in enumerate(pic_slots):
                    if 0 <= p_slot < len(page_blocks):
                        meta = page_blocks[p_slot].setdefault("extraction_meta", {})
                        meta["parent_table_ref"] = target_code
                        meta["tool"] = "table_band"
                        # Stocke aussi la description du croquis dans le bloc figure_asset lié
                        sk_txt = (
                            f"{label_hdr} : {_clean_vis_field(sketches[idx_p].get('description'))}"
                            if idx_p < len(sketches)
                            else f"{label_hdr} : {body_desc}"
                        )
                        if not (page_blocks[p_slot].get("content") or "").strip():
                            page_blocks[p_slot]["content"] = sk_txt
                        if page_blocks[p_slot].get("structured_data") is None:
                            page_blocks[p_slot]["structured_data"] = {
                                "figure_kind": "schematic",
                                "has_meaningful_data": True,
                                "parent_table_ref": target_code,
                                "sketch_count": sketch_cnt,
                                "sketches": sketches,
                                "summary": summary or body_desc,
                            }

        if not insertions:
            return tbl_md, []

        rebuilt_lines: list[str] = []
        if -1 in insertions:
            rebuilt_lines.extend(insertions[-1])
        for r_i, raw_ln in enumerate(raw_data_lines):
            rebuilt_lines.append(raw_ln)
            for ins_ln in insertions.get(r_i, []):
                rebuilt_lines.append(ins_ln)

        out_tbl = [
            lines[hdr_idx],
            lines[sep_idx],
            *rebuilt_lines,
        ]
        new_lines = lines[:hdr_idx] + out_tbl + lines[end_idx:]
        return "\n".join(new_lines), attached_records

    @staticmethod
    def _levenshtein_bounded(a: str, b: str, max_dist: int = 4) -> int:
        if abs(len(a) - len(b)) > max_dist:
            return max_dist + 1
        if a == b:
            return 0
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i] + [0] * len(b)
            row_min = i
            for j, cb in enumerate(b, 1):
                cost = 0 if ca == cb else 1
                val = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
                cur[j] = val
                if val < row_min:
                    row_min = val
            if row_min > max_dist:
                return max_dist + 1
            prev = cur
        return prev[-1]

    @staticmethod
    def _is_broken_kerning_words(words: list[tuple[float, float, float, float, str]]) -> bool:
        """Détecte une couche PyMuPDF à crénage éclaté lettre-par-lettre (ex: ISO 20484 p. 15–16)."""
        if len(words) < 12:
            return False
        single_alpha = sum(1 for w in words if len(w[4].strip()) == 1 and w[4].strip().isalpha())
        return (single_alpha / len(words)) >= 0.28

    @staticmethod
    def _normalize_pdf_crop_words_for_anchor(
        crop_words: list[tuple[float, float, float, float, str]],
    ) -> list[str]:
        """
        Reconstruit la séquence propre de mots PyMuPDF d'une bbox en :
        - normalisant les ligatures Unicode (`ﬁ` -> `fi`, `ﬂ` -> `fl`, `ﬀ` -> `ff`) ;
        - recollant les mots coupés par césure en fin de ligne (`pro-` + `fit` -> `profit`) ;
        - recollant les fragments adjacents sur la même ligne séparés par un micro-écart (`<= 2.2 pt`).
        """
        if not crop_words:
            return []
        lig_table = str.maketrans({"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl"})
        ordered = sorted(crop_words, key=lambda w: (round(float(w[3]) / 4.0), float(w[0])))
        merged_raw: list[tuple[float, float, float, float, str]] = []
        idx = 0
        while idx < len(ordered):
            x0, y0, x1, y1, raw_t = ordered[idx]
            t = str(raw_t).translate(lig_table).strip()
            if not t:
                idx += 1
                continue
            # Recolle un mot coupé par césure (`diffrac-` + `tion`) sur la ligne suivante
            if t.endswith("-") and len(t) >= 3 and t[-2].isalpha() and idx + 1 < len(ordered):
                nx0, ny0, nx1, ny1, nraw = ordered[idx + 1]
                nt = str(nraw).translate(lig_table).strip()
                if nt and nt[0].islower() and (float(ny0) > float(y0) + 3.0):
                    merged_raw.append((float(x0), float(y0), float(nx1), float(ny1), t[:-1] + nt))
                    idx += 2
                    continue
            merged_raw.append((float(x0), float(y0), float(x1), float(y1), t))
            idx += 1

        alpha_tok_re = re.compile(r"[A-Za-zÀ-ÿ]{2,}")
        seq: list[str] = []
        for _, _, _, _, tok in merged_raw:
            # Ignore les moignons de césure non résolus (`diffrac-`)
            if tok.endswith("-") and len(tok) >= 3 and tok[-2].isalpha():
                continue
            for sub_t in alpha_tok_re.findall(tok):
                seq.append(sub_t)
        return seq

    @staticmethod
    def apply_pymupdf_orthographic_anchor(
        content: str,
        crop_words: list[tuple[float, float, float, float, str]],
        *,
        anchor_source: str = "pymupdf",
        page_pdf_word_count: int = 0,
        page_words: list[tuple[float, float, float, float, str]] | None = None,
    ) -> str:
        """
        Garde-fou orthographique déterministe par ancrage PyMuPDF (pages natives propres uniquement) :
        - inactif sur scans (`anchor_source != 'pymupdf'`), pages courtes (`<= 40` mots) ou crénage cassé ;
        - recolle d'abord les césures et ligatures PyMuPDF et ne tronque jamais un mot VLM en préfixe court ;
        - protège les mots suivis d'un exposant LaTeX (`mois$^{\\text{a}}$`) et préserve les accents français ;
        - corrige les substitutions visuelles du VLM 9B (`Pécllet` -> `Péclet`, `Mercur` -> `Mercure`,
          `contribute` -> `contribue`, `épreuve` -> `éprouvette`, `équipement` -> `équipage`) et la casse
          d'argument mathématique (`M_0(kr)` -> `M_0(kR)`).
        """
        if not content or anchor_source != "pymupdf" or page_pdf_word_count <= 40 or not crop_words:
            return content
        check_pool = page_words if page_words else crop_words
        if _is_broken_kerning_words(check_pool) or _is_broken_kerning_words(crop_words):
            return content

        alpha_tok_re = re.compile(r"[A-Za-zÀ-ÿ]{2,}")
        pdf_seq = _normalize_pdf_crop_words_for_anchor(crop_words)
        if not pdf_seq:
            return content

        pdf_case_map: dict[str, Counter] = {}
        for t in pdf_seq:
            pdf_case_map.setdefault(t.casefold(), Counter())[t] += 1
        pdf_vocab = {k: cnt.most_common(1)[0][0] for k, cnt in pdf_case_map.items()}
        pdf_counts = Counter(t.casefold() for t in pdf_seq)

        pdf_neighbors: dict[str, set[tuple[str, str]]] = {}
        for idx_w, tok in enumerate(pdf_seq):
            lk = tok.casefold()
            prv = pdf_seq[idx_w - 1].casefold() if idx_w > 0 else ""
            nxt = pdf_seq[idx_w + 1].casefold() if idx_w + 1 < len(pdf_seq) else ""
            pdf_neighbors.setdefault(lk, set()).add((prv, nxt))

        parts = re.split(r"(\$\$.*?\$\$|\$[^$\n]+\$)", content, flags=re.DOTALL)
        vlm_counts: Counter = Counter()
        for p_idx in range(0, len(parts), 2):
            for t in alpha_tok_re.findall(parts[p_idx]):
                vlm_counts[t.casefold()] += 1

        def _preserve_case(orig: str, repl: str) -> str:
            if orig.isupper():
                return repl.upper()
            if orig[0].isupper() and repl[0].islower():
                return repl[0].upper() + repl[1:]
            if orig[0].islower() and repl[0].isupper():
                return repl[0].lower() + repl[1:]
            return repl

        def _accent_count(s: str) -> int:
            return sum(1 for c in s if c in ACCENTED_CHARS)

        def _has_impossible_doubled_consonant(word_l: str, cand_l: str) -> bool:
            """True si `word_l` comporte une consonne doublée parasite absente de `cand_l` (ex: `pécllet` -> `péclet`)."""
            return bool(re.search(r"[^aeiouyàâäéèêëîïôöùûüç]([bcdfghjklmnpqrstvwxz])\1", word_l)) and len(cand_l) == len(word_l) - 1

        def _fix_prose_chunk(chunk: str, next_is_math: bool) -> str:
            matches = list(alpha_tok_re.finditer(chunk))
            if not matches:
                return chunk
            seq_vlm = [m.group(0) for m in matches]
            replacements: dict[int, str] = {}

            for idx_m, m in enumerate(matches):
                tok = m.group(0)
                tl = tok.casefold()
                if len(tok) < 4 or tok.isupper():
                    continue
                before_ctx = chunk[max(0, m.start() - 12) : m.start()]
                if "assets/" in before_ctx or "http" in before_ctx or "://" in before_ctx:
                    continue
                # Protège un mot suivi immédiatement d'un exposant/note LaTeX (`mois$^{\text{a}}$`, `connus${}^{(1)}$`)
                if next_is_math and m.end() == len(chunk):
                    continue

                prv_v = seq_vlm[idx_m - 1].casefold() if idx_m > 0 else ""
                nxt_v = seq_vlm[idx_m + 1].casefold() if idx_m + 1 < len(seq_vlm) else ""

                if tl in pdf_vocab:
                    # Mot déjà présent dans le PDF : ne corrige un glissement lexical (`épreuve` -> `éprouvette`)
                    # que si `tl` est en excès dans VLM et qu'un mot PDF sensiblement plus long manque au MÊME contexte exact
                    if vlm_counts[tl] <= pdf_counts[tl]:
                        continue
                    if not (prv_v and nxt_v):
                        continue
                    ctx_cands: list[tuple[int, str]] = []
                    for pk, orig_p in pdf_vocab.items():
                        if pk == tl or pdf_counts[pk] <= vlm_counts[pk]:
                            continue
                        if len(pk) < len(tl) + 2 or tl.startswith(pk):
                            continue
                        if strip_accents(pk[:3]) != strip_accents(tl[:3]):
                            continue
                        d = _levenshtein_bounded(tl, pk, max_dist=4)
                        if d <= 4:
                            nbs = pdf_neighbors.get(pk, set())
                            if any(p0 == prv_v and n0 == nxt_v for p0, n0 in nbs):
                                ctx_cands.append((d, orig_p))
                    if len(ctx_cands) == 1:
                        replacements[idx_m] = _preserve_case(tok, ctx_cands[0][1])
                    continue

                # Token absent de la couche PyMuPDF de la bbox
                first_c = strip_accents(tl[0])
                cands_strong: list[tuple[int, str]] = []
                cands_ctx: list[tuple[int, str]] = []

                for pk, orig_p in pdf_vocab.items():
                    if strip_accents(pk[0]) != first_c:
                        continue
                    if pdf_counts[pk] <= vlm_counts[pk]:
                        continue
                    # Ne jamais remplacer un mot complet par un préfixe tronqué (`diffraction` -> `diffrac`)
                    if tl.startswith(pk):
                        continue
                    # Ne jamais supprimer un accent français valide (`vidéo` -> `video`, `réglerai` -> `règlerai`)
                    if strip_accents(tl) == strip_accents(pk) and _accent_count(tok) >= _accent_count(orig_p):
                        continue

                    d = _levenshtein_bounded(tl, pk, max_dist=4)
                    if d > 4:
                        continue
                    nbs = pdf_neighbors.get(pk, set())
                    both_nb = bool(prv_v and nxt_v and any(p0 == prv_v and n0 == nxt_v for p0, n0 in nbs))
                    start_nb = bool(idx_m == 0 and nxt_v and any(n0 == nxt_v for _, n0 in nbs))
                    one_nb = bool((prv_v and any(p0 == prv_v for p0, _ in nbs)) or (nxt_v and any(n0 == nxt_v for _, n0 in nbs)))

                    # Cas 1 : mot VLM tronqué complété par le PDF (`Mercur` -> `Mercure`), sans coller de note (`levelsa`, `requiredb`)
                    if (
                        d == 1
                        and len(pk) == len(tl) + 1
                        and pk.startswith(tl)
                        and not (pk[-1] in ("a", "b") and tl[-1] in ("s", "d", "t"))
                        and not (pk[-1] in ("s", "r") and not both_nb)
                    ):
                        cands_strong.append((d, orig_p))
                    # Cas 2 : consonne doublée parasite dans le VLM (`Pécllet` -> `Péclet`)
                    elif d == 1 and _has_impossible_doubled_consonant(tl, pk):
                        cands_strong.append((d, orig_p))
                    # Cas 3 : interférence lexicale prouvée par voisinage (`contribute` -> `contribue`, `équipement` -> `équipage`)
                    elif d <= 2 and (both_nb or start_nb) and len(pk) >= len(tl) - 1:
                        if len(pk) < len(tl) and not tl.endswith(("te", "ed", "ing")):
                            continue
                        cands_strong.append((d, orig_p))
                    # Cas 4 : substitution visuelle de même racine >= 3 car. confirmée par contexte (`épreuve` -> `éprouvette`, `équipement` -> `équipage`)
                    elif (
                        d <= 4
                        and len(tl) >= 5
                        and len(pk) >= len(tl)
                        and strip_accents(pk[:3]) == strip_accents(tl[:3])
                        and (both_nb or (one_nb and len(pk) >= len(tl) + 2))
                    ):
                        cands_ctx.append((d, orig_p))

                if cands_strong:
                    cands_strong.sort(key=lambda z: z[0])
                    if len(cands_strong) == 1 or cands_strong[0][0] < cands_strong[1][0]:
                        replacements[idx_m] = _preserve_case(tok, cands_strong[0][1])
                elif cands_ctx:
                    cands_ctx.sort(key=lambda z: z[0])
                    if len(cands_ctx) == 1 or cands_ctx[0][0] < cands_ctx[1][0]:
                        replacements[idx_m] = _preserve_case(tok, cands_ctx[0][1])

            if not replacements:
                return chunk
            out_s: list[str] = []
            last_pos = 0
            for idx_m, m in enumerate(matches):
                if idx_m in replacements:
                    out_s.append(chunk[last_pos : m.start()])
                    out_s.append(replacements[idx_m])
                    last_pos = m.end()
            out_s.append(chunk[last_pos:])
            return "".join(out_s)

        # Casse d'argument mathématique ciblée (`M_0(kr)` -> `M_0(kR)`) si prouvée dans les mots PyMuPDF de la bbox
        crop_joined = " ".join(str(w[4]) for w in crop_words)
        math_fn_arg_re = re.compile(r"\b([A-Z])_(\d)\(([A-Za-z]{2})\)")

        def _fix_math_chunk(m_chunk: str) -> str:
            def _repl_fn(m: re.Match) -> str:
                fn, sub, arg = m.group(1), m.group(2), m.group(3)
                base_tok = f"{fn}{sub}"
                if re.search(rf"\b{re.escape(base_tok)}\s*\(?\s*{re.escape(arg)}\b", crop_joined):
                    return m.group(0)
                alt_m = re.search(rf"\b{re.escape(base_tok)}\s*\(?\s*({re.escape(arg)})\b", crop_joined, re.I)
                if alt_m and alt_m.group(1) != arg:
                    return f"{fn}_{sub}({alt_m.group(1)})"
                return m.group(0)

            return math_fn_arg_re.sub(_repl_fn, m_chunk)

        for p_idx in range(0, len(parts), 2):
            next_is_math = (p_idx + 1) < len(parts)
            parts[p_idx] = _fix_prose_chunk(parts[p_idx], next_is_math=next_is_math)
        for p_idx in range(1, len(parts), 2):
            parts[p_idx] = _fix_math_chunk(parts[p_idx])
        return "".join(parts)

# Alias rétro-compatibles vers les méthodes de classe
_prepend_normative_header_if_needed = TableProcessor._prepend_normative_header_if_needed
_pipe_cells = TableProcessor._pipe_cells
fill_markdown_table_rowspans = TableProcessor.fill_markdown_table_rowspans
normalize_markdown_pipe_tables = TableProcessor.normalize_markdown_pipe_tables
recover_flat_normative_table = TableProcessor.recover_flat_normative_table
_parse_html_table_rows = TableProcessor._parse_html_table_rows
_should_left_pad_empty_corner_row0 = TableProcessor._should_left_pad_empty_corner_row0
class NativeLayerVerifier:
    """
    la couche texte native PyMuPDF comme vérité terrain là où elle existe (pages natives).
    - `native_table_grid_from_page` : grille du tableau natif (`page.find_tables`), groupes empilés dépliés,
      cellules fusionnées verticalement recopiées (même convention d'aplatissement que le pipeline) ;
    - `reconcile_table_with_native_grid` : remplace un tableau VLM dont les valeurs sont dans la mauvaise
      colonne/ligne (ex. `rowspan` faux de LightOnOCR-3) par la grille native, seulement si les deux
      décrivent sans ambiguïté le même tableau ;
    - `restore_missing_native_edge_lines` : réinsère la 1re/dernière ligne native d'un crop texte+formule
      que le VLM a omise (« où V est donné par : »).
    """

    _NUM_RE = re.compile(r"(?<![\w.,])[-+−]?\d+(?:[.,]\d+)*(?![\w])")

    @staticmethod
    def _ascii_tokens(text: str, min_len: int = 1) -> list[str]:
        import unicodedata

        norm_t = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode().lower()
        return [t for t in re.findall(r"[a-z0-9]+", norm_t) if len(t) >= min_len]

    @staticmethod
    def native_table_grid_from_page(page, reg_bbox) -> list[list[str]] | None:
        import pymupdf

        try:
            x0, y0, x1, y1 = reg_bbox
            clip = pymupdf.Rect(x0 - 8.0, y0 - 8.0, x1 + 8.0, y1 + 8.0) & page.rect
            if clip.is_empty:
                return None
            tabs = page.find_tables(clip=clip)
        except Exception:
            return None
        best, best_area = None, 0.0
        for t in getattr(tabs, "tables", []) or []:
            inter = pymupdf.Rect(t.bbox) & clip
            area = 0.0 if inter.is_empty else inter.get_area()
            if area > best_area:
                best, best_area = t, area
        if best is None or best_area < 0.25 * max(1.0, clip.get_area()):
            return None
        try:
            rows = best.extract()
        except Exception:
            return None
        if not rows or len(rows) < 2 or len(rows[0]) < 2:
            return None

        grid: list[list[str | None]] = []
        for r in rows:
            parts = [None if c is None else [s.strip() for s in str(c).split("\n")] for c in r]
            multi = [len(p) for p in parts if p is not None and len(p) > 1]
            k = max(multi) if multi else 1
            stacked = (
                k > 1
                and sum(1 for p in parts if p is not None and len(p) == k) >= 2
                and all(p is None or len(p) in (1, k) for p in parts)
            )
            if stacked:
                for i in range(k):
                    grid.append([None if p is None else (p[i] if len(p) == k else p[0]) for p in parts])
            else:
                grid.append([None if p is None else " ".join(s for s in p if s) for p in parts])
        out: list[list[str]] = []
        for ri, row in enumerate(grid):
            filled = [
                (c if c is not None else (out[ri - 1][ci] if ri > 0 and ci < len(out[ri - 1]) else ""))
                for ci, c in enumerate(row)
            ]
            out.append([re.sub(r"\s+", " ", c).strip() for c in filled])
        if not any(any(c for c in row) for row in out[1:]):
            return None
        return out

    @classmethod
    def reconcile_table_with_native_grid(cls, md: str, native_grid: list[list[str]] | None) -> tuple[str, bool]:
        if not md or not native_grid or len(native_grid) < 2:
            return md, False
        blocks = list(re.finditer(r"(?m)^\|[^\n]*\|(?:\n\|[^\n]*\|)+", md))
        if len(blocks) != 1:
            return md, False
        blk = blocks[0].group(0)
        lines = [ln for ln in blk.split("\n") if ln.strip()]
        if len(lines) < 3 or not re.match(r"^\|\s*:?-{2,}", lines[1]):
            return md, False

        def _cells(ln: str) -> list[str]:
            return [c.strip() for c in ln.strip().strip("|").split("|")]

        vlm_hdr = _cells(lines[0])
        vlm_rows = [_cells(ln) for ln in lines[2:]]
        n_cols = len(native_grid[0])
        if len(vlm_hdr) != n_cols:
            return md, False

        def _nums(rows: list[list[str]]) -> list[tuple[int, str]]:
            out = []
            for row in rows:
                for ci, c in enumerate(row):
                    for t in cls._NUM_RE.findall(c):
                        out.append((ci, t.replace(",", ".").replace("−", "-")))
            return out

        nat_rows = native_grid[1:]
        n_v = Counter(t for _, t in _nums(vlm_rows))
        n_n = Counter(t for _, t in _nums(nat_rows))
        if sum(n_n.values()) < 4:
            return md, False
        inter = sum((n_v & n_n).values())
        if inter / max(1, sum(n_v.values())) < 0.9 or inter / max(1, sum(n_n.values())) < 0.9:
            return md, False
        # Garde-fou police cassée : les mots natifs doivent être lus aussi par le VLM
        w_nat = set(cls._ascii_tokens(" ".join(" ".join(r) for r in native_grid), 3))
        w_vlm = set(cls._ascii_tokens(blk, 3))
        if w_nat and len(w_nat & w_vlm) / len(w_nat) < 0.6:
            return md, False

        # Qualité de la grille native : pas de cellules massivement vides
        nat_cells = [c for r in nat_rows for c in r]
        if not nat_cells or sum(1 for c in nat_cells if not c) / len(nat_cells) > 0.3:
            return md, False
        # Même structure de lignes : on compare uniquement les lignes porteuses de nombres
        # (les en-têtes multi-lignes et la mise en forme LaTeX ne doivent pas déclencher de remplacement)
        v_num_rows = [r for r in vlm_rows if cls._NUM_RE.search(" ".join(r))]
        n_num_rows = [r for r in nat_rows if cls._NUM_RE.search(" ".join(r))]
        if len(n_num_rows) < 2 or abs(len(v_num_rows) - len(n_num_rows)) > max(1, len(n_num_rows) // 10):
            return md, False

        def _cols_by_tok(row: list[str]) -> dict[str, set[int]]:
            out: dict[str, set[int]] = {}
            for ci, t in _nums([row]):
                out.setdefault(t, set()).add(ci)
            return out

        # Défaut avéré : une même valeur, présente des deux côtés sur la même ligne, dans une autre colonne
        misplaced = 0
        for vr, nr in zip(v_num_rows, n_num_rows):
            vc, nc = _cols_by_tok(vr), _cols_by_tok(nr)
            misplaced += sum(1 for t in vc.keys() & nc.keys() if vc[t] != nc[t])
        if misplaced == 0:
            return md, False  # déjà conforme au natif (différences de forme seulement)

        def _fmt(row: list[str]) -> str:
            return "| " + " | ".join(c.replace("|", r"\|") for c in row) + " |"

        native_md = "\n".join(
            [_fmt(native_grid[0]), "| " + " | ".join("---" for _ in range(n_cols)) + " |"]
            + [_fmt(r) for r in nat_rows]
        )
        return md[: blocks[0].start()] + native_md + md[blocks[0].end():], True

    @classmethod
    def restore_missing_native_edge_lines(
        cls,
        content: str,
        crop_words: list[tuple[float, float, float, float, str]],
        reg_bbox=None,
        other_bboxes=None,
    ) -> tuple[str, int]:
        """
        Réinsère la première/dernière ligne native d'un crop contenant une formule si le VLM l'a omise.
        Une ligne dont les mots appartiennent aussi à une autre zone de la page (`other_bboxes`) n'est jamais
        réinjectée (elle est déjà portée par le bloc voisin : pas de doublon).
        """
        if not content or "$$" not in content or not crop_words:
            return content, 0
        words = list(crop_words)
        if reg_bbox is not None:
            bx0, by0, bx1, by1 = reg_bbox
            words = [
                w for w in words
                if (w[0] + w[2]) / 2 >= bx0 - 2 and (w[0] + w[2]) / 2 <= bx1 + 2
                and (w[1] + w[3]) / 2 >= by0 - 2 and (w[1] + w[3]) / 2 <= by1 + 2
            ]
        if not words:
            return content, 0
        hs = sorted(max(0.5, w[3] - w[1]) for w in words)
        tol = 0.5 * hs[len(hs) // 2]
        lines: list[list[tuple]] = []
        for w in sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0])):
            yc = (w[1] + w[3]) / 2
            if lines and abs(((lines[-1][0][1] + lines[-1][0][3]) / 2) - yc) <= tol:
                lines[-1].append(w)
            else:
                lines.append([w])
        if len(lines) < 2:
            return content, 0
        content_tok = set(cls._ascii_tokens(content, 3))
        content_flat = "".join(cls._ascii_tokens(content))

        def _missing(line: list[tuple]) -> str | None:
            txt = " ".join(w[4] for w in sorted(line, key=lambda w: w[0])).strip()
            if other_bboxes:
                inside_other = sum(
                    1 for w in line
                    if any(
                        ob[0] - 2 <= (w[0] + w[2]) / 2 <= ob[2] + 2 and ob[1] - 2 <= (w[1] + w[3]) / 2 <= ob[3] + 2
                        for ob in other_bboxes
                    )
                )
                if inside_other >= 0.5 * len(line):
                    return None
            # Ligne de formule native (déjà rendue en LaTeX par le VLM) : jamais réinjectée
            all_toks = cls._ascii_tokens(txt)
            if (
                re.search(r"[=+×÷∑∫√≤≥≈]", txt)
                or re.search(r"\(\s*(?:[IVXLC]+\.)?\d+(?:\.\d+)?\s*\)\s*$", txt)
                or (all_toks and sum(1 for t in all_toks if len(t) <= 2) / len(all_toks) >= 0.6)
            ):
                return None
            toks = cls._ascii_tokens(txt, 3)
            # Ligne de prose (>= 2 mots de >= 3 lettres), pas une ligne de formule
            if len(toks) < 2 or sum(1 for t in toks if not t.isdigit()) < 2:
                return None
            if "".join(cls._ascii_tokens(txt)) in content_flat:
                return None
            recall = sum(1 for t in toks if t in content_tok) / len(toks)
            return txt if recall < 0.5 else None

        out, added = content, 0
        first = _missing(lines[0])
        if first:
            out, added = f"{first}\n{out}", added + 1
        last = _missing(lines[-1])
        if last and last != first:
            out, added = f"{out}\n{last}", added + 1
        return out, added


native_table_grid_from_page = NativeLayerVerifier.native_table_grid_from_page
reconcile_table_with_native_grid = NativeLayerVerifier.reconcile_table_with_native_grid
restore_missing_native_edge_lines = NativeLayerVerifier.restore_missing_native_edge_lines

record_table_structure = TableProcessor.record_table_structure
html_tables_to_markdown = TableProcessor.html_tables_to_markdown
reconcile_table_top_caption = TableProcessor.reconcile_table_top_caption
_norm_kv_table_key = TableProcessor._norm_kv_table_key
_right_col_num_tokens = TableProcessor._right_col_num_tokens
_group_pdf_words_for_kv_table = TableProcessor._group_pdf_words_for_kv_table
_analyze_native_kv_table_alignment = TableProcessor._analyze_native_kv_table_alignment
detect_native_table_row_shift = TableProcessor.detect_native_table_row_shift
reconcile_native_table_row_alignment = TableProcessor.reconcile_native_table_row_alignment
repair_table_subcolumn_shifts = TableProcessor.repair_table_subcolumn_shifts
detect_table_subcolumn_shift = TableProcessor.detect_table_subcolumn_shift
_norm_exp_match_key = TableProcessor._norm_exp_match_key
restore_table_scientific_exponents = TableProcessor.restore_table_scientific_exponents
attach_table_illustration_bands_to_table = TableProcessor.attach_table_illustration_bands_to_table
_levenshtein_bounded = TableProcessor._levenshtein_bounded
_is_broken_kerning_words = TableProcessor._is_broken_kerning_words
_normalize_pdf_crop_words_for_anchor = TableProcessor._normalize_pdf_crop_words_for_anchor
apply_pymupdf_orthographic_anchor = TableProcessor.apply_pymupdf_orthographic_anchor

__all__ = [
    "NativeLayerVerifier",
    "native_table_grid_from_page",
    "reconcile_table_with_native_grid",
    "restore_missing_native_edge_lines",
    "TableCell",
    "TableIR",
    "TableProcessor",
    "_SimpleHTMLTableParser",
    "TABLE_BAND_ROW_RE",
    "_NUMERIC_COL_HDR_RE",
    "_PURE_NUM_CELL_RE",
    "_SUBCOL_CODE_PAT",
    "_PHYS_UNIT_TBL_RE",
    "_prepend_normative_header_if_needed",
    "_pipe_cells",
    "fill_markdown_table_rowspans",
    "normalize_markdown_pipe_tables",
    "recover_flat_normative_table",
    "_parse_html_table_rows",
    "_should_left_pad_empty_corner_row0",
    "record_table_structure",
    "html_tables_to_markdown",
    "reconcile_table_top_caption",
    "_norm_kv_table_key",
    "_right_col_num_tokens",
    "_group_pdf_words_for_kv_table",
    "_analyze_native_kv_table_alignment",
    "detect_native_table_row_shift",
    "reconcile_native_table_row_alignment",
    "repair_table_subcolumn_shifts",
    "detect_table_subcolumn_shift",
    "_norm_exp_match_key",
    "restore_table_scientific_exponents",
    "attach_table_illustration_bands_to_table",
    "_levenshtein_bounded",
    "_is_broken_kerning_words",
    "_normalize_pdf_crop_words_for_anchor",
    "apply_pymupdf_orthographic_anchor",
]
