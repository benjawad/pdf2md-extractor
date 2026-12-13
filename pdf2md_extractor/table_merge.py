"""Fusion des tableaux : lecture pleine page + lecture sur crop (voie tableaux).

Constat mesuré (fr-bench, 10/12/2026) : la lecture pleine page seule perd sur les tableaux longs (long_table 73,9
contre 79,9 pour la lecture sur crop, long_table2 73,7 contre 77,2). Les tests perdus viennent de la lecture pleine page : colonnes perdues
(32 tests), format pandas `class="dataframe"` avec un en-tête inventé (16), lignes manquantes (14), tableau
absent (9). La voie tableaux relit chaque tableau recadré (région Docling, 300 DPI, mode grounding) puis le
post-traitait (`pdf2md_extractor.components.tables`).

Ce module ne lit rien : il reçoit les deux lectures d'un même tableau et décide laquelle garder.
- appariement : chaque tableau lu sur crop est rattaché au tableau pleine page qui partage le plus de mots ;
- tableau absent de la pleine page (sorti en texte) : la plage de lignes qui reprend ses mots est remplacée ;
- arbitrage : la lecture crop l'emporte, sauf si elle est dégénérée face à la pleine page (moins de lignes ou
  de colonnes utiles, mots du tableau nettement moins couverts). Sur PDF numérique, les mots de la couche
  native dans la bbox départagent les deux lectures.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

TABLE_HTML_RE = re.compile(r"<table\b.*?</table>", re.S | re.I)
_TAG_RE = re.compile(r"<[^>]+>")
_ROW_RE = re.compile(r"<tr\b.*?</tr>", re.S | re.I)
_CELL_RE = re.compile(r"<t([dh])\b([^>]*)>(.*?)</t[dh]>", re.S | re.I)
_SPAN_RE = re.compile(r"colspan\s*=\s*[\"']?(\d+)", re.I)
_SEP_LINE_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")
_WORD_RE = re.compile(r"[0-9A-Za-zÀ-ÖØ-öø-ÿŒœ]+")


def tokens(text: str) -> Counter:
    return Counter(w.lower() for w in _WORD_RE.findall(_TAG_RE.sub(" ", text or "").replace("**", " ")))


@dataclass
class TableSpan:
    start: int
    end: int
    kind: str  # "html" | "pipe" | "text"
    text: str

    @property
    def tok(self) -> Counter:
        return tokens(self.text)


def find_table_spans(md: str) -> list[TableSpan]:
    """Tableaux HTML et tableaux pipe d'un Markdown, dans l'ordre (positions en caractères)."""
    spans = [TableSpan(m.start(), m.end(), "html", m.group(0)) for m in TABLE_HTML_RE.finditer(md or "")]
    taken = [(s.start, s.end) for s in spans]
    pos, lines = 0, (md or "").split("\n")
    i = 0
    offsets = []
    for ln in lines:
        offsets.append(pos)
        pos += len(ln) + 1
    while i < len(lines):
        if lines[i].lstrip().startswith("|"):
            j = i
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                j += 1
            block = lines[i:j]
            if j - i >= 2 and any(_SEP_LINE_RE.match(b) for b in block[:3]):
                s, e = offsets[i], offsets[j - 1] + len(lines[j - 1])
                if not any(a <= s < b for a, b in taken):
                    spans.append(TableSpan(s, e, "pipe", md[s:e]))
            i = j
        else:
            i += 1
    return sorted(spans, key=lambda s: s.start)


def html_shape(html: str) -> tuple[int, int, int]:
    """(lignes, colonnes max en tenant compte des colspan, cellules non vides)."""
    rows = _ROW_RE.findall(html or "")
    ncols, filled = 0, 0
    for r in rows:
        w = 0
        for _kind, attrs, inner in _CELL_RE.findall(r):
            m = _SPAN_RE.search(attrs)
            w += int(m.group(1)) if m else 1
            if _TAG_RE.sub("", inner).strip():
                filled += 1
        ncols = max(ncols, w)
    return len(rows), ncols, filled


def pipe_shape(md: str) -> tuple[int, int, int]:
    rows = [ln for ln in (md or "").split("\n") if ln.strip().startswith("|") and not _SEP_LINE_RE.match(ln)]
    cells = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in rows]
    return len(cells), max((len(c) for c in cells), default=0), sum(1 for r in cells for c in r if c)


def shape(text: str) -> tuple[int, int, int]:
    return html_shape(text) if "<table" in (text or "").lower() else pipe_shape(text)


def overlap(a: Counter, b: Counter) -> int:
    return sum((a & b).values())


def coverage(cand: Counter, ref: Counter) -> float:
    return overlap(cand, ref) / max(1, sum(ref.values()))


@dataclass
class TableDecision:
    index: int
    use: str  # "crop" | "fullpage" | "inserted" | "skipped"
    reason: str
    crop_shape: tuple[int, int, int] = (0, 0, 0)
    full_shape: tuple[int, int, int] | None = None
    scores: dict = field(default_factory=dict)


def _degenerate(crop: str, full: str, ref: Counter | None) -> str | None:
    """Raison de garder la pleine page plutôt que le crop, ou None."""
    cr, cc, cf = shape(crop)
    fr, fc, ff = shape(full)
    if cr < 2 or cc < 2:
        return "crop sans grille"
    if cf < 0.6 * ff:
        return f"crop moins rempli ({cf} cellules contre {ff})"
    if ref is not None and sum(ref.values()) >= 8:
        c_cov, f_cov = coverage(tokens(crop), ref), coverage(tokens(full), ref)
        if c_cov + 0.05 < f_cov:
            return f"couche native mieux couverte par la pleine page ({f_cov:.2f} contre {c_cov:.2f})"
    return None


def _text_window(md: str, target: Counter, *, min_cover: float = 0.5, min_purity: float = 0.6) -> tuple[int, int] | None:
    """Plage de lignes (hors tableaux) qui reprend les mots d'un tableau sorti en texte par la pleine page."""
    lines = md.split("\n")
    offs, pos = [], 0
    for ln in lines:
        offs.append(pos)
        pos += len(ln) + 1
    line_tok = [tokens(ln) for ln in lines]
    total = max(1, sum(target.values()))
    best = None
    for i in range(len(lines)):
        if not line_tok[i] or overlap(line_tok[i], target) / max(1, sum(line_tok[i].values())) < min_purity:
            continue
        acc = Counter()
        for j in range(i, len(lines)):
            lt = line_tok[j]
            if lt and overlap(lt, target) / max(1, sum(lt.values())) < min_purity:
                break
            acc += lt
            cov = overlap(acc, target) / total
            if cov >= min_cover and (best is None or cov > best[2]):
                best = (i, j, cov)
    if best is None:
        return None
    i, j, _ = best
    return offs[i], offs[j] + len(lines[j])


def merge_page_tables(
    md: str,
    crop_tables: list[dict],
    *,
    ref_words_by_table: list[Counter | None] | None = None,
    policy: str = "verified",
    min_match: float = 0.35,
    insert_missing: bool = True,
) -> tuple[str, list[TableDecision]]:
    """
    `crop_tables` : [{"html": tableau lu sur crop (HTML canonique ou Markdown), "bbox": (x0, y0, x1, y1)}],
    dans l'ordre de lecture. `ref_words_by_table` : mots de la couche native dans chaque bbox (PDF numérique)
    ou None. `policy` : "verified" (crop sauf dégénérescence), "crop" (toujours le crop), "fullpage" (jamais).
    """
    if not crop_tables or policy == "fullpage":
        return md, []
    spans = find_table_spans(md)
    used: set[int] = set()
    edits: list[tuple[int, int, str]] = []
    decisions: list[TableDecision] = []
    for ti, ct in enumerate(crop_tables):
        crop = ct.get("html") or ""
        ctok = tokens(crop)
        ref = (ref_words_by_table or [None] * len(crop_tables))[ti]
        if sum(ctok.values()) < 4:
            decisions.append(TableDecision(ti, "skipped", "crop vide", shape(crop)))
            continue
        best, best_sc = None, 0.0
        for si, sp in enumerate(spans):
            if si in used:
                continue
            st = sp.tok
            sc = overlap(ctok, st) / max(1, min(sum(ctok.values()), sum(st.values())))
            if sc > best_sc:
                best, best_sc = si, sc
        if best is not None and best_sc >= min_match:
            sp = spans[best]
            used.add(best)
            why = None if policy == "crop" else _degenerate(crop, sp.text, ref)
            if why:
                decisions.append(TableDecision(ti, "fullpage", why, shape(crop), shape(sp.text), {"match": round(best_sc, 2)}))
                continue
            edits.append((sp.start, sp.end, crop))
            decisions.append(TableDecision(ti, "crop", "lecture crop retenue", shape(crop), shape(sp.text), {"match": round(best_sc, 2)}))
            continue
        if not insert_missing:
            decisions.append(TableDecision(ti, "skipped", "aucun tableau pleine page apparié", shape(crop)))
            continue
        win = _text_window(md, ctok)
        if win and not any(a < win[1] and win[0] < b for a, b, _ in edits) and not any(sp.start < win[1] and win[0] < sp.end for sp in spans):
            edits.append((win[0], win[1], crop))
            decisions.append(TableDecision(ti, "inserted", "tableau sorti en texte par la pleine page : remplacé", shape(crop)))
        else:
            decisions.append(TableDecision(ti, "skipped", "ni tableau ni texte correspondant dans la pleine page", shape(crop)))
    # Fragments : la pleine page coupe parfois un tableau en deux (ex. « Dimensions / Density » puis la grille
    # des C_ij). Le crop les réunit ; un autre tableau ou bloc pipe dont presque tous les mots sont dans un crop
    # retenu est un morceau du même tableau -> retiré (sinon doublon dans le texte indexé).
    kept_crops = [tokens(rep) for _s, _e, rep in edits]
    if kept_crops:
        for blk_s, blk_e, blk_text in _pipe_or_table_blocks(md):
            if any(a < blk_e and blk_s < b for a, b, _ in edits):
                continue
            bt = tokens(blk_text)
            n = sum(bt.values())
            if n >= 4 and any(overlap(bt, ct) / n >= 0.9 for ct in kept_crops):
                edits.append((blk_s, blk_e, ""))
                decisions.append(TableDecision(-1, "fragment_removed", "morceau d'un tableau déjà repris par le crop", shape(blk_text)))
    for s, e, rep in sorted(edits, reverse=True):
        md = md[:s] + rep + md[e:]
    return re.sub(r"\n{3,}", "\n\n", md), decisions


def _pipe_or_table_blocks(md: str) -> list[tuple[int, int, str]]:
    """Tableaux HTML et blocs de lignes commençant par `|` (bien formés ou non)."""
    out = [(m.start(), m.end(), m.group(0)) for m in TABLE_HTML_RE.finditer(md)]
    pos = 0
    start = None
    lines = md.split("\n")
    offs = []
    for ln in lines:
        offs.append(pos)
        pos += len(ln) + 1
    for i, ln in enumerate(lines + [""]):
        is_pipe = i < len(lines) and ln.lstrip().startswith("|")
        if is_pipe and start is None:
            start = i
        elif not is_pipe and start is not None:
            s, e = offs[start], offs[i - 1] + len(lines[i - 1])
            if not any(a <= s < b for a, b, _ in out):
                out.append((s, e, md[s:e]))
            start = None
    return out


__all__ = [
    "TABLE_HTML_RE", "TableSpan", "TableDecision", "find_table_spans", "tokens", "shape",
    "coverage", "merge_page_tables",
]
