"""Numéros d'équation restaurés depuis la couche native (PDF d'origine numérique).

Constat mesuré (CND, 10/12/2026) : LightOn perd les numéros d'équation alignés à droite. Sur 22 numéros
distinctifs : pleine page 4, LightOn brut 4, lecture sur crop 9 (grâce à `repair_equation_crop`, qui les restaure crop par crop
depuis l'ancre PDF). En pleine page il n'y a pas de bbox par équation : on apparie donc, dans l'ordre de
lecture, les équations display (`$$ … $$`) de la sortie avec les numéros isolés à droite de la couche native,
et seulement quand l'appariement est sans ambiguïté (mêmes effectifs). Format : `\\tag{n}`.
"""
from __future__ import annotations

import re

# Même motif que pdf2md_extractor.components.cleaning.repair_equation_crop
EQ_NUM_RE = re.compile(r"^\(([IVX]{1,5}[.-]\d+[a-z]?|\d+\.\d+[a-z]?|A\d+[.-]\d+[a-z]?|\d+[a-z]?)\)$")
DISPLAY_RE = re.compile(r"\$\$(.+?)\$\$", re.S)


def native_equation_numbers(page, *, min_gap: float = 25.0) -> list[str]:
    """
    Numéros « (n) », « (5.3) », « (III.2) » qui terminent une ligne native en étant séparés du reste de la ligne
    par un grand blanc (ou seuls sur leur ligne, hors marge gauche). Ordre de lecture : colonne, puis hauteur.
    Une citation « (1) » collée au texte n'est pas retenue (écart normal entre mots).
    """
    words = page.get_text("words") or []
    if not words:
        return []
    pw = page.rect.width
    lines: dict[tuple[int, int], list] = {}
    for w in words:
        lines.setdefault((w[5], w[6]), []).append(w)  # (bloc, ligne) PyMuPDF
    found = []
    for ws in lines.values():
        ws = sorted(ws, key=lambda w: w[0])
        if not ws[-1][4].endswith(")"):
            continue
        acc, k = "", len(ws)
        while k > 0 and len(acc) < 12:  # le numéro peut être découpé : « ( 5.3 ) »
            k -= 1
            acc = ws[k][4] + acc
            if acc.startswith("("):
                break
        m = EQ_NUM_RE.match(acc)
        if not m:
            continue
        tag, others = ws[k:], ws[:k]
        if others:
            if tag[0][0] - others[-1][2] < min_gap:
                continue
        elif tag[0][0] < 0.3 * pw:
            continue  # « (1) » seul en marge gauche : puce de liste, pas un numéro d'équation
        col = 0 if (tag[0][0] + tag[-1][2]) / 2 < pw / 2 else 1
        found.append((col, tag[0][1], m.group(1)))
    found.sort()
    return [t[2] for t in found]


_QUAD_RUN = re.compile(r"(?:\\q?quad\b\s*){2,}")


def normalize_spacing_runs(md: str) -> tuple[str, int]:
    r"""`\quad \quad \quad` -> `\qquad` : même rendu, mais la gate « boucle d'espacement »
    ne se déclenche plus à tort (CND ISO p11 : QUARANTINE sur une équation correcte)."""
    return _QUAD_RUN.subn(lambda _m: "\\qquad ", md or "")


def restore_equation_numbers(md: str, page) -> tuple[str, int]:
    """Ajoute `\\tag{n}` aux équations display sans numéro, si l'appariement est univoque."""
    if "$$" not in (md or ""):
        return md, 0
    nums = native_equation_numbers(page)
    if not nums:
        return md, 0
    todo = [n for n in nums if f"\\tag{{{n}}}" not in md and f"({n})" not in md]
    free = [b for b in DISPLAY_RE.finditer(md) if "\\tag" not in b.group(1)]
    if not todo or len(free) != len(todo):  # univoque seulement
        return md, 0
    out, last = [], 0
    for b, num in zip(free, todo):
        inner = b.group(1)
        out.append(md[last:b.start()])
        if "\n" in inner:
            out.append(f"$${inner.rstrip()} \\tag{{{num}}}\n$$")
        else:
            out.append(f"$${inner.rstrip()} \\tag{{{num}}}$$")
        last = b.end()
    out.append(md[last:])
    return "".join(out), len(todo)


__all__ = ["EQ_NUM_RE", "native_equation_numbers", "restore_equation_numbers", "normalize_spacing_runs"]
