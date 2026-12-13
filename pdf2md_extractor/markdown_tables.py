"""Réparation des tableaux Markdown « pipe » mal formés produits par la lecture pleine page.

Constat (CND difficile p12, 10/12/2026) : LightOn émet parfois des lignes `| a | b |` sans ligne de séparation
`| --- |`, ou un en-tête à une colonne au-dessus de lignes à deux colonnes. Les valeurs sont justes, mais ni
l'évaluateur ni un découpeur Markdown ne reconnaissent un tableau : la structure est perdue pour le RAG.
`pdf2md_extractor.components.tables.normalize_markdown_pipe_tables` ne traite pas ce cas (il suppose la séparation).

Seuls les blocs mal formés sont convertis en HTML (même forme que les autres tableaux de la sortie) ; un
tableau pipe bien formé n'est jamais touché. `<th>` seulement si le bloc avait une ligne de séparation.
"""
from __future__ import annotations

import html
import re

_SEP_CELL = re.compile(r"^:?-{3,}:?$")


def _cells(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    # ne pas couper sur un `|` à l'intérieur d'une formule $…$
    out, buf, in_math = [], [], False
    for ch in s:
        if ch == "$":
            in_math = not in_math
        if ch == "|" and not in_math:
            out.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    out.append("".join(buf).strip())
    return out


def _is_sep(cells: list[str]) -> bool:
    return bool(cells) and all(_SEP_CELL.match(c) for c in cells if c) and any(cells)


def _to_html(rows: list[list[str]], header: bool) -> str:
    n = max(len(r) for r in rows)
    parts = ["<table>"]
    for i, r in enumerate(rows):
        r = r + [""] * (n - len(r))
        tag = "th" if (header and i == 0) else "td"
        parts.append("<tr>" + "".join(f"<{tag}>{html.escape(c, quote=False)}</{tag}>" for c in r) + "</tr>")
    parts.append("</table>")
    return "".join(parts)


def repair_pipe_tables(md: str) -> tuple[str, int]:
    """Renvoie (Markdown, nombre de tableaux réparés)."""
    lines = (md or "").split("\n")
    out: list[str] = []
    i, fixed, in_code = 0, 0, False
    while i < len(lines):
        ln = lines[i]
        if ln.lstrip().startswith("```"):
            in_code = not in_code
        if in_code or not ln.lstrip().startswith("|"):
            out.append(ln)
            i += 1
            continue
        j = i
        while j < len(lines) and lines[j].lstrip().startswith("|"):
            j += 1
        block = [_cells(x) for x in lines[i:j]]
        seps = [k for k, c in enumerate(block) if _is_sep(c)]
        rows = [c for k, c in enumerate(block) if k not in seps]
        widths = {len(r) for r in rows}
        well_formed = bool(seps) and seps[0] == 1 and len(widths) == 1
        if len(rows) >= 2 and max(widths) >= 2 and not well_formed:
            out.append(_to_html(rows, header=bool(seps) and seps[0] == 1))
            fixed += 1
        else:
            out.extend(lines[i:j])
        i = j
    return "\n".join(out), fixed


__all__ = ["repair_pipe_tables"]
