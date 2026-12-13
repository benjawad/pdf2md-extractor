"""Hygiène Markdown indépendante de la couche texte.

Constat (fr-bench, échecs restants après recalage) : des préfixes Markdown insérés AU MILIEU d'un passage
cassent la correspondance exacte du texte. Le cas le plus fréquent vient du pipeline lui-même : les
légendes sont rendues en citation sur plusieurs lignes (`> **TABLE 4.4 – …**` ⏎ `> **données A et B…**`),
si bien que chaque saut de ligne de la légende insère « > ** » dans le texte. En Markdown, ces lignes
forment un seul paragraphe : les recoller ne change pas le rendu, mais rend le texte continu (RAG, tests).
"""
from __future__ import annotations

import re

_STRUCT_START = re.compile(r"^\s*(?:[-*+]\s|\d+[.)]\s|#{1,6}\s|\||<|```|\$\$)")


def unwrap_multiline_blockquotes(md: str) -> tuple[str, int]:
    """Recolle les lignes consécutives `> texte` d'une même citation en une seule ligne."""
    lines = md.split("\n")
    out: list[str] = []
    merged_groups = 0
    i = 0
    while i < len(lines):
        ln = lines[i]
        if not ln.startswith("> "):
            out.append(ln)
            i += 1
            continue
        group = [ln]
        j = i + 1
        while j < len(lines) and lines[j].startswith("> ") and lines[j][2:].strip():
            group.append(lines[j])
            j += 1
        contents = [g[2:].strip() for g in group]
        if len(group) > 1 and all(c and not _STRUCT_START.match(c) for c in contents):
            merged = contents[0]
            for c in contents[1:]:
                # « **a** » + « **b** » -> « **a b** » (un seul segment gras, sans « ** ** » parasite)
                if merged.endswith("**") and c.startswith("**"):
                    merged = merged[:-2].rstrip() + " " + c[2:].lstrip()
                else:
                    merged = merged.rstrip() + " " + c
            # Retire les espaces de fin de ligne Markdown (« ␣␣ ») devenus internes
            merged = re.sub(r"[ \t]{2,}", " ", merged)
            out.append("> " + merged)
            merged_groups += 1
        else:
            out.extend(group)
        i = j
    return "\n".join(out), merged_groups


__all__ = ["unwrap_multiline_blockquotes"]
