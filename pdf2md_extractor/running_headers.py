"""Titre courant repris comme titre en tête de page (CND ISO p9 : « ## 3.5 CONCLUSION » en haut de page,
puis « ### 3.4.2 … » et « ## 3.5 Conclusion » plus bas -> gate « inversion sections : 3.5 -> 3.4.2 »).

Règle prudente : le PREMIER bloc non vide de la page est un titre Markdown dont le texte normalisé (casse,
accents, ponctuation) revient comme titre plus bas sur la même page -> c'est l'en-tête courant : retiré.
Sans doublon sur la page, rien n'est touché (la voie crops gère les en-têtes courants à part).
"""
from __future__ import annotations

import re
import unicodedata

_H = re.compile(r"^\s*#{1,6}\s+(.+?)\s*#*\s*$")


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().casefold()
    return re.sub(r"[^0-9a-z]+", " ", s).strip()


def drop_running_header_heading(md: str) -> tuple[str, bool]:
    lines = (md or "").split("\n")
    first = next((i for i, ln in enumerate(lines) if ln.strip()), None)
    if first is None:
        return md, False
    m = _H.match(lines[first])
    if not m:
        return md, False
    key = _norm(m.group(1))
    if len(key) < 4:
        return md, False
    for ln in lines[first + 1:]:
        m2 = _H.match(ln)
        if m2 and _norm(m2.group(1)) == key:
            out = lines[:first] + lines[first + 1:]
            return re.sub(r"^\s*\n", "", "\n".join(out), count=1), True
    return md, False


__all__ = ["drop_running_header_heading"]
