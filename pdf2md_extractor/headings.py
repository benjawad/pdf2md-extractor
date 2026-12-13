"""Corrections de titres numérotés guidées par la couche native.

Constat (diagnostic fr-bench, F3) : LightOnOCR convertit « 8.5. Le Client… » en « ## 8.5 Le Client » et perd
le point final de la numérotation (3 tests fr-bench perdus ; l'évaluateur garde les points). On rétablit
la numérotation exacte quand la couche native montre la même ligne avec une ponctuation différente.
"""
from __future__ import annotations

import re

from .text_layer import NativeTextLayer, norm_key

_MD_NUM_HEADING = re.compile(r"^(?P<hash>#{1,6}[ \t]+)(?:\*\*)?(?P<num>\d+(?:\.\d+)*)(?P<punct>[.)]?)(?P<sp>[ \t]+)(?P<rest>\S.*)$", re.M)
_NATIVE_NUM = re.compile(r"^(?P<num>\d+(?:\.\d+)*)(?P<punct>[.)]?)\s+(?P<rest>\S.*)$")


def _first_words(text: str, n: int = 3) -> tuple[str, ...]:
    words = [norm_key(w) for w in re.findall(r"[^\W_]+", text)]
    return tuple(w for w in words[:n])


def restore_heading_numbering(md: str, layer: NativeTextLayer) -> tuple[str, list[dict]]:
    """Rétablit « 8.5. » quand la sortie a « 8.5 » et que la couche native a « 8.5. » sur la même ligne."""
    native_lines: dict[tuple[str, tuple[str, ...]], str] = {}
    for b in layer.blocks:
        for ln in b.text.splitlines():
            m = _NATIVE_NUM.match(ln.strip())
            if m:
                key = (m.group("num"), _first_words(m.group("rest")))
                native_lines.setdefault(key, m.group("punct"))
    if not native_lines:
        return md, []

    edits: list[dict] = []

    def _fix(m: re.Match) -> str:
        key = (m.group("num"), _first_words(m.group("rest")))
        native_punct = native_lines.get(key)
        if native_punct is None or native_punct == m.group("punct"):
            return m.group(0)
        edits.append({"num": m.group("num"), "before": m.group("punct"), "after": native_punct})
        start = m.start("punct") - m.start(0)
        end = m.end("punct") - m.start(0)
        line = m.group(0)
        return line[:start] + native_punct + line[end:]

    out = _MD_NUM_HEADING.sub(_fix, md)
    return out, edits


__all__ = ["restore_heading_numbering"]
