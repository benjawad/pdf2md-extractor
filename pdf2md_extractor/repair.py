"""Relecture ciblée des pages tronquées ou en boucle (même idée que `zoom_reread` et la relance
anti-boucle `rep_pen` des lectures sur crop).

Constat : la lecture pleine page seule signale les troncatures (10 pages fr-bench à 8 192 jetons) sans les
réparer, et le builder bloque sur une boucle de répétition (CND ISO p11). Sur crop, ces cas se relisent :
zoom sur la zone tronquée, relance avec pénalité de répétition. En pleine page, l'équivalent est de relire la page en 2 bandes
horizontales (moitié moins de texte par sortie, glyphes plus grands), avec une pénalité de répétition légère,
puis de garder la meilleure des deux lectures : sans boucle, non tronquée, puis la plus complète.
"""
from __future__ import annotations

import math


_TAG = None


def fullpage_loop(text: str, *, tail_tokens: int = 600, min_span: int = 120, max_period: int = 40) -> bool:
    """
    Boucle de génération en pleine page : la fin de la sortie (balises retirées) répète une même séquence de mots
    sur au moins `min_span` mots (période 1 à `max_period`). `pdf2md_extractor.components.has_loop` (conçu pour des crops en
    Markdown pipe) signale 159 pages sur 721 à cause des lignes `<td></td>` du HTML indenté : inutilisable ici.
    """
    import re

    global _TAG
    if _TAG is None:
        _TAG = re.compile(r"<[^>]+>")
    toks = re.findall(r"\S+", _TAG.sub(" ", text or ""))[-tail_tokens:]
    n = len(toks)
    if n < min_span:
        return False
    for p in range(1, max_period + 1):
        run = 0
        for i in range(n - 1, p - 1, -1):
            if toks[i] == toks[i - p]:
                run += 1
                if run >= min_span:
                    return True
            else:
                break
    return False


def reread_reason(rec: dict | None) -> str | None:
    """'truncation' | 'loop' | None pour une sortie pleine page (`rec` = résultat LightOnReader)."""
    if not rec or rec.get("error"):
        return None
    if "length" in (rec.get("finish_reasons") or []):
        return "truncation"
    if fullpage_loop(rec.get("text") or ""):
        return "loop"
    return None


def band_plan(plan: dict, page_w: float, page_h: float, *, n_bands: int = 2, overlap_pt: float = 18.0,
              max_pixels: int = 5_000_000, repetition_penalty: float = 1.05) -> dict:
    """Plan de relecture : `n_bands` bandes horizontales recouvrantes, chacune au plafond de pixels."""
    band_h = page_h / n_bands
    s = min(400 / 72, math.sqrt(max_pixels / max(1.0, page_w * (band_h + overlap_pt))))
    tiles = []
    for i in range(n_bands):
        y0 = max(0.0, i * band_h - (overlap_pt if i else 0.0))
        y1 = min(page_h, (i + 1) * band_h + (overlap_pt if i < n_bands - 1 else 0.0))
        tiles.append({"x0": 0.0, "y0": y0, "x1": page_w, "y1": y1, "index": i})
    out = {k: v for k, v in plan.items() if k not in ("render", "render_dpi", "split_tiles")}
    out.update({"strategy": "tiled", "repetition_penalty": repetition_penalty,
                "tiles": {"mode": "rows", "scale_px_per_pt": s, "tiles": tiles, "reason": "relecture (troncature / boucle)"}})
    return out


def choose(orig: dict, redo: dict | None) -> tuple[dict, str]:
    """Meilleure lecture : sans boucle, puis non tronquée, puis la plus longue. Renvoie (résultat, raison)."""
    if not redo or redo.get("error") or not (redo.get("text") or "").strip():
        return orig, "relecture vide : lecture d'origine conservée"
    before, after = reread_reason(orig), reread_reason(redo)
    # On ne bascule que si la relecture CORRIGE le défaut (jamais sur la seule longueur)
    if before and after is None:
        return {**redo, "reread": True}, f"relecture en bandes retenue ({before} corrigée)"
    if before == "loop" and after == "truncation":
        return {**redo, "reread": True}, "relecture en bandes retenue (boucle remplacée par une sortie tronquée mais lisible)"
    return orig, f"lecture d'origine conservée (relecture : {after or 'sans gain'})"


__all__ = ["reread_reason", "band_plan", "choose"]
