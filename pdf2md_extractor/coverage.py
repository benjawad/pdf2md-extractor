"""Rattrapage CPU des blocs natifs omis par la sortie VLM (sans relecture GPU).

Constat (diagnostic fr-bench) : en pleine page, LightOnOCR saute des régions entières : encadrés,
colonnes latérales, légendes photo, mentions légales. Les relire en crop sur GPU fait gagner 8 tests nets sur l'échantillon
(rattrapage pleine page). Sur une page native dont la couche texte est fiable,
ce texte existe déjà : on peut le réinsérer directement, sans appel VLM, à sa place de lecture.

Garde-fous repris du rattrapage sur crop, qui ont été mesurés :
- couverture de trigrammes < seuil (le bloc est vraiment absent, pas seulement reformulé) ;
- au plus 80 % de ses mots déjà présents ailleurs (sinon doublon probable) ;
- pas d'insertion à l'intérieur d'un tableau ni au milieu d'une phrase coupée par un saut de colonne ;
- couche visible uniquement (une couche OCR invisible n'est pas insérée).
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from .anchoring import markdown_tokens
from .text_layer import WORD_RE, NativeBlock, NativeTextLayer, alnum_key

_TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$")
_SENT_END = re.compile(r"[.!?:;»\"')\]]\s*$")
_HTML_TAG = re.compile(r"<[^<>]{1,400}>")
_MATH_CHARS = set("=+−×÷≈≤≥∑∏∫∆∇∂√∞|^_<>{}∈∀∃→←↔±·") | {chr(c) for c in range(0x391, 0x3CA)}


def _keys(text: str) -> list[str]:
    out = []
    for m in WORD_RE.finditer(text or ""):
        k = alnum_key(m.group(0))
        if k:
            out.append(k)
    return out


def _presence_keys(md: str) -> list[str]:
    """Clés de TOUT le texte présent (y compris LaTeX, code, cellules HTML) pour juger de la présence."""
    return _keys(_HTML_TAG.sub(" ", md or ""))


def _looks_like_math(text: str, keys: list[str]) -> bool:
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return False
    sym = sum(1 for c in chars if c in _MATH_CHARS) / len(chars)
    single = sum(1 for k in keys if len(k) == 1) / max(1, len(keys))
    return sym > 0.08 or single > 0.35


def _looks_like_label_row(b: NativeBlock) -> bool:
    """
    Étiquettes d'axe / de schéma : mots très espacés sur la ligne (écart médian > 1,5 × hauteur),
    ou colonne de libellés courts (>= 3 lignes de <= 2 mots, sans ponctuation de phrase).
    """
    lines: dict[int, list] = {}
    for w in b.words:
        lines.setdefault(w.line_no, []).append(w)
    if len(lines) >= 3 and all(len(ws) <= 2 for ws in lines.values()) and not re.search(r"[.;:!?]", b.text):
        return True
    spread = 0
    total = 0
    for ws in lines.values():
        if len(ws) < 3:
            continue
        ws = sorted(ws, key=lambda w: w.x0)
        gaps = sorted(max(0.0, ws[i + 1].x0 - ws[i].x1) for i in range(len(ws) - 1))
        heights = sorted(w.y1 - w.y0 for w in ws)
        h = max(1.0, heights[len(heights) // 2])
        total += 1
        if gaps[len(gaps) // 2] > 1.5 * h:
            spread += 1
    return total > 0 and spread / total >= 0.5


# Caractères attendus dans un texte français/anglais (lettres latines, chiffres, ponctuation usuelle).
_LATIN_OK = re.compile(r"[A-Za-z0-9\s.,;:!?'\"’‘“”«»()\[\]{}/\\%&@#*+=<>°€$£§%~|_\-–—…•·àâäçéèêëîïôöùûüÿœæÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŸŒÆ²³µ]")
_OCR_MIXED_CASE = re.compile(r"[a-zà-ÿ][A-Z][a-zà-ÿ]")


def _broken_font(text: str) -> bool:
    """Police à ToUnicode cassé (« Quanঞ té », « ÂÁò85 ») ou ligature « ti » lue « U » (« acUon »)."""
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return False
    ok = sum(1 for c in chars if _LATIN_OK.match(c)) / len(chars)
    return ok < 0.97 or bool(_OCR_MIXED_CASE.search(text))


def _trigrams(keys: list[str]) -> list[tuple[str, str, str]]:
    return list(zip(keys, keys[1:], keys[2:]))


@dataclass
class RescueResult:
    text: str
    applied: bool
    inserted: list[dict] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)
    reason: str = ""

    def trace(self) -> dict:
        return {
            "action": "native_coverage_rescue",
            "applied": self.applied,
            "reason": self.reason,
            "inserted": self.inserted[:50],
            "rejected": self.rejected[:50],
        }


class NativeCoverageRescue:
    """Réinsère les blocs de la couche native absents de la sortie Markdown."""

    def __init__(
        self,
        *,
        max_coverage: float = 0.30,
        min_block_words: int = 6,
        max_blocks: int = 12,
        dedup_max_present: float = 0.80,
        min_alpha_ratio: float = 0.50,
        skip_margins: bool = True,
        margin_frac: float = 0.06,
        margin_max_words: int = 15,
    ) -> None:
        self.max_coverage = max_coverage
        self.min_block_words = min_block_words
        self.max_blocks = max_blocks
        self.dedup_max_present = dedup_max_present
        self.min_alpha_ratio = min_alpha_ratio
        self.skip_margins = skip_margins
        self.margin_frac = margin_frac
        self.margin_max_words = margin_max_words

    def rescue(self, md: str, layer: NativeTextLayer, *, check_reliability: bool = True) -> RescueResult:
        if not layer.blocks:
            return RescueResult(md, False, reason="couche native vide")
        if check_reliability:
            rel = layer.reliability(md)
            if not rel.usable_for_rescue:
                return RescueResult(md, False, reason="; ".join(rel.reasons) or "couche non fiable pour insertion")

        toks = markdown_tokens(md)
        md_keys = [alnum_key(t.text) for t in toks]
        # Présence : tout le texte (LaTeX, code, cellules HTML compris) — une formule transcrite en LaTeX
        # ou une cellule de tableau n'est pas « manquante ».
        all_keys = _presence_keys(md)
        md_keys_counter = Counter(k for k in all_keys if k)
        all_tris = set(_trigrams(all_keys))
        # Position (fin de jeton) de chaque trigramme hors zones protégées, pour situer les blocs couverts
        tri_pos: dict[tuple[str, str, str], int] = {}
        for i in range(len(toks) - 2):
            tri = (md_keys[i], md_keys[i + 1], md_keys[i + 2])
            tri_pos.setdefault(tri, toks[i + 2].end)

        block_info: list[dict] = []
        for b in layer.blocks:
            keys = _keys(b.text)
            tris = _trigrams(keys)
            n_cov = sum(1 for t in tris if t in all_tris)
            anchors = [tri_pos[t] for t in tris if t in tri_pos]
            cov = (n_cov / len(tris)) if tris else (1.0 if all(k in md_keys_counter for k in keys) else 0.0)
            block_info.append({"block": b, "keys": keys, "coverage": cov, "anchor_end": max(anchors) if anchors else None})

        inserts: list[tuple[int, str, dict]] = []
        rejected: list[dict] = []
        for idx, info in enumerate(block_info):
            b: NativeBlock = info["block"]
            keys = info["keys"]
            if info["coverage"] >= self.max_coverage:
                continue
            preview = b.text[:80].replace("\n", " ")
            if len(keys) < self.min_block_words:
                continue
            # Ordre des filtres : du plus informatif (signal QA) au plus générique.
            numeric = sum(1 for k in keys if any(c.isdigit() for c in k)) / max(1, len(keys))
            if numeric > 0.30:
                # Lignes de tableau absentes : à signaler au QA (relecture du tableau), pas à coller en prose.
                rejected.append({"text": preview, "why": f"ligne de tableau probable ({numeric:.0%} de nombres)", "qa_flag": "table_rows_missing"})
                continue
            if _looks_like_math(b.text, keys):
                rejected.append({"text": preview, "why": "formule (transcrite en LaTeX par le VLM)"})
                continue
            if _looks_like_label_row(b):
                rejected.append({"text": preview, "why": "étiquettes de figure / axe"})
                continue
            if _broken_font(b.text):
                rejected.append({"text": preview, "why": "police à encodage cassé"})
                continue
            alpha = sum(1 for k in keys if any(c.isalpha() for c in k)) / max(1, len(keys))
            if alpha < self.min_alpha_ratio:
                rejected.append({"text": preview, "why": f"peu alphabétique ({alpha:.2f})"})
                continue
            # Couche polluée (CND p14 : « ! C. qle Qu ! D. qle Qu ») : majorité de fragments de 1–2 caractères.
            # Une vraie légende courte garde >= 50 % de mots de 3+ lettres (« Saints et saintes à Guillos (33) »).
            long_share = sum(1 for k in keys if len(k) >= 3) / max(1, len(keys))
            if long_share < 0.5:
                rejected.append({"text": preview, "why": f"fragments trop courts ({long_share:.0%} de mots >= 3 lettres)"})
                continue
            long_keys = [k for k in keys if len(k) >= 3]
            present = (sum(1 for k in long_keys if md_keys_counter.get(k)) / len(long_keys)) if long_keys else 1.0
            if present > self.dedup_max_present:
                rejected.append({"text": preview, "why": f"mots déjà présents ({present:.0%})"})
                continue
            if self.skip_margins and self._in_margin(b, layer) and len(keys) <= self.margin_max_words:
                rejected.append({"text": preview, "why": "en-tête / pied de page"})
                continue
            pos = self._insertion_point(md, block_info, idx)
            para = " ".join(ln.strip() for ln in b.text.splitlines() if ln.strip())
            inserts.append((pos, para, {"text": preview, "coverage": round(info["coverage"], 2), "words": len(keys)}))
            if len(inserts) >= self.max_blocks:
                break

        if not inserts:
            return RescueResult(md, False, rejected=rejected, reason="aucun bloc manquant retenu")
        return RescueResult(self._apply(md, inserts), True, inserted=[m for _, _, m in inserts], rejected=rejected, reason="ok")

    def insert_selected(self, md: str, layer: NativeTextLayer, select, text_for=None) -> RescueResult:
        """
        Insertion pilotée par une gate QA (ex. norme citée dans la couche native mais absente de la sortie) :
        les blocs natifs choisis par `select(bloc, couverture)` sont insérés à leur place de lecture (même calcul de
        position que `rescue`), sans les filtres génériques ; `text_for(bloc)` choisit le texte à insérer.
        """
        if not layer.blocks:
            return RescueResult(md, False, reason="couche native vide")
        all_keys = _presence_keys(md)
        all_tris = set(_trigrams(all_keys))
        md_counter = Counter(k for k in all_keys if k)
        toks = markdown_tokens(md)
        md_keys = [alnum_key(t.text) for t in toks]
        tri_pos: dict[tuple[str, str, str], int] = {}
        for i in range(len(toks) - 2):
            tri_pos.setdefault((md_keys[i], md_keys[i + 1], md_keys[i + 2]), toks[i + 2].end)
        block_info = []
        for b in layer.blocks:
            keys = _keys(b.text)
            tris = _trigrams(keys)
            cov = (sum(1 for t in tris if t in all_tris) / len(tris)) if tris else (1.0 if all(k in md_counter for k in keys) else 0.0)
            anchors = [tri_pos[t] for t in tris if t in tri_pos]
            block_info.append({"block": b, "keys": keys, "coverage": cov, "anchor_end": max(anchors) if anchors else None})
        inserts = []
        for idx, info in enumerate(block_info):
            b = info["block"]
            if not select(b, info["coverage"]):
                continue
            para = text_for(b) if text_for else " ".join(ln.strip() for ln in b.text.splitlines() if ln.strip())
            if para.strip():
                inserts.append((self._insertion_point(md, block_info, idx), para.strip(), {"text": para[:80], "coverage": round(info["coverage"], 2)}))
            if len(inserts) >= self.max_blocks:
                break
        if not inserts:
            return RescueResult(md, False, reason="aucun bloc sélectionné")
        return RescueResult(self._apply(md, inserts), True, inserted=[m for _, _, m in inserts], reason="ok")

    @staticmethod
    def _apply(md: str, inserts: list[tuple[int, str, dict]]) -> str:
        out = md
        for pos, para, _meta in sorted(inserts, key=lambda x: x[0], reverse=True):
            before, after = out[:pos], out[pos:]
            sep_before = "" if before.endswith("\n\n") or not before else ("\n" if before.endswith("\n") else "\n\n")
            sep_after = "" if after.startswith("\n\n") or not after else ("\n" if after.startswith("\n") else "\n\n")
            out = before + sep_before + para + sep_after + after
        return out

    # ------------------------------------------------------------------ internes
    def _in_margin(self, b: NativeBlock, layer: NativeTextLayer) -> bool:
        h = max(1.0, layer.page_height)
        return b.bbox[3] <= self.margin_frac * h or b.bbox[1] >= (1.0 - self.margin_frac) * h

    def _insertion_point(self, md: str, block_info: list[dict], idx: int) -> int:
        """Après le paragraphe du bloc couvert précédent ; sinon avant celui du suivant ; sinon en fin."""
        for j in range(idx - 1, -1, -1):
            end = block_info[j]["anchor_end"]
            if end is not None and block_info[j]["coverage"] >= self.max_coverage:
                return self._safe_paragraph_end(md, end)
        for j in range(idx + 1, len(block_info)):
            end = block_info[j]["anchor_end"]
            if end is not None and block_info[j]["coverage"] >= self.max_coverage:
                start = md.rfind("\n\n", 0, end)
                return 0 if start < 0 else start + 2
        return len(md)

    @staticmethod
    def _safe_paragraph_end(md: str, pos: int) -> int:
        """Fin du paragraphe contenant `pos`, hors tableau, sans couper une phrase poursuivie plus bas."""
        n = len(md)
        # Sortir d'un tableau HTML englobant
        open_t = md.rfind("<table", 0, pos)
        close_t = md.rfind("</table>", 0, pos)
        if open_t > close_t:
            end_t = md.find("</table>", pos)
            pos = n if end_t < 0 else end_t + len("</table>")
        nxt = md.find("\n\n", pos)
        end = n if nxt < 0 else nxt
        # Sortir d'un tableau pipe
        while True:
            line_start = md.rfind("\n", 0, end) + 1
            if _TABLE_LINE.match(md[line_start:end] or "") and end < n:
                nxt = md.find("\n\n", end + 2)
                end = n if nxt < 0 else nxt
                continue
            break
        # Phrase coupée par un saut de colonne : « … de mon point de vue, ⏎⏎ le plus grand succès … »
        for _ in range(3):
            if end >= n:
                break
            prev_par = md[:end].rstrip()
            rest = md[end:].lstrip("\n")
            if prev_par and not _SENT_END.search(prev_par) and rest[:1].islower():
                nxt = md.find("\n\n", end + 2)
                end = n if nxt < 0 else nxt
                continue
            break
        return end


__all__ = ["NativeCoverageRescue", "RescueResult"]
