"""Recalage orthographique pleine page d'une sortie VLM sur la couche texte native.

Problème mesuré (diagnostic fr-bench, F3) : la plus grosse classe d'échecs `tiny_text` est le quasi-match
de 1 à 3 caractères (« pré[v] charges », `permit`/`perme`, `GPIP`/`GPIPI`, « chemin-ements »). Le test
fr-bench exige `max_diffs = 0` : un caractère suffit à échouer. 46 de ces 78 textes existent tels quels
dans la couche texte du PDF. Le recalage par crop (`apply_pymupdf_orthographic_anchor`) travaille
(mots du bbox) et ne s'applique pas aux blocs pleine page de 10 k caractères.

Méthode :
1. jetons « mots » de la sortie Markdown, hors zones protégées (code, Mermaid, LaTeX, balises HTML,
   URL de liens) ; jetons de la couche native (césures de fin de ligne recollées) ;
2. alignement de séquences sur les clés normalisées (ASCII, minuscules) ;
3. dans chaque bloc `replace` court et encadré de blocs `equal` (ancrage de contexte), on remplace le
   mot VLM par le mot natif si la distance d'édition est petite et proportionnée à la longueur ;
4. garde-fous de page : couche jugée fiable (accord lexical, couche lisible), plafond de corrections.

Le module ne réécrit jamais la structure (titres, tableaux, listes) : seulement des mots.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass, field

from rapidfuzz.distance import Levenshtein

from .text_layer import WORD_RE, NativeTextLayer, NativeWord, alnum_key, norm_key

# Zones de la sortie Markdown à ne jamais modifier.
_PROTECTED_PATTERNS = [
    re.compile(r"```.*?(?:```|\Z)", re.S),  # blocs de code / mermaid (fermés ou non)
    re.compile(r"<!--.*?-->", re.S),  # commentaires HTML
    re.compile(r"\$\$.*?\$\$", re.S),  # LaTeX display
    re.compile(r"\\\[.*?\\\]", re.S),
    re.compile(r"\\\(.*?\\\)", re.S),
    re.compile(r"(?<![\\$])\$(?!\s)[^$\n]{1,300}?(?<!\s)\$(?!\d)"),  # LaTeX en ligne
    re.compile(r"`[^`\n]+`"),  # code en ligne
    re.compile(r"<[^<>\n]{1,400}>"),  # balises HTML (pas leur contenu)
    re.compile(r"\]\([^)\n]*\)"),  # cible des liens / images Markdown
    re.compile(r"https?://\S+|www\.\S+|\b[\w.+-]+@[\w-]+\.[\w.]+\b"),  # URL, e-mails
]

# Suffixes de mots composés : un trait d'union VLM devant eux est légitime (« peut-être », « celle-ci »).
_COMPOUND_SUFFIXES = {
    "etre", "ci", "la", "dessus", "dessous", "meme", "memes", "il", "elle", "ils", "elles", "on",
    "t", "y", "en", "moi", "toi", "lui", "nous", "vous", "leur", "eux", "dire", "a-dire",
}


@dataclass
class _Tok:
    start: int
    end: int
    text: str
    key: str


@dataclass
class AnchorEdit:
    start: int
    end: int
    before: str
    after: str
    kind: str  # "word" | "split" | "merge" | "number"
    distance: int


@dataclass
class AnchorResult:
    text: str
    applied: bool
    edits: list[AnchorEdit] = field(default_factory=list)
    reason: str = ""
    aligned_ratio: float = 0.0

    def trace(self) -> dict:
        return {
            "action": "text_layer_anchor",
            "applied": self.applied,
            "reason": self.reason,
            "aligned_ratio": round(self.aligned_ratio, 3),
            "n_edits": len(self.edits),
            "edits": [
                {"before": e.before, "after": e.after, "kind": e.kind, "distance": e.distance}
                for e in self.edits[:200]
            ],
        }


def protected_spans(md: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for pat in _PROTECTED_PATTERNS:
        spans.extend((m.start(), m.end()) for m in pat.finditer(md))
    spans.sort()
    merged: list[tuple[int, int]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def markdown_tokens(md: str) -> list[_Tok]:
    """Jetons « mots » hors zones protégées, avec leurs positions dans le Markdown."""
    spans = protected_spans(md)
    toks: list[_Tok] = []
    si = 0
    for m in WORD_RE.finditer(md):
        s, e = m.start(), m.end()
        while si < len(spans) and spans[si][1] <= s:
            si += 1
        if si < len(spans) and spans[si][0] < e and s < spans[si][1]:
            continue
        k = norm_key(m.group(0))
        if k:
            toks.append(_Tok(s, e, m.group(0), k))
    return toks


def _allowed_distance(n: int) -> int:
    if n < 5:
        return 0
    if n < 8:
        return 1
    if n < 14:
        return 2
    return 3


def _is_numberish(k: str) -> bool:
    return any(c.isdigit() for c in k)


# Signature d'OCR ancien dans une couche texte : majuscule isolée au milieu d'un mot en minuscules
# (« inscripUon », « noiis » n'est pas détectable, mais « l'inscripUon » l'est).
_OCR_MIXED_CASE = re.compile(r"[a-zà-ÿ][A-Z][a-zà-ÿ]")


def _surface(native: str, vlm: str) -> str:
    """Forme écrite retenue : celle de la couche native (ligatures dépliées), casse VLM toute en capitales conservée."""
    native = unicodedata.normalize("NFKC", native)
    if vlm.isupper() and not native.isupper() and any(c.isalpha() for c in native):
        return native.upper()
    return native


class TextLayerAnchor:
    """Recalage orthographique d'une page Markdown sur sa couche texte native."""

    def __init__(
        self,
        *,
        min_context: int = 2,
        max_replace_span: int = 4,
        max_edit_ratio: float = 0.08,
        min_edits_cap: int = 4,
        fix_numbers: bool = True,
        fix_surface: bool = True,
        max_tokens: int = 12000,
    ) -> None:
        self.min_context = min_context
        self.max_replace_span = max_replace_span
        self.max_edit_ratio = max_edit_ratio
        self.min_edits_cap = min_edits_cap
        self.fix_numbers = fix_numbers
        self.fix_surface = fix_surface
        self.max_tokens = max_tokens

    # ------------------------------------------------------------------ API
    def anchor(self, md: str, layer: NativeTextLayer, *, check_reliability: bool = True) -> AnchorResult:
        if not md or not layer.words:
            return AnchorResult(md, False, reason="sortie vide ou couche native vide")
        if check_reliability:
            rel = layer.reliability(md)
            if not rel.usable_for_anchor:
                return AnchorResult(md, False, reason="; ".join(rel.reasons) or "couche non fiable")

        vtoks = markdown_tokens(md)
        ntoks = layer.tokens()
        if not vtoks or not ntoks:
            return AnchorResult(md, False, reason="aucun jeton")
        if len(vtoks) > self.max_tokens or len(ntoks) > self.max_tokens:
            return AnchorResult(md, False, reason=f"page trop longue ({len(vtoks)}/{len(ntoks)} jetons)")

        a = [t.key for t in vtoks]
        b = [k for k, _ in ntoks]
        # Vocabulaire de CETTE page : passé en paramètre, jamais stocké sur l'instance (partagée entre threads).
        native_keys = frozenset(b)
        sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
        ops = sm.get_opcodes()
        aligned = sum(i2 - i1 for tag, i1, i2, _, _ in ops if tag == "equal")
        aligned_ratio = aligned / max(1, len(a))

        edits: list[AnchorEdit] = []
        surface_edits: list[AnchorEdit] = []
        for idx, (tag, i1, i2, j1, j2) in enumerate(ops):
            if tag == "equal":
                if self.fix_surface and (i2 - i1) >= 2:
                    for v, (nk, nw) in zip(vtoks[i1:i2], ntoks[j1:j2]):
                        e = self._surface_edit(v, nk, nw)
                        if e:
                            surface_edits.append(e)
                continue
            if tag != "replace":
                continue
            n_v, n_n = i2 - i1, j2 - j1
            if n_v > self.max_replace_span or n_n > self.max_replace_span:
                continue
            left_ok = self._context_ok(ops, idx - 1, at_edge=(i1 == 0 or j1 == 0))
            right_ok = self._context_ok(ops, idx + 1, at_edge=(i2 == len(a) or j2 == len(b)))
            if not (left_ok and right_ok):
                continue
            edits.extend(self._edits_for_block(md, vtoks[i1:i2], ntoks[j1:j2], native_keys))

        cap = max(self.min_edits_cap, int(self.max_edit_ratio * len(vtoks)))
        reason = "ok"
        if len(edits) > cap:
            # Trop de corrections orthographiques : alignement douteux, on les abandonne toutes.
            # Les corrections de forme (casse / accents de mots alignés à l'identique) restent sûres.
            reason = f"{len(edits)} corrections orthographiques > plafond {cap} (alignement douteux) : forme seule"
            edits = []
        edits += [e for e in surface_edits if not any(e.start < x.end and x.start < e.end for x in edits)]
        if not edits:
            return AnchorResult(md, False, reason="aucune correction nécessaire" if reason == "ok" else reason, aligned_ratio=aligned_ratio)

        out = md
        for e in sorted(edits, key=lambda x: x.start, reverse=True):
            out = out[: e.start] + e.after + out[e.end:]
        return AnchorResult(out, True, edits=edits, reason=reason, aligned_ratio=aligned_ratio)

    # ------------------------------------------------------------------ internes
    def _context_ok(self, ops, j: int, *, at_edge: bool) -> bool:
        if at_edge:
            return True
        if j < 0 or j >= len(ops):
            return True
        tag, i1, i2, _, _ = ops[j]
        return tag == "equal" and (i2 - i1) >= self.min_context

    def _edits_for_block(
        self,
        md: str,
        vt: list[_Tok],
        nt: list[tuple[str, NativeWord]],
        native_keys: frozenset[str],
    ) -> list[AnchorEdit]:
        out: list[AnchorEdit] = []
        if len(vt) == len(nt):
            for v, (nk, nw) in zip(vt, nt):
                e = self._pair_edit(v, nk, nw, native_keys)
                if e:
                    out.append(e)
            return out
        # 2 jetons VLM <-> 1 natif : césure de fin de ligne recopiée par le VLM (« contre-␣␣⏎venants »).
        # Le trait d'union est obligatoire : la couche native ne décide jamais des espaces (crénage et
        # justification y collent ou coupent des mots : « en vigueur » -> « envigueur », mesuré).
        # Pas de règle inverse (1 VLM <-> 2 natifs) pour la même raison (« conformes » -> « con formes »).
        if len(vt) == 2 and len(nt) == 1:
            v1, v2 = vt
            nk, nw = nt[0]
            between = md[v1.end: v2.start]
            if re.fullmatch(r"[ \t]*[-‑][ \t]*\n?[ \t]*", between):
                joined = alnum_key(v1.text) + alnum_key(v2.text)
                target = alnum_key(nw.text)
                suffix = alnum_key(v2.text)
                if len(target) >= 6 and joined == target and not (nw.joined_hyphen and suffix in _COMPOUND_SUFFIXES):
                    native_tok = self._native_token_text(nk, nw)
                    out.append(AnchorEdit(v1.start, v2.end, md[v1.start: v2.end], _surface(native_tok, v1.text + v2.text), "split", 1))
        return out

    def _surface_edit(self, v: _Tok, nk: str, nw: NativeWord) -> AnchorEdit | None:
        """
        Mot aligné à l'identique (même clé) mais écrit autrement :
        - casse de l'initiale seulement (« Fonction » imprimé « fonction » : tests sensibles à la casse sur
          les étiquettes de graphiques) — jamais de passage en capitales ;
        - accents perdus par le VLM (« Etat » -> « État ») — jamais l'inverse (couche sans accents).
        """
        native_tok = unicodedata.normalize("NFKC", self._native_token_text(nk, nw))
        vt = v.text
        if native_tok == vt or len(vt) < 2 or len(native_tok) != len(vt):
            return None
        if native_tok.isupper():
            return None
        same_tail = native_tok[1:] == vt[1:]
        if same_tail and native_tok[0].lower() == vt[0].lower() and native_tok[0] != vt[0]:
            return AnchorEdit(v.start, v.end, vt, native_tok, "case", 0)

        def _n_acc(s: str) -> int:
            return sum(1 for c in s if unicodedata.normalize("NFD", c) != c)

        if native_tok.lower() != vt.lower() and _n_acc(native_tok) > _n_acc(vt):
            # Même mot sans accents : on garde la casse VLM lettre à lettre, on prend les accents natifs.
            fixed = "".join(
                n.upper() if c.isupper() else n.lower() for c, n in zip(vt, native_tok)
            )
            if fixed != vt and norm_key(fixed) == norm_key(vt):
                return AnchorEdit(v.start, v.end, vt, fixed, "accent", 0)
        return None

    @staticmethod
    def _native_token_text(nk: str, nw: NativeWord) -> str:
        """Retrouve, dans le mot natif, le sous-jeton correspondant à la clé `nk` (forme accentuée)."""
        for m in WORD_RE.finditer(nw.text):
            if norm_key(m.group(0)) == nk:
                return m.group(0)
        return nw.text

    def _pair_edit(self, v: _Tok, nk: str, nw: NativeWord, native_keys: frozenset[str] = frozenset()) -> AnchorEdit | None:
        vk = v.key
        if vk == nk:
            return None
        native_tok = self._native_token_text(nk, nw)
        is_num = _is_numberish(vk) or _is_numberish(nk)
        if is_num:
            if not self.fix_numbers:
                return None
            va, na = alnum_key(vk), alnum_key(nk)
            # Nombres : même longueur, un seul chiffre différent, >= 2 caractères (12:55 vs 15:55)
            if len(va) != len(na) or len(va) < 2 or Levenshtein.distance(va, na) != 1:
                return None
            if sum(c.isalpha() for c in va) != sum(c.isalpha() for c in na):
                return None
            return AnchorEdit(v.start, v.end, v.text, native_tok, "number", 1)

        # Différence de ponctuation interne seulement (trait d'union, apostrophe) : on ne touche pas.
        # Le recollage des césures natives supprime aussi de vrais traits d'union (« savoir-faire »).
        if alnum_key(vk) == alnum_key(nk):
            return None
        # Signature d'OCR ancien dans la couche native : on fait confiance au VLM.
        if _OCR_MIXED_CASE.search(native_tok) and not _OCR_MIXED_CASE.search(v.text):
            return None
        # Le mot VLM existe ailleurs dans la couche : c'est un vrai mot du document (accord, autre phrase),
        # l'écart vient probablement d'un décalage d'alignement.
        if vk in native_keys:
            return None

        L = max(len(vk), len(nk))
        allowed = _allowed_distance(L)
        if allowed == 0:
            return None
        d = Levenshtein.distance(alnum_key(vk), alnum_key(nk))
        if d < 1 or d > allowed:
            return None
        # Le bloc est encadré de mots identiques des deux côtés : à cette position, la couche native fait foi
        # (y compris pour un accord singulier/pluriel que le VLM a « corrigé »).
        return AnchorEdit(v.start, v.end, v.text, _surface(native_tok, v.text), "word", d)


__all__ = ["TextLayerAnchor", "AnchorResult", "AnchorEdit", "markdown_tokens", "protected_spans"]
