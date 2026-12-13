"""Couche texte native d'une page PDF (PyMuPDF) et estimation de sa fiabilité.

Pourquoi ce module : sur fr-bench, 46 des 78 quasi-matchs `tiny_text` des lectures sur crop existent tels quels
dans la couche texte du PDF, et les régions omises par la lecture pleine page (légendes, encadrés)
y sont aussi. Sur 721 pages, 529 ont une couche visible, 51 une couche OCR invisible (scans déjà
océrisés), 141 aucune. La couche texte est donc un signal disponible à l'inférence, gratuit, que
LlamaParse et Docling exploitent déjà et qu'une lecture sur crop n'utilise que par crop.

Le module ne dépend que de PyMuPDF. Il est pur CPU et sans état global.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# Mot : suite de lettres/chiffres, avec apostrophes et traits d'union internes (« l'activité », « peut-être »).
WORD_RE = re.compile(r"[^\W_]+(?:['’\-‑][^\W_]+)*", re.UNICODE)
_QUOTES = str.maketrans(
    {"’": "'", "‘": "'", "‚": "'", "‑": "-", "–": "-", "—": "-", "−": "-",
     "œ": "oe", "Œ": "OE", "æ": "ae", "Æ": "AE", "ß": "ss"}
)


# Accents « espaçants » des PDF LaTeX/pdfTeX (polices Type 1) : « PR´ESENTATION », « quantit´es »,
# « o`u », « ˆetre ». Sans recomposition, la couche paraît différente de la sortie VLM (accents corrects)
# et les contrôles par couverture voient des blocs « manquants » qui sont en fait présents.
_SPACING_ACCENTS = {"´": "́", "`": "̀", "ˆ": "̂", "¨": "̈", "˜": "̃", "˚": "̊"}
# Accent espaçant AVANT la lettre (ordre du flux pdfTeX : `\accent19 e`) ; la cédille ne concerne que « c »,
# avant (`\accent24 c`, OT1) ou après la lettre selon le générateur.
_SPACING_ACCENT_RE = re.compile(r"([´`ˆ¨˜˚])\s?([A-Za-zı])|¸\s?([cC])|([cC])\s?¸")


def fix_spacing_accents(text: str) -> str:
    """Recompose « ´e » -> « é », « o`u » -> « où », « ˆı » -> « î », « ¸c » / « c¸ » -> « ç »."""

    def _rep(m: re.Match) -> str:
        if m.group(1):
            letter = "i" if m.group(2) == "ı" else m.group(2)
            return unicodedata.normalize("NFC", letter + _SPACING_ACCENTS[m.group(1)])
        c = m.group(3) or m.group(4)
        return "ç" if c == "c" else "Ç"

    return _SPACING_ACCENT_RE.sub(_rep, text)


def norm_key(token: str) -> str:
    """Clé de comparaison : ASCII, minuscules, apostrophes/tirets unifiés (même esprit que l'évaluateur)."""
    t = unicodedata.normalize("NFKD", token.translate(_QUOTES))
    return t.encode("ascii", "ignore").decode("ascii").lower()


def alnum_key(token: str) -> str:
    """Clé alphanumérique stricte (sans apostrophe ni tiret)."""
    return re.sub(r"[^a-z0-9]", "", norm_key(token))


@dataclass
class NativeWord:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    block_no: int
    line_no: int
    word_no: int
    # True si le mot résulte du recollage d'une césure de fin de ligne (« chemi- » + « nements »)
    joined_hyphen: bool = False

    @property
    def key(self) -> str:
        return norm_key(self.text)


@dataclass
class NativeBlock:
    block_no: int
    bbox: tuple[float, float, float, float]
    words: list[NativeWord] = field(default_factory=list)

    @property
    def text(self) -> str:
        out: list[str] = []
        last_line = None
        for w in self.words:
            if last_line is not None and w.line_no != last_line:
                out.append("\n")
            elif out:
                out.append(" ")
            out.append(w.text)
            last_line = w.line_no
        return "".join(out).replace(" \n", "\n")


@dataclass
class TextLayerReliability:
    """Verdict de fiabilité, calculé contre une sortie VLM de la même page."""

    native_words: int
    invisible_ratio: float
    garbage_ratio: float
    agreement: float  # part des mots VLM (>= 3 lettres) présents dans la couche native
    usable_for_anchor: bool
    usable_for_rescue: bool
    reasons: list[str] = field(default_factory=list)
    image_coverage: float = 0.0
    born_digital: bool = True


class NativeTextLayer:
    """Mots, blocs et indicateurs de qualité de la couche texte d'une page."""

    def __init__(
        self,
        words: list[NativeWord],
        blocks: list[NativeBlock],
        *,
        page_width: float,
        page_height: float,
        invisible_ratio: float = 0.0,
        has_images: bool = False,
        image_coverage: float = 0.0,
    ) -> None:
        self.words = words
        self.blocks = blocks
        self.page_width = page_width
        self.page_height = page_height
        self.invisible_ratio = invisible_ratio
        self.has_images = has_images
        self.image_coverage = image_coverage

    @property
    def is_born_digital(self) -> bool:
        """
        Couche texte « d'origine » (PDF généré par un logiciel) : pas de couche invisible, pas d'image
        couvrant la page. Les scans océrisés (couche invisible OU texte caché sous une image pleine
        page) portent souvent un OCR ancien, moins bon que le VLM : mesuré sur fr-bench, les corrections
        venues de ces couches dégradent la sortie (« récolte » -> « récoite », « 516 » -> « 510 »).
        """
        return self.invisible_ratio < 0.10 and self.image_coverage < 0.50

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_page(cls, page, *, dehyphenate: bool = True) -> "NativeTextLayer":
        """Construit la couche depuis une page PyMuPDF (ordre du flux, blocs/lignes conservés)."""
        raw = page.get_text("words", sort=False) or []
        # Recomposition des accents espaçants seulement si la page en contient plusieurs (PDF LaTeX) :
        # un « ´ » isolé peut être une apostrophe typographique (« l´eau »).
        n_spacing = sum(len(_SPACING_ACCENT_RE.findall(str(w[4]))) for w in raw)
        latex_accents = n_spacing >= 3
        words: list[NativeWord] = []
        for w in raw:
            x0, y0, x1, y1, txt, bno, lno, wno = w[:8]
            txt = str(txt).strip()
            if latex_accents:
                txt = fix_spacing_accents(txt)
            txt = unicodedata.normalize("NFKC", txt)  # ligatures « ﬁ », « ﬂ » dépliées
            if not txt:
                continue
            words.append(NativeWord(float(x0), float(y0), float(x1), float(y1), txt, int(bno), int(lno), int(wno)))
        if dehyphenate:
            words = cls._join_line_break_hyphens(words)
        blocks_map: dict[int, NativeBlock] = {}
        for w in words:
            b = blocks_map.get(w.block_no)
            if b is None:
                b = NativeBlock(w.block_no, (w.x0, w.y0, w.x1, w.y1))
                blocks_map[w.block_no] = b
            b.words.append(w)
            bx = b.bbox
            b.bbox = (min(bx[0], w.x0), min(bx[1], w.y0), max(bx[2], w.x1), max(bx[3], w.y1))
        blocks = [blocks_map[k] for k in sorted(blocks_map)]
        invisible = cls._invisible_ratio(page)
        try:
            has_images = bool(page.get_images())
        except Exception:
            has_images = False
        return cls(
            words,
            blocks,
            page_width=float(page.rect.width),
            page_height=float(page.rect.height),
            invisible_ratio=invisible,
            has_images=has_images,
            image_coverage=cls._image_coverage(page) if has_images else 0.0,
        )

    @staticmethod
    def _image_coverage(page) -> float:
        """Part de la page couverte par la plus grande image raster (scan pleine page ≈ 1,0)."""
        try:
            infos = page.get_image_info()
        except Exception:
            return 0.0
        pr = page.rect
        area = max(1.0, pr.width * pr.height)
        best = 0.0
        for info in infos:
            x0, y0, x1, y1 = info.get("bbox", (0, 0, 0, 0))
            x0, y0 = max(x0, pr.x0), max(y0, pr.y0)
            x1, y1 = min(x1, pr.x1), min(y1, pr.y1)
            if x1 > x0 and y1 > y0:
                best = max(best, (x1 - x0) * (y1 - y0) / area)
        return min(1.0, best)

    @staticmethod
    def _invisible_ratio(page) -> float:
        """Part des caractères rendus invisibles (mode 3 / opacité 0) : couche OCR posée sur un scan."""
        try:
            spans = page.get_texttrace()
        except Exception:
            return 0.0
        total = sum(len(s.get("chars") or ()) for s in spans)
        if not total:
            return 0.0
        inv = sum(
            len(s.get("chars") or ())
            for s in spans
            if s.get("type") == 3 or float(s.get("opacity", 1.0) or 0.0) == 0.0
        )
        return inv / total

    @staticmethod
    def _join_line_break_hyphens(words: list[NativeWord]) -> list[NativeWord]:
        """Recolle « mot- » (fin de ligne) + « suite » (début de ligne suivante, même bloc)."""
        out: list[NativeWord] = []
        i = 0
        n = len(words)
        while i < n:
            w = words[i]
            nxt = words[i + 1] if i + 1 < n else None
            if (
                nxt is not None
                and len(w.text) >= 3
                and w.text.endswith(("-", "‑"))
                and w.text[-2].isalpha()
                and nxt.block_no == w.block_no
                and nxt.line_no != w.line_no
                and nxt.text[:1].islower()
            ):
                merged = NativeWord(
                    w.x0, min(w.y0, nxt.y0), nxt.x1, max(w.y1, nxt.y1),
                    w.text[:-1] + nxt.text, w.block_no, w.line_no, w.word_no, joined_hyphen=True,
                )
                out.append(merged)
                i += 2
                continue
            out.append(w)
            i += 1
        return out

    # ------------------------------------------------------------------ vues
    @property
    def text(self) -> str:
        return "\n\n".join(b.text for b in self.blocks)

    def tokens(self) -> list[tuple[str, NativeWord]]:
        """Jetons (clé normalisée, mot) dans l'ordre du flux ; un mot PyMuPDF peut donner plusieurs jetons."""
        out: list[tuple[str, NativeWord]] = []
        for w in self.words:
            for m in WORD_RE.finditer(w.text):
                k = norm_key(m.group(0))
                if k:
                    out.append((k, w))
        return out

    def garbage_ratio(self) -> float:
        """Part des mots illisibles (caractères de remplacement, zone privée, sans voyelle sur >= 5 lettres)."""
        if not self.words:
            return 0.0
        bad = 0
        for w in self.words:
            t = w.text
            if "�" in t or any(0xE000 <= ord(c) <= 0xF8FF for c in t):
                bad += 1
                continue
            letters = [c for c in norm_key(t) if c.isalpha()]
            if len(letters) >= 5 and not any(c in "aeiouy" for c in letters):
                bad += 1
        return bad / len(self.words)

    # ------------------------------------------------------------------ fiabilité
    def reliability(
        self,
        vlm_text: str,
        *,
        min_words: int = 30,
        min_agreement_visible: float = 0.55,
        min_agreement_invisible: float = 0.80,
        max_garbage: float = 0.15,
    ) -> TextLayerReliability:
        """
        Décide si la couche peut servir de référence orthographique (`usable_for_anchor`) et de source
        de texte omis (`usable_for_rescue`). L'accord lexical avec la sortie VLM protège contre les
        couches cassées (ToUnicode absent, OCR invisible médiocre) — même logique que la porte 14 du builder.
        """
        reasons: list[str] = []
        n_native = len(self.words)
        garbage = self.garbage_ratio()
        native_keys = {norm_key(m.group(0)) for w in self.words for m in WORD_RE.finditer(w.text)}
        vlm_keys = [norm_key(m.group(0)) for m in WORD_RE.finditer(vlm_text or "")]
        vlm_keys = [k for k in vlm_keys if len(k) >= 3]
        agreement = (sum(1 for k in vlm_keys if k in native_keys) / len(vlm_keys)) if vlm_keys else 0.0

        scan_like = not self.is_born_digital
        min_agree = min_agreement_invisible if scan_like else min_agreement_visible
        ok = True
        if n_native < min_words:
            ok = False
            reasons.append(f"couche native trop courte ({n_native} mots < {min_words})")
        if garbage > max_garbage:
            ok = False
            reasons.append(f"couche illisible ({garbage:.0%} de mots corrompus)")
        if agreement < min_agree:
            ok = False
            reasons.append(
                f"accord VLM/couche {agreement:.2f} < {min_agree:.2f}"
                + (" (scan océrisé)" if scan_like else "")
            )
        # Une couche de scan océrisé n'est utilisée ni pour corriger ni pour insérer : son OCR est
        # en général moins bon que celui du VLM (mesuré). Elle reste utile au contrôle QA (gate 14).
        if ok and scan_like:
            ok = False
            reasons.append(
                f"scan océrisé (couche invisible {self.invisible_ratio:.0%}, image {self.image_coverage:.0%} de la page) : "
                "contrôle seulement"
            )
        rescue_ok = ok
        return TextLayerReliability(
            native_words=n_native,
            invisible_ratio=round(self.invisible_ratio, 3),
            garbage_ratio=round(garbage, 3),
            agreement=round(agreement, 3),
            usable_for_anchor=ok,
            usable_for_rescue=rescue_ok,
            reasons=reasons,
            image_coverage=round(self.image_coverage, 3),
            born_digital=self.is_born_digital,
        )


__all__ = [
    "WORD_RE",
    "fix_spacing_accents",
    "norm_key",
    "alnum_key",
    "NativeWord",
    "NativeBlock",
    "NativeTextLayer",
    "TextLayerReliability",
]
