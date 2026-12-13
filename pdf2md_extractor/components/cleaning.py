"""Nettoyage Markdown/LaTeX, correction OCR CND, détection de boucles/refus VLM et normalisation des titres."""

import re
from collections import Counter

from .prompts import ALL_LOOP_STOP_STRINGS
from .taxonomy import (
    ACCENTED_CHARS,
    CHAPTER_ROOT_RE,
    EXACT_BIBLIO_H1_RE,
    FORM_DOT_LOOP_RE,
    FR_STOPWORDS_RE,
    GENERIC_SECTION_TITLE_RE,
    LATEX_SPACING_LOOP_RE,
    PUBLISHER_FOOTER_LINE_RE,
    ROMAN_MAP,
    SEC_HEADING_RE,
    TOP_UNNUMBERED_H1_RE,
    UNHASHED_CHAPTER_RE,
    UNHASHED_MULTI_SEC_RE,
    WORD_RE,
    _REF_ID_PAT,
    is_probable_running_footer,
    strip_accents,
)

_TOC_LEADER_LINE_RE = re.compile(
    r"(?:\.{3,}|…{2,})\s*(?:(?:Doc\.\s*)?[A-Z]\s*\d[\d\s–—-]*|[—–-]\s*\d+|[ivxlcdm]{1,6}|\d{1,3})\s*$",
    re.I,
)

_UNIT_OR_MONTH_PREFIX_RE = re.compile(
    r"^(?:MHz|kHz|GHz|Hz|MPa|GPa|kPa|Pa|mm|cm|km|m|kg|g|mg|s|ms|min|h|ppm|dB|°C|K|V|mV|A|mA|W|kW|"
    r"Fig|Tab|Eq|Ref|Page|janv|f[ée]vr|mars|avr|mai|juin|juil|ao[ûu]t|sept|oct|nov|d[ée]c)\b",
    re.I,
)

# Plages d'émojis pictographiques décoratifs (hallucinés par le VLM sur icônes/puces).
# Préserve explicitement les cases à cocher (☐ ☑ ☒ □ ■ ✓ ✔ ✗ ✘) et symboles scientifiques/CND (± ≤ ≥ ° µ Ω → •).
_PICTOGRAPHIC_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U0001F1E6-\U0001F1FF"
    "\u231A-\u231B"
    "\u23E9-\u23F3"
    "\u23F8-\u23FA"
    "\u2600-\u260F"
    "\u2614-\u26FF"
    "\u2700-\u2705"
    "\u2708-\u270D"
    "\u2728"
    "\u2733-\u2734"
    "\u2744"
    "\u2747"
    "\u274C"
    "\u274E"
    "\u2753-\u2755"
    "\u2757"
    "\u2763-\u2764"
    "\u2795-\u2797"
    "\u27A1"
    "\u27B0"
    "\u27BF"
    "\u2B50"
    "\u2B55"
    "]\uFE0F?(?:\u200D[\U0001F300-\U0001FAFF\u2600-\u27BF]\uFE0F?)*"
)

_LIGHTON_GROUNDING_TAG_RE = re.compile(
    r"!\[([A-Za-z0-9_ +/.-]{1,32})\]\(\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\)"
)

# préfixes français qui gardent leur trait d'union en fin de ligne (« pré-⏎entraînement »)
_KEEP_HYPHEN_PREFIXES = frozenset(
    {"pré", "post", "non", "quasi", "semi", "sous", "contre", "demi", "après", "avant", "arrière", "mi", "ex", "auto"}
)


class TextCleaner:
    """Nettoie et normalise les sorties VLM (Markdown, LaTeX, titres, accents, boucles et refus)."""

    @staticmethod
    def strip_publisher_footers(text: str, page_no: int = 0) -> str:
        """Supprime déterministement les mentions légales éditeur et numéros de page isolés."""
        out_lines: list[str] = []
        for line in text.splitlines():
            s = line.strip().strip("\ufeff").strip()
            if s and PUBLISHER_FOOTER_LINE_RE.match(s):
                continue
            out_lines.append(line.replace("\ufeff", ""))
        cleaned = "\n".join(out_lines).strip()
        if page_no > 1 and re.fullmatch(r"(?:\d{1,3}|[ivxlcdm]{1,6})", cleaned, flags=re.I):
            return ""
        return cleaned

    @staticmethod
    def wrap_orphan_html_table_tags(text: str) -> str:
        """Enveloppe les séquences HTML <tr>/<td>/<th> orphelines (sans <table>) pour conversion Markdown propre."""
        if not re.search(r"<(?:tr|td|th)\b", text, flags=re.I):
            return text
        if "<table" in text.lower():
            return text

        lines = text.splitlines()
        out: list[str] = []
        buf: list[str] = []
        in_html = False
        tag_re = re.compile(r"</?(?:tr|td|th|thead|tbody)\b", re.I)

        for line in lines:
            if tag_re.search(line):
                in_html = True
                buf.append(line)
            elif in_html and not line.strip():
                buf.append(line)
            elif in_html and buf and any(
                re.search(r"<(?:td|th|tr)\b", prev, re.I) and not re.search(r"</(?:tr)\s*>", prev, re.I)
                for prev in buf[-2:]
            ):
                buf.append(line)
            else:
                if in_html:
                    out.append("<table>\n" + "\n".join(buf).strip() + "\n</table>")
                    buf = []
                    in_html = False
                out.append(line)

        if buf:
            out.append("<table>\n" + "\n".join(buf).strip() + "\n</table>")

        return "\n".join(out)

    @staticmethod
    def _strip_latex_vphantom(s: str) -> str:
        """Supprime \\vphantom{...} (entretoise verticale invisible qui fait planter KaTeX/CDM) avec gestion des accolades imbriquées."""
        if "\\vphantom" not in s:
            return s
        out: list[str] = []
        i = 0
        n = len(s)
        needle = "\\vphantom"
        while i < n:
            pos = s.find(needle, i)
            if pos == -1:
                out.append(s[i:])
                break
            out.append(s[i:pos])
            j = pos + len(needle)
            while j < n and s[j].isspace():
                j += 1
            if j < n and s[j] == "{":
                depth = 1
                j += 1
                while j < n and depth > 0:
                    if s[j] == "\\" and j + 1 < n:
                        j += 2
                        continue
                    if s[j] == "{":
                        depth += 1
                    elif s[j] == "}":
                        depth -= 1
                    j += 1
                i = j
            else:
                i = pos + len(needle)
        return "".join(out)

    @staticmethod
    def normalize_latex_constructs(text: str) -> str:
        """
        Normalise les constructions LaTeX et corrige les dérives VLM en temps linéaire O(N) :
        - \\eqno{...} / \\eqno(...) -> \\tag{...}
        - $...$ \\tag{...}, $$...$$ \\tag{...} et $$...$$\\n(num) -> $$... \\tag{num}$$
        - \\qquad / \\quad / \\hfill / \\hspace / ~ ~ ~ + (num) -> \\tag{num} sans espaces internes
        - Suppression de \\vphantom{...} (incompatible KaTeX/CDM)
        - Termes logiciels/prose mis en mode math ($Comsol$, $Matlab$, $Phased\\ array$) -> *...*
        - Exposants/indices HTML <sup>/<sub> et correction -0 °C -> 0 °C
        """
        text = _strip_latex_vphantom(text)
        # Normalise les délimiteurs LaTeX `\[...\]` et `\(...\)` (souvent émis par LightOnOCR-3) en `$$...$$` / `$...$`
        if r"\[" in text or r"\(" in text:
            text = re.sub(
                r"\\\[\s*(.*?)\s*\\\]",
                lambda m: f"$${m.group(1).strip()}$$" if m.group(1).strip() else "",
                text,
                flags=re.DOTALL,
            )
            text = re.sub(
                r"\\\(\s*([^\n]+?)\s*\\\)",
                lambda m: f"${m.group(1).strip()}$" if m.group(1).strip() else "",
                text,
            )
        text = re.sub(r"\\eqno\s*\{\s*\(?\s*(?:\\mathrm\s*\{\s*)?([^(){}]+?)\s*\}?\s*\)?\s*\}", r"\\tag{\1}", text)
        text = re.sub(r"\\eqno\s*\(\s*(?:\\mathrm\s*\{\s*)?([^(){}]+?)\s*\}?\s*\)", r"\\tag{\1}", text)

        text = re.sub(
            r"(?<!\$)\$([^$\n]+?)\$\s*\\tag\s*\{\s*([^}]+?)\s*\}",
            r"$$\1 \\tag{\2}$$",
            text,
        )
        text = re.sub(
            r"\$\$(.*?)\$\$\s*\\tag\s*\{\s*([^}]+?)\s*\}",
            r"$$\1 \\tag{\2}$$",
            text,
            flags=re.DOTALL,
        )
        text = re.sub(
            r"(?<!\$)\$([^$\n]*?\\tag\s*\{[^}]+\}[^$\n]*?)\$(?!\$)",
            r"$$\1$$",
            text,
        )

        def fix_display_block(m: re.Match) -> str:
            body = m.group(1).strip()
            body = re.sub(r"(?:~\s*){3,}", r" \\qquad ", body)
            body = re.sub(r"(?:\\[,;:! ]\s*){4,}", r" \\qquad ", body)
            body = re.sub(r"(?:\\hspace\s*\{[^}]*\}\s*){1,}", r" \\qquad ", body)
            body = re.sub(
                r"(?:\\q?quad\s*|\\hfill\s*)+\s*(?:\\mathrm\s*\{\s*)?\(\s*(?:\\mathrm\s*\{\s*)?([IVXLCDM0-9A-Za-z.\s-]+?)\s*\}?\s*\)\s*\}?\s*$",
                lambda mm: f" \\tag{{{re.sub(r'\s+', '', mm.group(1))}}}",
                body,
            )
            body = re.sub(r"\\mathrm\s*\{\s*~?\s*\\textmu\s*\{\s*s\s*i\s*\}\s*~?\s*\}", r"\\mathrm{si}", body)
            body = re.sub(r"\\textmu\s*\{\s*s\s*i\s*\}", r"\\mathrm{si}", body)
            body = re.sub(r"(?:\\q?quad\s*){2,}", " ", body)
            body = re.sub(r"(?:\\hfill\s*)+", " ", body)
            body = re.sub(r"(?:\\hspace\s*\{[^}]*\}\s*)+", " ", body)

            def _strip_dup_eq_before_tag(mm: re.Match) -> str:
                n1 = re.sub(r"\s+", "", mm.group(1))
                n2 = re.sub(r"\s+", "", mm.group(2))
                return f"\\tag{{{n2}}}" if n1 == n2 else mm.group(0)

            body = re.sub(
                r"(?:\{\s*)?(?:\\(?:mathrm|text|mathbf)\s*\{\s*)?\(\s*([IVXLCDM0-9A-Za-z.\s-]+?)\s*\)(?:\s*\})?(?:\s*\})?\s*\\tag\s*\{\s*([^}]+?)\s*\}",
                _strip_dup_eq_before_tag,
                body,
            )
            return f"$${body.strip()}$$"

        text = re.sub(r"\$\$(.*?)\$\$", fix_display_block, text, flags=re.DOTALL)
        text = re.sub(r"(?:\\q?quad\s*){3,}", " ", text)
        text = re.sub(r"(?:\\hfill\s*){2,}", " ", text)
        text = re.sub(r"(?:\\hspace\s*\{[^}]*\}\s*)+", " ", text)
        text = re.sub(r"(?:~\s*){5,}", " ", text)
        text = re.sub(r"(?:\\[,;:! ]\s*){6,}", r"\\, ", text)

        # Rapatrie un numéro d'équation isolé `(2.35)` placé juste après un bloc `$$...$$`
        eq_parts = re.split(r"(\$\$.*?\$\$)", text, flags=re.DOTALL)
        next_eq_re = re.compile(r"^[ \t]*\n[ \t]*\(((?:[A-Z]+\d*[.-])?\d+(?:[.-]\d+)*[a-z]?)\)[ \t]*(?=\n|$)")
        for i in range(1, len(eq_parts), 2):
            if "\\tag" not in eq_parts[i] and i + 1 < len(eq_parts):
                m_nxt = next_eq_re.match(eq_parts[i + 1])
                if m_nxt:
                    inner = eq_parts[i][2:-2].strip()
                    eq_parts[i] = f"$${inner} \\tag{{{m_nxt.group(1)}}}$$"
                    eq_parts[i + 1] = eq_parts[i + 1][m_nxt.end() :]
        text = "".join(eq_parts)

        text = re.sub(r"\\tag\s*\{\s*([^}]+?)\s*\}", lambda m: f"\\tag{{{re.sub(r'\s+', '', m.group(1))}}}", text)
        text = re.sub(r"[ \t]{2,}\\tag\b", r" \\tag", text)

        parts = re.split(r"(\$\$.*?\$\$|\$[^$\n]+\$)", text, flags=re.DOTALL)
        for i in range(0, len(parts), 2):
            chunk = re.sub(r"\\tag\s*\{\s*([^}]+?)\s*\}", r"(\1)", parts[i])
            if "\\textsuperscript" in chunk:
                chunk = re.sub(
                    r"(?<![A-Za-z0-9_])10\s*\\textsuperscript\s*\{\s*([+\-−–]?\d{1,3})\s*\}",
                    lambda m: "$10^{" + m.group(1).replace("−", "-").replace("–", "-") + "}$",
                    chunk,
                )
                chunk = re.sub(
                    r"([A-Za-zÀ-ÿ°%])\s*\\textsuperscript\s*\{\s*([+\-−–]\d{1,2})\s*\}",
                    lambda m: m.group(1) + "$^{" + m.group(2).replace("−", "-").replace("–", "-") + "}$",
                    chunk,
                )
                chunk = re.sub(r"\\textsuperscript\s*\{\s*([^{}]{1,16}?)\s*\}", r"\1", chunk)
            parts[i] = chunk
        text = "".join(parts)

        text = re.sub(
            r"(?<!\$)\$\s*(Phased(?:\\\s+|\s+)array|Comsol|Matlab|Simulink|LabVIEW|CIVA|in(?:\\\s+|\s+)situ|a(?:\\\s+|\s+)priori|a(?:\\\s+|\s+)posteriori|et(?:\\\s+|\s+)al\.?)\s*\$(?!\$)",
            lambda m: "*" + re.sub(r"\\\s+", " ", m.group(1)).strip() + "*",
            text,
            flags=re.IGNORECASE,
        )

        text = replace_html_sup_sub(text)
        text = re.sub(r"\$-0(\s*(?:\\[,;:! ])?\s*\^\s*\{?\s*\\circ\s*\}?\s*(?:\\text\{C\}|\\mathrm\{C\}|C))\$", r"$0\1$", text)
        text = re.sub(r"(?<![0-9.,])-0\s*°\s*C\b", "0 °C", text)

        return text

    @staticmethod
    def replace_html_sup_sub(text: str) -> str:
        """Convertit <sup>/<sub> sans injecter de LaTeX sur les ordinaux/notes (2e, 1er, 60e, 8a), tout en gardant $10^{-n}$."""
        if not text or ("<sup" not in text.lower() and "<sub" not in text.lower()):
            return text
        parts = re.split(r"(\$\$.*?\$\$|\$[^$\n]+\$)", text, flags=re.DOTALL)
        for idx in range(len(parts)):
            chunk = parts[idx]
            if not chunk or ("<sup" not in chunk.lower() and "<sub" not in chunk.lower()):
                continue
            if idx % 2 == 1:
                # À l'intérieur d'une formule mathématique existante
                chunk = re.sub(r"<sup\b[^>]*>\s*([^<]{1,16}?)\s*</sup>", r"^{\1}", chunk, flags=re.I)
                chunk = re.sub(r"<sub\b[^>]*>\s*([^<]{1,16}?)\s*</sub>", r"_{\1}", chunk, flags=re.I)
            else:
                # Puissances scientifiques explicites 10^{±n} -> LaTeX propre
                chunk = re.sub(
                    r"(?<![A-Za-z0-9_])10\s*<sup\b[^>]*>\s*([+\-−–]?\d{1,3})\s*</sup>",
                    lambda m: "$10^{" + m.group(1).replace("−", "-").replace("–", "-") + "}$",
                    chunk,
                    flags=re.I,
                )
                # Ordinaux (1er, 2e, 60e, 3ème), appels de notes (8a, *), indices (CO2, Rm) -> texte brut
                chunk = re.sub(r"<sup\b[^>]*>\s*([^<]{1,16}?)\s*</sup>", r"\1", chunk, flags=re.I)
                chunk = re.sub(r"<sub\b[^>]*>\s*([^<]{1,16}?)\s*</sub>", r"\1", chunk, flags=re.I)
            parts[idx] = chunk
        return "".join(parts)

    @staticmethod
    def strip_hallucinated_emojis(text: str, source_text: str = "") -> str:
        """Supprime les émojis pictographiques absents de la couche texte PDF tout en préservant cases et symboles techniques."""
        if not text or not _PICTOGRAPHIC_EMOJI_RE.search(text):
            return text
        src = source_text or ""

        def _repl(m: re.Match) -> str:
            tok = m.group(0)
            base = tok.replace("\uFE0F", "")
            if src and (tok in src or (base and base in src)):
                return tok
            return ""

        cleaned_lines: list[str] = []
        for ln in text.splitlines():
            if not _PICTOGRAPHIC_EMOJI_RE.search(ln):
                cleaned_lines.append(ln)
                continue
            new_ln = _PICTOGRAPHIC_EMOJI_RE.sub(_repl, ln)
            # Compresse les doubles espaces générés par la suppression sans casser l'indentation Markdown
            m_lead = re.match(r"^([ \t]*)(.*)$", new_ln)
            if m_lead:
                lead, body = m_lead.group(1), m_lead.group(2)
                body = re.sub(r"[ \t]{2,}", " ", body).strip()
                new_ln = (lead + body) if body else ""
            cleaned_lines.append(new_ln)
        out = "\n".join(cleaned_lines)
        return re.sub(r"\n{3,}", "\n\n", out)

    @staticmethod
    def repair_equation_crop(
        txt: str,
        stopped_on_spacing: bool,
        truncated: bool,
        crop_pdf_words: list[tuple[float, float, float, float, str]],
        page_w: float,
        reg_bbox: tuple[float, float, float, float] | None = None,
    ) -> tuple[str, bool]:
        """
        Répare déterministement un crop d'équation interrompu par une boucle d'espacement
        et restaure un numéro d'équation aligné à droite présent dans la couche PDF du crop
        (en relatif colonne/région pour fonctionner aussi en 2 colonnes).
        """
        eq_num_pdf: str | None = None
        if reg_bbox is not None and (reg_bbox[2] - reg_bbox[0]) >= 80.0:
            right_x_thresh = reg_bbox[0] + 0.65 * (reg_bbox[2] - reg_bbox[0])
        else:
            right_x_thresh = 0.72 * page_w

        right_words = [w for w in crop_pdf_words if w[0] >= right_x_thresh]
        if right_words:
            # Regroupe par ligne y1 décroissante pour tester la dernière ligne d'équation en premier
            lines_rw: list[list[tuple[float, float, float, float, str]]] = []
            for w in sorted(right_words, key=lambda it: (it[3], it[0])):
                if lines_rw and abs(w[3] - lines_rw[-1][0][3]) <= 4.5:
                    lines_rw[-1].append(w)
                else:
                    lines_rw.append([w])
            for rw_line in reversed(lines_rw):
                right_str = "".join(w[4] for w in sorted(rw_line, key=lambda w: w[0])).strip()
                m_eq = re.search(r"\(([IVX]{1,5}[.-]\d+[a-z]?|\d+\.\d+[a-z]?|A\d+[.-]\d+[a-z]?|\d+[a-z]?)\)$", right_str)
                if m_eq:
                    eq_num_pdf = m_eq.group(1)
                    break

        unclosed_dd = txt.replace(r"\$", "").count("$$") % 2 != 0

        if unclosed_dd and (stopped_on_spacing or truncated):
            cleaned_tail = re.sub(r"(?:\s|\\q(?:uad|quad)?|\\hfill|\\hspace\s*\{[^}]*\}|\\[,;:! ]|~|\\)+$", "", txt)
            if eq_num_pdf and "\\tag" not in cleaned_tail:
                cleaned_tail += f" \\tag{{{eq_num_pdf}}}"
            txt = cleaned_tail + "$$"
            still_truncated = truncated and (len(cleaned_tail) < 15)
            return normalize_latex_constructs(txt), still_truncated

        if (
            eq_num_pdf
            and txt.startswith("$$")
            and txt.endswith("$$")
            and txt.replace(r"\$", "").count("$$") == 2
            and "\\tag" not in txt
            and eq_num_pdf not in txt
        ):
            inner = txt[2:-2].strip()
            txt = f"$${inner} \\tag{{{eq_num_pdf}}}$$"

        return txt, truncated

    @staticmethod
    def fix_cnd_ocr_typos(text: str) -> str:
        """Corrige quelques coquilles lexicales CND univoques du VLM 9B sans toucher au LaTeX."""
        if not text:
            return text

        def _fix_chunk(s: str) -> str:
            s = re.sub(r"\b([Mm])agnéoscopi(e|que|ques)\b", r"\1agnétoscopi\2", s)
            s = re.sub(r"\b([Dd])écaburation(s?)\b", r"\1écarburation\2", s)
            s = re.sub(r"\b([Ff])luorométrallique(s?)\b", r"\1luorométallique\2", s)
            s = re.sub(r"\bWärmeinflusszone\b", "Wärmeeinflusszone", s)
            s = re.sub(r"\b([Aa])lliances\s+bas\s+carbone\b", r"\1lliages bas carbone", s)
            return s

        parts = re.split(r"(\$\$.*?\$\$|\$[^$\n]+\$)", text, flags=re.DOTALL)
        for idx in range(0, len(parts), 2):
            parts[idx] = _fix_chunk(parts[idx])
        return "".join(parts)

    @staticmethod
    def clean_md(text: str, source_text: str = "") -> str:
        text = text.strip()
        if not text or re.fullmatch(r"`{3,}[a-zA-Z0-9_-]*", text):
            return ""
        text = re.sub(
            r"\$\$\s*```(?:latex|tex)\s*\n?(.*?)\n?```\s*\$\$",
            lambda m: f"$${m.group(1).strip()}$$" if m.group(1).strip() else "",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        text = re.sub(r"^```(?:markdown|md|html|latex|tex)?\s*\n", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\n```\s*$", "", text)
        text = re.sub(r"```(?:markdown|md|html|latex|tex)\s*\n?(.*?)\n?```", r"\1", text, flags=re.DOTALL | re.IGNORECASE)
        # Supprime toute balise ``` isolée/déséquilibrée (ex: bande vide scannée)
        fence_lines = [idx for idx, ln in enumerate(text.splitlines()) if re.match(r"^\s*`{3,}[a-zA-Z0-9_-]*\s*$", ln)]
        if len(fence_lines) % 2 == 1:
            raw_lns = text.splitlines()
            bare_fences = [idx for idx in fence_lines if re.fullmatch(r"\s*`{3,}\s*", raw_lns[idx])]
            drop_idx = bare_fences[-1] if bare_fences else fence_lines[-1]
            raw_lns.pop(drop_idx)
            text = "\n".join(raw_lns).strip()
            if not text:
                return ""
        text = re.sub(r"!\[[^\]]*\]\([^\)]*\)\s*", "", text)
        text = re.sub(r"<img\b[^>]*>", "", text, flags=re.IGNORECASE)
        text = re.sub(r"</?div\b[^>]*>", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\[([^\]]+)\]\(#[^)]*\)", r"\1", text)

        lines = text.splitlines()
        sep_line_re = re.compile(r"^\s*>?\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$")
        valid_caption_re = re.compile(
            r"^>\s*\*\*(?:Figures?|Figs?\.?|Tableaux?|Tables?|Tabellen?|Tabs?\.?|Note\b|Remarque\b|Exemple\b|Example\b)",
            re.I,
        )
        cleaned_lines: list[str] = []
        in_legit_callout = False

        for i, ln in enumerate(lines):
            s = ln.lstrip()
            if not s.startswith(">"):
                in_legit_callout = False
                cleaned_lines.append(ln)
                continue

            inner = re.sub(r"^>+\s?", "", s).strip()
            if not inner:
                continue

            next_is_sep = (i + 1 < len(lines)) and bool(sep_line_re.match(lines[i + 1]))
            prev_is_table = bool(cleaned_lines) and ("|" in cleaned_lines[-1]) and not valid_caption_re.match(cleaned_lines[-1])

            if (
                (inner.startswith("|") and inner.endswith("|"))
                or ("|" in inner and (next_is_sep or prev_is_table))
                or inner.startswith("#")
            ):
                in_legit_callout = False
                cleaned_lines.append(inner)
                continue

            if valid_caption_re.match(s):
                in_legit_callout = False
                cleaned_lines.append(f"> {inner}")
                continue

            if re.match(r"^\*\*[^*]{3,80}\*\*$", inner):
                in_legit_callout = True
                cleaned_lines.append(f"> {inner}")
                continue

            if in_legit_callout:
                cleaned_lines.append(f"> {inner}")
            else:
                cleaned_lines.append(inner)

        text = "\n".join(cleaned_lines)

        text = re.sub(r"^(?:-\s*)?■\s*", "- ", text, flags=re.MULTILINE)
        text = re.sub(r"^(?:[-*•]\s*)?[□☐!]\s*([A-Za-z][.)])\s+", r"- [ ] \1 ", text, flags=re.MULTILINE)
        text = re.sub(r"^(?:[-*•]\s*)?[☑☒✓]\s*([A-Za-z][.)])\s+", r"- [x] \1 ", text, flags=re.MULTILINE)

        # Homogénéise les séquences QCM partielles (ex: c), d) restés nus après - [ ] a), - [ ] b))
        qcm_lines = text.splitlines()
        in_checkbox_qcm = False
        for qi, qln in enumerate(qcm_lines):
            qs = qln.strip()
            if not qs:
                continue
            if re.match(r"^-\s*\[[ xX]\]\s+[A-Ea-e][.)]\s+\S", qs):
                in_checkbox_qcm = True
                continue
            if qs.startswith(("#", "|")) or re.match(r"^\d{1,3}[.)]\s+", qs):
                in_checkbox_qcm = False
                continue
            if in_checkbox_qcm:
                m_opt = re.match(r"^(?:[-*•]\s*)?([A-Ea-e][.)])\s+(\S.*)$", qs)
                if m_opt:
                    qcm_lines[qi] = f"- [ ] {m_opt.group(1)} {m_opt.group(2)}"
                else:
                    in_checkbox_qcm = False
        text = "\n".join(qcm_lines)

        text = re.sub(r"^par\s*\n+\s*(?:[-*•]\s*)?(\*{0,2}[A-ZÉÈÊÀÂÎÔÛÇ])", r"par \1", text, flags=re.MULTILINE)
        # césures de fin de ligne, y compris le saut Markdown « -␣␣⏎ » émis par LightOnOCR-3
        # (50 mots coupés sur 96 pages CND). Si le modèle a déjà écrit le mot entier avant le tiret
        # (« thermographie-␣␣⏎phie »), on retire le fragment dupliqué au lieu de le recoller.
        src_low = (source_text or "").lower()

        def _join_hyphenated(m: re.Match) -> str:
            head, tail = m.group(1), m.group(2)
            if len(head) >= 6 and head.lower().endswith(tail.lower()) and len(tail) <= len(head) - 3:
                return head
            # Mot composé : on garde le trait d'union si la couche native l'atteste ou pour un préfixe usuel
            if f"{head}-{tail}".lower() in src_low or head.lower() in _KEEP_HYPHEN_PREFIXES:
                return f"{head}-{tail}"
            return head + tail

        text = re.sub(r"([a-zà-ÿ]{2,})-[ \t]*\n[ \t]*([a-zà-ÿ]{2,})", _join_hyphenated, text)
        # Césure déjà aplatie en « bil- lettes » (saut de ligne remplacé par une espace) ; on préserve les
        # traits d'union suspendus légitimes devant une conjonction (« ionization- and », « pré- et post- »)
        text = re.sub(
            r"([a-zà-ÿ]{2,})- (?!(?:and|und|oder|et|ou|or)\b)([a-zà-ÿ]{3,})",
            _join_hyphenated,
            text,
        )
        text = normalize_latex_constructs(text)
        text = strip_hallucinated_emojis(text, source_text=source_text)
        text = fix_cnd_ocr_typos(text)
        return text.strip()

    @staticmethod
    def restore_hyphenated_isbn(text: str, anchor_text: str = "") -> str:
        """Restaure les tirets d'un ISBN-13 lorsqu'une couche ancre OCR/PDF porte la forme tiretée exacte."""
        if not text or not anchor_text:
            return text
        hyphen_isbns = re.findall(r"\b((?:978|979)(?:-\d+){3,4})\b", anchor_text)
        if not hyphen_isbns:
            return text
        by_digits = {re.sub(r"\D", "", h): h for h in hyphen_isbns if len(re.sub(r"\D", "", h)) == 13}
        if not by_digits:
            return text

        def _repl(m: re.Match) -> str:
            prefix, raw_digits = m.group(1), m.group(2)
            if raw_digits in by_digits:
                return prefix + by_digits[raw_digits]
            return m.group(0)

        return re.sub(r"(\bISBN\s*:?\s*)((?:978|979)\d{10})\b", _repl, text, flags=re.I)

    @staticmethod
    def ensure_caption_callout(text: str, is_caption: bool = False) -> str:
        """Enveloppe une légende isolée (`Figure X – ...`, `Table B.1`, `Tabelle B.1`) en callout `> **...**`."""
        if not text or "| ---" in text:
            return text
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            return text

        cap_prefix_re = re.compile(
            rf"^(?:Figures?|Figs?\.?|Tableaux?|Tables?|Tabellen?|Tabs?\.?)\s+{_REF_ID_PAT}\s*[:–—-]",
            re.I,
        )
        looks_like_cap = bool(cap_prefix_re.match(re.sub(r"^(?:>+\s*|#+\s*|\*{1,2})", "", lines[0]).strip()))
        if not (is_caption or (len(lines) <= 4 and looks_like_cap)):
            return text

        out_lines: list[str] = []
        for ln in lines:
            clean_ln = re.sub(r"^>+\s*", "", ln).strip()
            clean_ln = re.sub(r"^#{1,6}\s+", "", clean_ln).strip()
            clean_ln = clean_ln.strip("*").strip()
            if clean_ln:
                out_lines.append(f"> **{clean_ln}**")
        return "\n".join(out_lines) if out_lines else text

    @staticmethod
    def has_latex_spacing_loop(text: str) -> bool:
        """Détecte les boucles d'espacement LaTeX (\\qquad, \\quad, \\hfill, \\hspace, espaces fins)."""
        return bool(LATEX_SPACING_LOOP_RE.search(text))

    @staticmethod
    def has_loop(text: str, is_toc: bool = False) -> bool:
        """
        Détecte les boucles de génération VLM tout en exemptant :
        - les blocs de sommaire (`is_toc=True`) et les lignes légitimes à points de conduite
        - les tableaux Markdown valides à lignes numériques distinctes
        """
        if is_toc:
            return False
        if has_latex_spacing_loop(text):
            return True

        raw_lines = [l.strip() for l in text.splitlines() if l.strip()]
        non_toc_lines = [l for l in raw_lines if not _TOC_LEADER_LINE_RE.search(l)]
        if FORM_DOT_LOOP_RE.search("\n".join(non_toc_lines)):
            return True

        has_md_table = any(re.match(r"^\|?\s*:?-{2,}:?\s*\|", l) for l in raw_lines)
        if has_md_table:
            table_data_rows = [
                l for l in raw_lines
                if l.startswith("|") and not re.match(r"^\|\s*:?-{2,}:?\s*\|", l) and len(re.sub(r"[^A-Za-zÀ-ÿ0-9]", "", l)) >= 4
            ]
            if len(table_data_rows) >= 8:
                _, exact_freq = Counter(table_data_rows).most_common(1)[0]
                if exact_freq >= 8:
                    return True

        prose_lines = [
            l for l in non_toc_lines
            if not (has_md_table and l.startswith("|")) and len(re.sub(r"[^A-Za-zÀ-ÿ0-9]", "", l)) >= 4
        ]
        # Détection : répétition de ligne/paragraphe long (> 90 car. inclus) >= 5x
        if prose_lines:
            norm_all = [re.sub(r"\d+", "#", re.sub(r"\s+", " ", l)).strip() for l in prose_lines]
            long_norm = [ln for ln in norm_all if len(ln) >= 25]
            if long_norm:
                _, long_freq = Counter(long_norm).most_common(1)[0]
                if long_freq >= 5:
                    return True

            # Détection : répétition intra-paragraphe / inline (ex: phrase répétée 5x..64x sur une même ligne)
            for pl in prose_lines:
                if len(pl) < 160:
                    continue
                norm_pl = re.sub(r"\d+", "#", re.sub(r"\s+", " ", pl)).strip()
                # 1. Clauses séparées par ponctuation forte ou puces
                clauses = [
                    c.strip()
                    for c in re.split(r"(?<=[.!?;:])\s+|\s+[•·|]\s+", norm_pl)
                    if len(re.sub(r"[^A-Za-zÀ-ÿ0-9#]", "", c)) >= 20
                ]
                if len(clauses) >= 5 and Counter(clauses).most_common(1)[0][1] >= 5:
                    return True
                # 2. Fenêtre glissante de 7 mots (capture les boucles sans ponctuation)
                words_pl = norm_pl.split()
                if len(words_pl) >= 35:
                    ngrams = [
                        " ".join(words_pl[i : i + 7])
                        for i in range(len(words_pl) - 6)
                        if len("".join(words_pl[i : i + 7])) >= 24
                    ]
                    if ngrams and Counter(ngrams).most_common(1)[0][1] >= 5:
                        return True

        if len(prose_lines) < 10:
            return False
        norm = [re.sub(r"\d+", "#", l) for l in prose_lines]
        top_pat, freq = Counter(norm).most_common(1)[0]
        return (freq >= 10 and len(top_pat) <= 90) or (len(norm) >= 20 and len(set(norm[-18:])) <= 4)

    @staticmethod
    def has_dot_leader_loop(text: str) -> bool:
        """Détecte une boucle pathologique sur points de conduite (y compris dans un sommaire)."""
        if not text:
            return False
        if FORM_DOT_LOOP_RE.search(text):
            return True
        if re.search(r"(?:·\s*){25,}|(?:…\s*){18,}", text):
            return True
        return False

    @staticmethod
    def incomplete_figure_output(completion, labels: str) -> bool:
        return (completion.finish_reason == "length"
                or getattr(completion, "stop_reason", None) in ALL_LOOP_STOP_STRINGS
                or has_loop(labels) or has_latex_spacing_loop(labels)
                or has_dot_leader_loop(labels))

    @staticmethod
    def is_empty_ocr_comment(text: str) -> bool:
        """Identifie un méta-commentaire de refus VLM sur crop vide ou bandeau uni (1 ou 2 paragraphes)."""
        stripped = (text or "").strip()
        if not stripped or len(stripped) > 650:
            return False
        low = stripped.casefold().replace("’", "'")
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", low) if p.strip()]
        if len(paragraphs) == 1:
            p0 = " ".join(paragraphs[0].split())
            if re.fullmatch(
                r"(?:(?:il\s+n[']y\s+a\s+)?aucun texte(?:\s+(?:lisible|imprim[ée]|imprimable))?(?:\s+n[']est)?"
                r"\s+(?:pr[ée]sent|visible|d[ée]tect[ée]|trouv[ée])\s+(?:sur|dans)\s+(?:l[']image|cette\s+image)(?:\s+(?:fournie|transmise))?\.?|"
                r"(?:there\s+is\s+)?no\s+(?:readable\s+|printed\s+)?text(?:\s+is)?\s+(?:present|visible|found|detected)"
                r"\s+in\s+(?:the|this)(?:\s+(?:provided|supplied))?\s+image\.?)",
                p0,
            ):
                return True
            if re.match(r"^(?:l'image (?:fournie|transmise)|the (?:provided|supplied) image)\b", p0) and re.search(
                r"(?:est\s+(?:enti[èe]rement\s+|compl[èe]tement\s+)?(?:blanche|vide|un\s+(?:fond|bloc)\b)|"
                r"ne\s+contient\s+aucun\s+(?:texte|caract[èe]re)|sans\s+texte|"
                r"is\s+(?:completely\s+|entirely\s+)?(?:blank|empty)|contains\s+no\s+(?:readable\s+)?text)",
                p0,
            ):
                return True
            return False
        if len(paragraphs) == 2:
            description = " ".join(paragraphs[0].split())
            explanation = " ".join(paragraphs[1].split())
            if re.match(r"^(?:l'image (?:fournie|transmise)|the (?:provided|supplied) image)\b", description) and re.search(
                r"(?:blanche|vide|fond\b|bloc\b|aucun\s+(?:texte|caract[èe]re)|sans\s+texte|blank|empty|no\s+text)",
                description,
            ):
                if re.search(
                    r"(?:cha[îi]ne.{0,30}vide|empty\s+string|aucune\s+transcription\s+n[']est\s+possible|"
                    r"ne\s+respecte\s+pas\s+les\s+crit[èe]res|en\s+application|conform[ée]ment|en\s+cons[ée]quence|"
                    r"following|according\s+to)",
                    explanation,
                ):
                    return True
        return False

    @staticmethod
    def merge_zoom_repair_text(base_text: str, extra_text: str) -> str:
        """
        Fusionne le texte d'un crop `ZoomAndReRead` (ex: bas de page tronqué) avec le texte de base
        sans dupliquer les lignes déjà présentes dans la zone de recouvrement.
        """
        base = (base_text or "").strip()
        extra = (extra_text or "").strip()
        if not extra:
            return base
        if not base:
            return extra

        def _norm_line(ln: str) -> str:
            return re.sub(r"\W+", "", strip_accents(ln).lower())

        base_lines = [l for l in base.splitlines() if l.strip()]
        extra_lines = [l for l in extra.splitlines() if l.strip()]
        base_norms = [_norm_line(l) for l in base_lines if len(_norm_line(l)) >= 8]
        base_tail_set = set(base_norms[-10:])
        base_all_norm = _norm_line(base)

        # Cherche le plus long préfixe de `extra_lines` déjà inclus en fin de `base`
        drop_until = 0
        for idx, ln in enumerate(extra_lines):
            nl = _norm_line(ln)
            if not nl:
                continue
            if nl in base_tail_set or (len(nl) >= 14 and nl in base_all_norm):
                drop_until = idx + 1
            elif drop_until > 0:
                break

        novel = extra_lines[drop_until:]
        if not novel:
            return base
        return (base + "\n\n" + "\n".join(novel)).strip()

    @staticmethod
    def has_french_accent_drift(text: str) -> bool:
        """Détecte une dérive de perte d'accents (< 1,5 % des lettres) au niveau du bloc OU d'un paragraphe >= 120 mots."""
        def _drift(chunk: str, min_words: int, min_sw: int) -> bool:
            clean = re.sub(r"\$\$.*?\$\$|\$[^$\n]+\$", " ", chunk, flags=re.DOTALL)
            clean = re.sub(r"https?://\S+", " ", clean)
            words = WORD_RE.findall(clean)
            if len(words) < min_words:
                return False
            if len(FR_STOPWORDS_RE.findall(clean)) < min_sw:
                return False
            letters = [c for c in clean if c.isalpha()]
            if not letters:
                return False
            acc = sum(1 for c in letters if c in ACCENTED_CHARS)
            return (acc / len(letters)) < 0.015

        if _drift(text, 151, 8):
            return True
        return any(_drift(para, 120, 6) for para in re.split(r"\n{2,}", text))

    @staticmethod
    def is_blank_image(img) -> bool:
        small = img.convert("L").resize((64, 64))
        raw = small.tobytes()
        dark_px = sum(1 for p in raw if p < 235)
        if (dark_px / 4096.0) < 0.0025:
            return True
        # Écarte aussi les bandeaux unis colorés ou sombres (bleu/noir/gris uni sans contraste d'encre)
        med = sorted(raw)[2048]
        if med >= 235:
            return False
        contrast_px = sum(1 for p in raw if abs(p - med) > 16)
        return (contrast_px / 4096.0) < 0.0020

    @staticmethod
    def _heading_level_for_num(num_str: str) -> int:
        clean = num_str.rstrip(".")
        parts = clean.split(".")
        if len(parts) == 1 and parts[0].upper() in ROMAN_MAP:
            return 1
        if len(parts) >= 2 and re.fullmatch(r"[A-Z]", parts[0]):
            return min(len(parts), 6)
        return min(len(parts), 6)

    @staticmethod
    def normalize_headings(md: str, is_standalone_block: bool = False, allow_standalone_num: bool = True) -> str:
        """Harmonise les niveaux '#', chapitres romains/annexes, clauses ISO scindées/sans point et sous-titres."""
        def promote_chapter(m: re.Match) -> str:
            line = m.group(0)
            if "…" in line or "..." in line or re.search(r"\.{3,}\s*\d+\s*$", line):
                return line
            return f"# {m.group(1).strip()}"

        if "$$" in md:
            parts = re.split(r"(\$\$.*?\$\$)", md, flags=re.DOTALL)
            if len(parts) > 1:
                for part_index in range(0, len(parts), 2):
                    prose = parts[part_index]
                    if prose.endswith("\n"):
                        parts[part_index] = normalize_headings(prose[:-1], allow_standalone_num=allow_standalone_num) + "\n"
                    elif prose:
                        parts[part_index] = normalize_headings(prose, allow_standalone_num=allow_standalone_num)
                return "".join(parts)

        md = UNHASHED_CHAPTER_RE.sub(promote_chapter, md)

        # Réunit d'abord un numéro de clause ISO isolé sur sa propre ligne (`4\nMéthodes et termes abrégés`)
        raw_lines = md.splitlines()
        joined_lines: list[str] = []
        merged_clause_indices: set[int] = set()
        idx = 0
        while idx < len(raw_lines):
            cur_s = raw_lines[idx].strip()
            if (
                re.fullmatch(r"\d{1,2}", cur_s)
                and 1 <= int(cur_s) <= 20
                and idx + 1 < len(raw_lines)
            ):
                nxt_s = raw_lines[idx + 1].strip()
                if (
                    re.match(r"^[A-ZÉÈÊÀÂÎÔÛÇ][^\n*|#>-]{3,75}$", nxt_s)
                    and re.search(r"[a-zà-ÿ]{2,}", nxt_s)
                    and not nxt_s.endswith(("?", ":", ";", ",", "."))
                    and not _UNIT_OR_MONTH_PREFIX_RE.match(nxt_s)
                    and len(nxt_s.split()) <= 10
                ):
                    merged_clause_indices.add(len(joined_lines))
                    joined_lines.append(f"{cur_s} {nxt_s}")
                    idx += 2
                    continue
            joined_lines.append(raw_lines[idx])
            idx += 1

        n_lines = len(joined_lines)
        qcm_opt_re = re.compile(r"^\s*(?:-\s*(?:\[[ xX]\]\s*)?)?[A-Ea-e][.)]\s+\S")
        out_lines: list[str] = []
        for idx, ln in enumerate(joined_lines):
            s = ln.strip()
            if not s or s.startswith(("#", ">", "|", "-", "*", "•", "$$")):
                out_lines.append(ln)
                continue

            if is_standalone_block and n_lines == 1 and len(s) <= 85 and not s.endswith(("?", ";", ",", ".")):
                s_nobold = s.strip("*").strip()
                if TOP_UNNUMBERED_H1_RE.match(s_nobold):
                    out_lines.append(f"# {s_nobold}")
                    continue

            prev_blank = (idx == 0) or (not joined_lines[idx - 1].strip())
            next_blank_or_sub = (
                (idx + 1 == n_lines)
                or (not joined_lines[idx + 1].strip())
                or joined_lines[idx + 1].lstrip().startswith("#")
            )
            is_bold_line = s.startswith("**") and s.endswith("**") and len(s) > 6
            m_top = re.fullmatch(r"(?:\*\*)?(\d{1,2})(\.?)\s+([A-ZÉÈÊÀÂÎÔÛÇ][^\n*]{3,90}?)(?:\*\*)?", s)
            if m_top:
                num_i = int(m_top.group(1))
                dot = m_top.group(2)
                title_t = m_top.group(3).strip()
                has_qcm_below = any(qcm_opt_re.match(joined_lines[k]) for k in range(idx + 1, min(n_lines, idx + 5)) if joined_lines[k].strip())
                is_toc_line = "…" in s or "..." in s or bool(re.search(r"\s+\d{1,3}$", title_t))
                bad_punct = title_t.endswith(("?", ":", ";", ",", "."))

                is_dotless_iso = (
                    not dot
                    and 1 <= num_i <= 20
                    and (prev_blank and next_blank_or_sub or idx in merged_clause_indices)
                    and bool(re.search(r"[a-zà-ÿ]{2,}", title_t))
                    and not _UNIT_OR_MONTH_PREFIX_RE.match(title_t)
                    and len(title_t.split()) <= 10
                    and not re.search(r"\d{2,}|€|\$|%", title_t)
                )
                is_dotted_or_bold = (
                    ((is_standalone_block and n_lines == 1 and allow_standalone_num) or (is_bold_line and prev_blank and next_blank_or_sub))
                    and ((not dot and 1 <= num_i <= 20) or (dot and 1 <= num_i <= 15))
                )
                if allow_standalone_num and not _UNIT_OR_MONTH_PREFIX_RE.match(title_t) and not has_qcm_below and not is_toc_line and not bad_punct and (is_dotless_iso or is_dotted_or_bold):
                    out_lines.append(f"# {num_i}{dot} {title_t}".replace("  ", " "))
                    continue

            out_lines.append(ln)
        md = "\n".join(out_lines)

        def promote_unhashed(m: re.Match) -> str:
            line = m.group(0)
            if "…" in line or "..." in line or re.search(r"(?:\.{2,}|[—–-])\s*\d+\s*$", line):
                return line
            num, title = m.group(1), m.group(2).strip()
            if title.endswith((";", ",", "?")) or len(title) > 105:
                return line
            if re.search(r"\s+\d{1,3}$", title) and len(title) > 20:
                return line
            level = _heading_level_for_num(num)
            return f"{'#' * level} {num} {title}"

        md = UNHASHED_MULTI_SEC_RE.sub(promote_unhashed, md)

        def fix_level(m: re.Match) -> str:
            _, num, rest = m.group(1), m.group(2), m.group(3).strip()
            if rest.endswith("?") and "." not in num.rstrip("."):
                return f"{num} {rest}"
            level = _heading_level_for_num(num)
            return f"{'#' * level} {num} {rest}"

        md = SEC_HEADING_RE.sub(fix_level, md)

        # Ne jamais promouvoir un bloc `Algorithm 1 ...` / `Algorithme 2 ...` en titre `# H1`
        md = re.sub(
            r"^#{1,6}\s+(Algorith(?:m|me)\s+\d+(?:\b[^\n]*)?)$",
            r"**\1**",
            md,
            flags=re.MULTILINE | re.IGNORECASE,
        )

        md = re.sub(
            r"^#{2,6}\s+((?:Chapitre|Chapter|Partie|Part|Annexes?|Annex|Anhang|Appendix)\s+(?:[IVXLCDM]+\b|\d+\b|[A-Z](?=\s|$|[:–—.(])).*)$",
            r"# \1",
            md,
            flags=re.MULTILINE | re.IGNORECASE,
        )
        md = re.sub(
            r"^(#\s+(?:Annexes?|Annex|Anhang|Appendix)\s+[A-Z0-9]+)\s*\n+\s*(\((?:normative|informative|informativ)\))",
            r"\1 \2",
            md,
            flags=re.MULTILINE | re.IGNORECASE,
        )
        md = re.sub(
            rf"^#{{1,3}}\s+((?:Figures?|Figs?\.?|Tableaux?|Tables?|Tabellen?|Tabs?\.?)\s+{_REF_ID_PAT}.*)$",
            r"> **\1**",
            md,
            flags=re.MULTILINE | re.IGNORECASE,
        )
        return md

    @staticmethod
    def split_markdown_by_headings(md: str) -> list[str]:
        """Éclate un bloc texte multi-sections sur chaque titre Markdown hors bloc mathématique."""
        lines = md.splitlines()
        segments: list[list[str]] = []
        cur: list[str] = []
        cur_has_body = False
        in_math = False

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 2:
                pass
            elif stripped == "$$":
                in_math = not in_math

            is_heading = (not in_math) and bool(re.match(r"^#{1,6}\s+\S", stripped))
            if is_heading and cur and cur_has_body:
                segments.append(cur)
                cur = [line]
                cur_has_body = False
            else:
                cur.append(line)
                if stripped and not is_heading:
                    cur_has_body = True

        if cur:
            segments.append(cur)

        return ["\n".join(seg).strip() for seg in segments if "\n".join(seg).strip()]

    @staticmethod
    def parse_lighton_grounding_blocks(raw_text: str) -> list[dict]:
        """
        Parse une sortie LightOnOCR-3 en mode `"grounding"` (`![label](x1,y1,x2,y2) contenu...`).
        Retourne une liste ordonnée de blocs `{label, bbox, content}`.
        """
        text = (raw_text or "").strip()
        if not text:
            return []
        matches = list(_LIGHTON_GROUNDING_TAG_RE.finditer(text))
        if not matches:
            return [{"label": "text", "bbox": None, "content": text}]

        blocks: list[dict] = []
        lead = text[: matches[0].start()].strip()
        if lead:
            blocks.append({"label": "text", "bbox": None, "content": lead})

        for idx, m in enumerate(matches):
            lbl = m.group(1).strip().lower()
            bbox = (float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5)))
            end_pos = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            body = text[m.end() : end_pos].strip()
            blocks.append({"label": lbl, "bbox": bbox, "content": body})
        return blocks

    @staticmethod
    def strip_lighton_grounding_tags(text: str) -> str:
        """Retire les balises de grounding `![label](x1,y1,x2,y2)`, `<figure>`/`<div>` parasites et images synthétiques."""
        if not text:
            return ""
        out = _LIGHTON_GROUNDING_TAG_RE.sub("", text)
        out = re.sub(r"!\[[^\]]*\]\([^\)]*\)", "", out)
        out = re.sub(r"</?(?:figure|div)\b[^>]*>", "", out, flags=re.I)
        out = re.sub(r"<img\b[^>]*>", "", out, flags=re.I)
        out = re.sub(r"(<t[dh]\b[^>]*>)\s*\[image\]\s*(</t[dh]>)", r"\1\2", out, flags=re.I)
        out = re.sub(r"^[ \t]+(?=<table\b|#{1,6}\s)", "", out, flags=re.M | re.I)
        return re.sub(r"\n{3,}", "\n\n", out).strip()

    @staticmethod
    def adapt_lighton_toc_output(raw_text: str) -> str:
        """
        Traduit une sortie LightOnOCR-3 de sommaire (tableau HTML 2 col. ou lignes à pointillés)
        au format strict attendu par `TOC_PAGE_PROMPT` (`# Titre` + puces `- Intitulé — Page`).
        """
        text = strip_lighton_grounding_tags(raw_text)
        if not text:
            return ""

        # Cas 1 : LightOnOCR-3 a rendu le sommaire sous forme de `<table>` HTML à 2 colonnes
        if "<table" in text.lower():
            from html.parser import HTMLParser

            class _TocTblParser(HTMLParser):
                def __init__(self):
                    super().__init__()
                    self.rows: list[list[str]] = []
                    self._cur_row: list[str] | None = None
                    self._cur_cell: list[str] | None = None

                def handle_starttag(self, tag, attrs):
                    t = tag.lower()
                    if t == "tr":
                        self._cur_row = []
                    elif t in ("td", "th") and self._cur_row is not None:
                        self._cur_cell = []

                def handle_endtag(self, tag):
                    t = tag.lower()
                    if t in ("td", "th") and self._cur_cell is not None and self._cur_row is not None:
                        self._cur_row.append(re.sub(r"\s+", " ", "".join(self._cur_cell)).strip())
                        self._cur_cell = None
                    elif t == "tr" and self._cur_row is not None:
                        if any(c for c in self._cur_row):
                            self.rows.append(self._cur_row)
                        self._cur_row = None

                def handle_data(self, data):
                    if self._cur_cell is not None:
                        self._cur_cell.append(data)

            def _toc_table_to_bullets(m: re.Match) -> str:
                p = _TocTblParser()
                p.feed(m.group(0))
                if not p.rows or not all(len(r) <= 3 for r in p.rows):
                    return m.group(0)
                folio_re = re.compile(r"^(?:p\.?\s*)?(?:\d{1,4}|[ivxlcdm]{1,6}|(?:Doc\.\s*)?[A-Z]\s*\d[\d\s–—-]*)$", re.I)
                folio_hits = sum(1 for r in p.rows if len(r) >= 2 and (folio_re.match(r[-1]) or folio_re.match(r[0])))
                if folio_hits < max(2, int(0.45 * len(p.rows))):
                    return m.group(0)
                bullets: list[str] = []
                for r in p.rows:
                    cells = [c for c in r if c]
                    if not cells:
                        continue
                    if len(cells) == 1:
                        bullets.append(f"- {cells[0]}")
                    elif len(cells) == 2:
                        a, b = cells[0], cells[1]
                        if folio_re.match(b):
                            bullets.append(f"- {a} — {b}")
                        elif folio_re.match(a):
                            bullets.append(f"- {b} — {a}")
                        else:
                            bullets.append(f"- {a} — {b}")
                    else:
                        bullets.append(f"- {' '.join(cells[:-1])} — {cells[-1]}")
                return "\n".join(bullets)

            text = re.sub(r"<table\b[^>]*>.*?</table>", _toc_table_to_bullets, text, flags=re.I | re.S)

        # Cas 1bis : Découpe les rubriques concaténées sur une même ligne (`### 2. Titre 24 #### 2.1. Sous-titre 24`)
        text = re.sub(r"(?<=\S)[ \t]+(?=#{2,6}\s+)", "\n", text)

        # Cas 2 : Lignes avec points de conduite (`....`, `……`, `. . .`) ou colonnes espacées
        toc_title_re = re.compile(
            r"^(?:#{1,6}\s*)?(?:\*{1,2})?(?:sommaire|table\s+des\s+mati[èe]res|table\s+of\s+contents|contents|inhalt|liste\s+des\s+(?:figures|tableaux))(?:\*{1,2})?\s*:?$",
            re.I,
        )
        dots_sep_re = re.compile(
            r"^([ \t]*)(?:[-*•■]\s*|#{1,6}\s*)?(.+?)\s*(?:\.{2,}|(?:\.\s+){2,}\.?|…+|·{2,}|(?:·\s+){2,})\s*(\d{1,4}|[ivxlcdm]{1,6}|(?:Doc\.\s*)?[A-Z]\s*\d[\d\s–—-]*)\s*$",
            re.I,
        )
        spaced_folio_re = re.compile(
            r"^([ \t]*)(?:[-*•■]\s*|#{1,6}\s*)?([^\n]+?\S)[ \t]{2,}(\d{1,4}|[ivxlcdm]{1,6})\s*$",
            re.I,
        )
        out_lines: list[str] = []
        raw_lines = text.splitlines()
        standalone_folio_re = re.compile(r"^(?:\d{1,4}|[ivxlcdm]{1,6})$", re.I)
        idx_l = 0
        while idx_l < len(raw_lines):
            raw_ln = raw_lines[idx_l]
            s = raw_ln.strip()
            if not s or re.fullmatch(r"[-*_]{3,}|#{1,6}", s):
                if out_lines and out_lines[-1] != "":
                    out_lines.append("")
                idx_l += 1
                continue
            if idx_l <= 3 and toc_title_re.match(s):
                clean_t = re.sub(r"^[#*\s]+|[*:\s]+$", "", s)
                out_lines.append(f"# {clean_t}")
                idx_l += 1
                continue
            # Cas LightOnOCR-3 multi-lignes (`## Notations\n13` ou `## Notations\n\n 13`)
            m_h = re.match(r"^(#{2,6})\s+(.+?)\s*$", s)
            if m_h and not re.search(r"[—–-]\s*\d+\s*$", m_h.group(2)):
                nxt_idx = idx_l + 1
                while nxt_idx < len(raw_lines) and not raw_lines[nxt_idx].strip():
                    nxt_idx += 1
                if nxt_idx < len(raw_lines):
                    nxt_s = raw_lines[nxt_idx].strip()
                    if standalone_folio_re.match(nxt_s):
                        lvl = max(0, len(m_h.group(1)) - 2)
                        indent_h = "  " * min(lvl, 3)
                        out_lines.append(f"{indent_h}- {m_h.group(2).strip(' .-–—')} — {nxt_s}")
                        idx_l = nxt_idx + 1
                        continue
            m_dot = dots_sep_re.match(raw_ln)
            if m_dot:
                indent, label, folio = m_dot.group(1), m_dot.group(2).strip(" .-–—"), m_dot.group(3).strip()
                if label:
                    out_lines.append(f"{indent}- {label} — {folio}")
                    idx_l += 1
                    continue
            m_sp = spaced_folio_re.match(raw_ln)
            if m_sp and not s.startswith("|"):
                indent, label, folio = m_sp.group(1), m_sp.group(2).strip(" .-–—"), m_sp.group(3).strip()
                if label and len(label) >= 3:
                    out_lines.append(f"{indent}- {label} — {folio}")
                    idx_l += 1
                    continue
            # Retire les `#` sur les rubriques de sommaire comportant déjà `— N`
            m_hdr_item = re.match(r"^(#{1,6})\s+(.+?\s+[—–-]\s+(?:\d{1,4}|[ivxlcdm]{1,6}))\s*$", s, re.I)
            if m_hdr_item:
                lvl = max(0, len(m_hdr_item.group(1)) - 2)
                indent_h = "  " * min(lvl, 3)
                out_lines.append(f"{indent_h}- {m_hdr_item.group(2)}")
                idx_l += 1
                continue
            # Cas LightOnOCR-3 sur une ligne (`### 2. Les traducteurs... 24` ou `#### 2.1. TUSHT 24`)
            m_hdr_folio = re.match(r"^(#{2,6})\s+(.+?)\s+(\d{1,4}|[ivxlcdm]{1,6})\s*$", s, re.I)
            if m_hdr_folio:
                h_lbl = m_hdr_folio.group(2).strip(" .-–—")
                h_fol = m_hdr_folio.group(3).strip()
                is_year = h_fol.isdigit() and 1900 <= int(h_fol) <= 2099
                is_std_tail = bool(re.search(r"(?:ISO|EN|NF|ASTM|IEC|DIN)\s*$", h_lbl, re.I))
                if h_lbl and len(h_lbl) >= 3 and not is_year and not is_std_tail:
                    lvl = max(0, len(m_hdr_folio.group(1)) - 2)
                    indent_h = "  " * min(lvl, 3)
                    out_lines.append(f"{indent_h}- {h_lbl} — {h_fol}")
                    idx_l += 1
                    continue
            out_lines.append(raw_ln)
            idx_l += 1
        return re.sub(r"\n{3,}", "\n\n", "\n".join(out_lines)).strip("\n")

    @staticmethod
    def adapt_lighton_header_output(raw_text: str) -> str:
        """Applique le contrat `HEADER_BAND_PROMPT` sur une sortie LightOnOCR-3 (1 seule ligne brute propre)."""
        text = strip_lighton_grounding_tags(raw_text)
        if not text:
            return ""
        text = re.sub(r"<[^>]+>", " ", text)
        lines = [re.sub(r"^[#>*\s-]+|\*+$", "", ln).strip() for ln in text.splitlines() if ln.strip()]
        return re.sub(r"\s+", " ", " ".join(l for l in lines if l)).strip()

    @staticmethod
    def wrap_bare_latex_blocks(text: str) -> str:
        """Enveloppe en `$$...$$` les équations LaTeX nues émises sans délimiteurs par LightOnOCR-3."""
        if not text or ("\\" not in text and "_{" not in text and "^{" not in text):
            return text
        strong_math_re = re.compile(
            r"\\(?:frac|dfrac|tfrac|vec|overrightarrow|nabla|partial|sum|int|iint|oint|sqrt|approx|equiv|propto|"
            r"left\s*[(\[{|]|begin\{(?:aligned|align\*?|array|pmatrix|bmatrix|vmatrix|cases|equation\*?|gather\*?)\})"
        )
        greek_sym_re = re.compile(
            r"\\(?:alpha|beta|gamma|delta|epsilon|varepsilon|zeta|eta|theta|vartheta|iota|kappa|lambda|mu|nu|xi|pi|"
            r"rho|sigma|tau|phi|varphi|chi|psi|omega|Gamma|Delta|Theta|Lambda|Pi|Sigma|Phi|Psi|Omega|"
            r"cdot|times|pm|mp|leq|geq|neq|infty)\b"
        )
        braced_sub_re = re.compile(r"[A-Za-z0-9)\]]_\{[^{}]+\}|\^\{[^{}]+\}")
        simple_sub_re = re.compile(r"\b[A-Za-z]_[A-Za-z0-9]\b")
        trail_text_prose_re = re.compile(r"^([^$\n]{2,120}?)\s*\\text\{([^{}]{10,})\}\s*$")
        env_start_re = re.compile(
            r"\\begin\{(aligned|align\*?|array|pmatrix|bmatrix|vmatrix|cases|equation\*?|gather\*?)\}"
        )
        env_end_re = re.compile(
            r"\\end\{(aligned|align\*?|array|pmatrix|bmatrix|vmatrix|cases|equation\*?|gather\*?)\}"
        )
        math_cont_re = re.compile(
            r"(?:\\[A-Za-z]+|^\s*[=+\-±≤≥≈<>]|\\\\|\s&\s|\b\w+_\{\w+\}|\^\{|\\left|\\right)"
        )

        def _prose_word_count(ln: str) -> int:
            # Retire les commandes LaTeX (et leurs arguments textuels courts) avant de compter les mots de prose
            stripped = re.sub(r"\\(?:text|mathrm|operatorname|mathbf|mathcal|mathit)\s*\{[^{}]*\}", " ", ln)
            stripped = re.sub(r"\\[A-Za-z]+(?:\s*\{[^{}]*\})?", " ", stripped)
            return len(re.findall(r"\b[A-Za-zÀ-ÿ]{4,}\b", stripped))

        def _is_bare_algebraic_eq(s: str) -> bool:
            if "=" not in s or len(s) > 180 or _prose_word_count(s) > 2:
                return False
            if re.match(r"^[-*•]\s+", s):
                return False
            has_latex_syntax = ("\\" in s) or bool(braced_sub_re.search(s))
            if not has_latex_syntax:
                return False
            cues = (
                len(greek_sym_re.findall(s))
                + len(braced_sub_re.findall(s))
                + len(simple_sub_re.findall(s))
            )
            return cues >= 2

        def _fix_non_math_chunk(chunk: str) -> str:
            has_any_candidate = (
                bool(strong_math_re.search(chunk))
                or ("\\text{" in chunk)
                or bool(greek_sym_re.search(chunk))
                or bool(braced_sub_re.search(chunk))
            )
            if not has_any_candidate:
                return chunk
            lines = chunk.splitlines()
            out: list[str] = []
            i = 0
            n = len(lines)
            while i < n:
                ln = lines[i]
                s = ln.strip()
                if not s or s.startswith(("#", "|", ">", "```", "<table", "<tr")):
                    out.append(ln)
                    i += 1
                    continue

                # Cas 0 : formule nue suivie de prose longue piégée dans `\text{...}`
                # (ex: `G_s = p_{atm} \text{ dans le liquide, la relation (III.2) devient :}`)
                m_tr = trail_text_prose_re.match(s)
                if m_tr:
                    math_pref = m_tr.group(1).strip()
                    prose_tail = m_tr.group(2).strip()
                    prose_words_tail = re.findall(r"\b[A-Za-zÀ-ÿ]{3,}\b", prose_tail)
                    pref_has_math = bool(
                        "=" in math_pref
                        or braced_sub_re.search(math_pref)
                        or simple_sub_re.search(math_pref)
                        or strong_math_re.search(math_pref)
                        or greek_sym_re.search(math_pref)
                    )
                    if len(prose_words_tail) >= 4 and pref_has_math and _prose_word_count(math_pref) <= 2:
                        out.append(f"${math_pref}$ {prose_tail}")
                        i += 1
                        continue

                # Cas 1 : bloc multi-lignes avec `\begin{...}` ou `\left\{` / `\left[` suivi d'un environnement
                starts_env = bool(env_start_re.search(s))
                starts_left_group = bool(re.search(r"\\left\s*(?:\\\{|\[)\s*$", s)) and (
                    i + 1 < n and bool(env_start_re.search(lines[i + 1]) or math_cont_re.search(lines[i + 1]))
                )
                if (starts_env or starts_left_group) and _prose_word_count(s) <= 4:
                    buf = [s]
                    depth = len(env_start_re.findall(s)) - len(env_end_re.findall(s))
                    left_bal = len(re.findall(r"\\left\b", s)) - len(re.findall(r"\\right\b", s))
                    j = i + 1
                    while j < n and len(buf) < 30:
                        ns = lines[j].strip()
                        if not ns:
                            if depth <= 0 and left_bal <= 0:
                                break
                            j += 1
                            continue
                        if depth <= 0 and left_bal <= 0 and not math_cont_re.search(ns):
                            break
                        if depth <= 0 and left_bal <= 0 and _prose_word_count(ns) >= 5:
                            break
                        buf.append(ns)
                        depth += len(env_start_re.findall(ns)) - len(env_end_re.findall(ns))
                        left_bal += len(re.findall(r"\\left\b", ns)) - len(re.findall(r"\\right\b", ns))
                        j += 1
                        if depth <= 0 and left_bal <= 0 and env_end_re.search(ns):
                            # Vérifie si la ligne suivante prolonge l'équation (ex: `\right.`)
                            if j < n and re.match(r"^\\right\b", lines[j].strip()):
                                continue
                            break
                    out.append("$$\n" + "\n".join(buf) + "\n$$")
                    i = j
                    continue

                # Cas 2 : équation isolée sur une ligne sans `$` (ex: `V_{cal}(\theta) = \frac{...}` ou `V = V_c + u_{LC} S_c + V_{cal}(\theta)`)
                if (
                    (strong_math_re.search(s) and _prose_word_count(s) <= 4 and not re.match(r"^[-*•]\s+", s))
                    or _is_bare_algebraic_eq(s)
                ):
                    out.append(f"$${s}$$")
                    i += 1
                    continue

                out.append(ln)
                i += 1
            return "\n".join(out)

        parts = re.split(r"(\$\$.*?\$\$|\$[^$\n]+\$)", text, flags=re.DOTALL)
        for idx in range(0, len(parts), 2):
            parts[idx] = _fix_non_math_chunk(parts[idx])
        return "".join(parts)

    @staticmethod
    def adapt_lighton_formula_output(raw_text: str) -> str:
        """Applique le contrat `FORMULA_REGION_PROMPT` sur une sortie LightOnOCR-3 (`$$...$$` + `\\tag{...}`)."""
        text = strip_lighton_grounding_tags(raw_text)
        if not text:
            return ""
        text = normalize_latex_constructs(text)
        if "$" not in text:
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            math_cue = bool(re.search(r"(?:\\(?:frac|sum|int|sqrt|partial|overrightarrow|vec|mathrm|text|alpha|beta|gamma|delta|sigma|omega|nabla|cdot|times|begin\{)|=|\^|_)", text))
            if lines and len(lines) <= 25 and math_cue:
                if len(lines) == 1 or not any("\\begin{" in ln for ln in lines):
                    joined = " ".join(lines) if len(lines) <= 3 else "\n".join(lines)
                else:
                    joined = "\n".join(lines)
                m_eq_num = re.search(r"\s+\(([IVX]{1,5}[.-]\d+[a-z]?|\d+(?:\.\d+)*[a-z]?)\)\s*$", joined)
                if m_eq_num:
                    body = joined[: m_eq_num.start()].strip()
                    return f"$${body} \\tag{{{m_eq_num.group(1)}}}$$"
                return f"$${joined}$$"
        return wrap_bare_latex_blocks(text)

# Alias rétro-compatibles vers les méthodes de classe
strip_publisher_footers = TextCleaner.strip_publisher_footers
wrap_orphan_html_table_tags = TextCleaner.wrap_orphan_html_table_tags
_strip_latex_vphantom = TextCleaner._strip_latex_vphantom
normalize_latex_constructs = TextCleaner.normalize_latex_constructs
replace_html_sup_sub = TextCleaner.replace_html_sup_sub
strip_hallucinated_emojis = TextCleaner.strip_hallucinated_emojis
repair_equation_crop = TextCleaner.repair_equation_crop
fix_cnd_ocr_typos = TextCleaner.fix_cnd_ocr_typos
clean_md = TextCleaner.clean_md
restore_hyphenated_isbn = TextCleaner.restore_hyphenated_isbn
ensure_caption_callout = TextCleaner.ensure_caption_callout
has_latex_spacing_loop = TextCleaner.has_latex_spacing_loop
has_loop = TextCleaner.has_loop
has_dot_leader_loop = TextCleaner.has_dot_leader_loop
incomplete_figure_output = TextCleaner.incomplete_figure_output
is_empty_ocr_comment = TextCleaner.is_empty_ocr_comment
merge_zoom_repair_text = TextCleaner.merge_zoom_repair_text
has_french_accent_drift = TextCleaner.has_french_accent_drift
is_blank_image = TextCleaner.is_blank_image
_heading_level_for_num = TextCleaner._heading_level_for_num
normalize_headings = TextCleaner.normalize_headings
split_markdown_by_headings = TextCleaner.split_markdown_by_headings
parse_lighton_grounding_blocks = TextCleaner.parse_lighton_grounding_blocks
strip_lighton_grounding_tags = TextCleaner.strip_lighton_grounding_tags
adapt_lighton_toc_output = TextCleaner.adapt_lighton_toc_output
adapt_lighton_header_output = TextCleaner.adapt_lighton_header_output
wrap_bare_latex_blocks = TextCleaner.wrap_bare_latex_blocks
adapt_lighton_formula_output = TextCleaner.adapt_lighton_formula_output

__all__ = [
    "TextCleaner",
    "_TOC_LEADER_LINE_RE",
    "_UNIT_OR_MONTH_PREFIX_RE",
    "_PICTOGRAPHIC_EMOJI_RE",
    "_LIGHTON_GROUNDING_TAG_RE",
    "strip_publisher_footers",
    "wrap_orphan_html_table_tags",
    "_strip_latex_vphantom",
    "normalize_latex_constructs",
    "replace_html_sup_sub",
    "strip_hallucinated_emojis",
    "repair_equation_crop",
    "fix_cnd_ocr_typos",
    "clean_md",
    "restore_hyphenated_isbn",
    "ensure_caption_callout",
    "has_latex_spacing_loop",
    "has_loop",
    "has_dot_leader_loop",
    "incomplete_figure_output",
    "is_empty_ocr_comment",
    "merge_zoom_repair_text",
    "has_french_accent_drift",
    "is_blank_image",
    "_heading_level_for_num",
    "normalize_headings",
    "split_markdown_by_headings",
    "parse_lighton_grounding_blocks",
    "strip_lighton_grounding_tags",
    "adapt_lighton_toc_output",
    "adapt_lighton_header_output",
    "wrap_bare_latex_blocks",
    "adapt_lighton_formula_output",
]
