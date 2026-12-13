"""Assemblage du document JSON/Markdown validé, métadonnées normatives CND et 11 hard gates QA."""

import re
import unicodedata
from typing import Literal

from .cleaning import (
    _heading_level_for_num,
    ensure_caption_callout,
    has_dot_leader_loop,
    has_french_accent_drift,
    has_latex_spacing_loop,
    has_loop,
    is_empty_ocr_comment,
    normalize_headings,
    restore_hyphenated_isbn,
    split_markdown_by_headings,
    strip_publisher_footers,
)
from .config import MODEL_ID, SCHEMA_VERSION
from .figures import FIGURE_PROMPT_LEAK_RE
from .layout_router import is_toc_block_text, restore_toc_folios, split_mixed_toc_and_prose
from .models import _containment, _union_box
from .pdf_signals import extract_numeric_tokens, extract_pdf_captions_from_words
from .prompts import LATEX_CMD_NOISE_RE
from .tables import (
    TABLE_BAND_ROW_RE,
    detect_native_table_row_shift,
    detect_table_subcolumn_shift,
    record_table_structure,
)
from .taxonomy import (
    BAD_COVER_TITLE_RE,
    CHAPTER_ROOT_RE,
    CND_CONTEXT_NORM_RE,
    CND_METHOD_PATTERNS_NORM,
    COL_START_NORM_RE,
    COPYRIGHT_YEAR_ISO_RE,
    EXACT_BIBLIO_H1_RE,
    FIG_REF_RE,
    FR_STOPWORDS_RE,
    GENERIC_SECTION_TITLE_RE,
    NON_TECH_PROMO_RE,
    NORM_EXTRACT_RE,
    PT_FALSE_POSITIVE_RE,
    ROMAN_MAP,
    STRICT_NORM_RE,
    TAB_REF_RE,
    TOP_UNNUMBERED_H1_RE,
    WORD_RE,
    _CND_ACRONYM_SET,
    _CND_PARENS_ACR_RE,
    _CND_SLASH_ACR_RE,
    _CND_STAND_ACR_RE,
    _ISO_9712_ACRONYM_MAP,
    _ISO_9712_LIST_RE,
    _ISO_9712_TOKEN_RE,
    _REF_ID_PAT,
    is_probable_running_footer,
    slugify_doc_id,
    strip_accents,
)

HEADER_SOURCE_STANDARD_RE = re.compile(
    r"\b("
    r"(?:(?:BS|NF|DIN|UNE|UNI|NBN|SNV|ÖNORM|CSA)\s+)?(?:(?:EN|prEN|ENV|CR|FD|XP)\s+)?ISO(?:/(?:TS|TR|DIS|PAS|IEC|CEI))?\s*\d+(?:-\d+)?(?:\s*:\s*\d{4}(?:-\d{2})?)?"
    r"|(?:(?:BS|NF|DIN)\s+)?(?:EN|prEN|ENV)\s*\d{3,5}(?:-\d+)*(?:\s*:\s*\d{4}(?:-\d{2})?)?"
    r"|NF\s+[A-Z]{1,3}\s*\d{2,5}(?:[.-]\d+)*(?:\s*:\s*\d{4}(?:-\d{2})?)?"
    r"|ASTM\s+[A-Z]\s*\d{2,5}[M]?(?:-\d{2,4})?"
    r"|ASME\s+(?:BPVC(?:\s+Section\s+[IVX]+)?|[A-Z0-9.-]+)"
    r"|RCC-M(?:\s*:\s*\d{4})?"
    r")\b",
    re.I,
)

HEADER_SECONDARY_SOURCE_RE = re.compile(
    r"\b("
    r"(?:Doc\.\s+)?[MR]\s+\d\s+\d{3}"
    r"|(?:[ÉE]mission\s*acoustique|Thermographie(?:\s*infrarouge)?|Ultrasons|Radiographie|Magn[ée]toscopie|Ressuage|Courants\s+de\s+Foucault|[ÉE]tanch[ée]it[ée])\s*(?:\|\s*)?Niveau\s*[123]"
    r")\b",
    re.I,
)

_ALGORITHM_TITLE_RE = re.compile(r"^Algorith(?:m|me)\s+\d+\b", re.I)

_QCM_CHOICE_LINE_RE = re.compile(r"^\s*-\s*\[[ xX]\]\s*([A-Ea-e])[.)/](?:\s|$)")

class DocumentBuilder:
    """Assemble le document structuré final, enrichit les métadonnées CND et exécute les 11 hard gates QA."""

    @staticmethod
    def format_standard_code(raw: str) -> str:
        s = re.sub(r"\s+", " ", raw).strip()
        s = re.sub(r"\b(prEN|ENV|EN|ISO|CEI|IEC|DIN|ASTM)(\d)", r"\1 \2", s)
        return s

    @staticmethod
    def _normalize_spaced_header_text(hdr: str) -> str:
        """Reconstruit les codes de normes éclatés lettre-par-lettre (`I S O 2 0 4 8 4 : 2 0 1 7` -> `ISO 20484:2017`)."""
        s = (hdr or "").replace("\ufeff", " ").strip()
        if not s:
            return ""
        s = re.sub(
            r"\bI\s+S\s+O(?:\s*/\s*([A-Z](?:\s+[A-Z]){1,2}))?\s+((?:\d\s+){2,5}\d(?:\s*-\s*(?:\d\s*)+)?(?:\s*:\s*(?:\d\s*){4})?)",
            lambda m: (
                "ISO"
                + (f"/{re.sub(r'\\s+', '', m.group(1))}" if m.group(1) else "")
                + " "
                + re.sub(r"\s+", "", m.group(2))
            ),
            s,
            flags=re.I,
        )
        return re.sub(r"\s+", " ", s).strip()

    @staticmethod
    def extract_source_standard_from_header(hdr: str) -> str | None:
        """Extrait la norme mère et son édition (ex: `BS EN ISO 17635:2016`, `ISO 20484:2017`) depuis un en-tête courant."""
        cleaned = _normalize_spaced_header_text(hdr)
        cleaned = COPYRIGHT_YEAR_ISO_RE.sub(" ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if not cleaned:
            return None
        cands: list[str] = []
        for raw in HEADER_SOURCE_STANDARD_RE.findall(cleaned):
            c = format_standard_code(raw)
            c = re.sub(r"\s*:\s*", ":", c).strip()
            if c:
                cands.append(c)
        if cands:
            return max(cands, key=lambda c: (1 if ":" in c else 0, len(c)))
        sec_hits = [re.sub(r"\s+", " ", r).strip() for r in HEADER_SECONDARY_SOURCE_RE.findall(cleaned) if r.strip()]
        if not sec_hits:
            return None
        best_sec = max(sec_hits, key=len)
        best_sec = re.sub(r"\s*\|\s*", " ", best_sec)
        best_sec = re.sub(r"(?i)([ée]mission)(acoustique)", r"\1 \2", best_sec)
        best_sec = re.sub(r"(?i)(thermographie)(infrarouge)", r"\1 \2", best_sec)
        best_sec = re.sub(r"(?i)(niveau)\s*([123])\b", r"\1 \2", best_sec)
        return re.sub(r"\s+", " ", best_sec).strip()

    @staticmethod
    def extract_standards_cited(text: str) -> list[str]:
        """Extrait les codes de normes cités en excluant les mentions de copyright `© ISO 2016`."""
        cleaned = COPYRIGHT_YEAR_ISO_RE.sub(" ", text)
        return sorted({format_standard_code(s) for s in NORM_EXTRACT_RE.findall(cleaned)})

    @staticmethod
    def _detect_uppercase_cnd_acronyms(text: str, norm_text: str) -> list[str]:
        hits: set[str] = set()
        for m in _CND_PARENS_ACR_RE.finditer(text):
            for tok in _CND_STAND_ACR_RE.findall(m.group(0)):
                hits.add(tok)
        for m in _CND_SLASH_ACR_RE.finditer(text):
            hits.add(m.group(1))
            hits.add(m.group(2))

        # Liste explicite d'acronymes ISO 9712 ensemble (ex: AT, ET, LT, RT, UT, TT ou MT, PT, ST, VT)
        for m in _ISO_9712_LIST_RE.finditer(text):
            seq = m.group(0)
            toks = _ISO_9712_TOKEN_RE.findall(seq)
            if len(set(toks)) >= 2 and (
                any(t in _CND_ACRONYM_SET for t in toks) or bool(re.search(r"[,;/|]", seq))
            ):
                for tok in toks:
                    mapped = _ISO_9712_ACRONYM_MAP.get(tok, tok)
                    hits.add(mapped)

        raw_acrs = _CND_STAND_ACR_RE.findall(text)
        if len(set(raw_acrs)) >= 2 or (raw_acrs and CND_CONTEXT_NORM_RE.search(norm_text)):
            for tok in raw_acrs:
                if tok in _CND_ACRONYM_SET:
                    hits.add(tok)
        return sorted(hits)

    @staticmethod
    def infer_cnd_methods(
        text: str,
        section_path: list[str],
        block_type: str,
        page_is_non_technical: bool = False,
    ) -> list[str]:
        if block_type in ("toc", "bibliography"):
            return []

        def match_on_norm(norm_txt: str, orig_txt: str | None = None) -> list[str]:
            pt_clean = PT_FALSE_POSITIVE_RE.sub(" ", norm_txt)
            found: list[str] = []
            for code, pat in CND_METHOD_PATTERNS_NORM.items():
                target = pt_clean if code == "PT" else norm_txt
                if pat.search(target):
                    found.append(code)
            if "LT" not in found and re.search(r"\betancheite\b", norm_txt) and CND_CONTEXT_NORM_RE.search(norm_txt):
                found.append("LT")
            if orig_txt:
                for acr in _detect_uppercase_cnd_acronyms(orig_txt, norm_txt):
                    if acr not in found:
                        found.append(acr)
            return found

        if block_type == "figure_asset":
            if not text.strip():
                return []
            return match_on_norm(strip_accents(text).lower(), text)

        norm_text = strip_accents(text).lower()
        direct = match_on_norm(norm_text, text)

        if page_is_non_technical or NON_TECH_PROMO_RE.search(norm_text):
            return direct
        if direct or block_type == "normative_ref":
            return direct

        norm_sec = strip_accents(" ".join(section_path)).lower()
        return match_on_norm(norm_sec)

    @staticmethod
    def infer_block_type(kind: str, content: str, section_path: list[str]) -> str:
        if kind == "toc" or is_toc_block_text(content):
            return "toc"
        if kind == "picture":
            return "figure_asset"

        norm_hits = len(NORM_EXTRACT_RE.findall(COPYRIGHT_YEAR_ISO_RE.sub(" ", content)))
        norm_list_lines = len(
            re.findall(
                r"^(?:[-*•|]\s*)?(?:NF\s|prEN\s?|Pr\s*ENV\s|ENV\s|FD\s*CR\s|XP\s+[A-Z]|A\s*0[459][.-]|ISO\s|EN\s|ASTM|ASME|DIN\s|[DE]\s*\d{3,4}-\d{2})",
                content,
                flags=re.MULTILINE | re.IGNORECASE,
            )
        )
        bib_refs = len(re.findall(r"^(?:[-*•]\s*)?\[(?:[A-Za-z]{2,}\d{2}[a-z]?|\d+)\]", content, flags=re.MULTILINE))
        author_proc_refs = len(
            re.findall(r"^[A-ZÉÈÊÀÂÎÔÛÇ]{2,}(?:\s+[A-ZÉÈÊÀÂÎÔÛÇ-]+)*\s*\([A-Z]\.", content, flags=re.MULTILINE)
        )

        h1_root = section_path[0] if section_path else ""
        is_exact_biblio_h1 = bool(EXACT_BIBLIO_H1_RE.match(h1_root))

        has_md_pipe_table = bool(re.search(r"(?m)^\|[^\n]+\|[ \t]*\n\|(?:[ \t]*:?-{2,}:?[ \t]*\|)+[ \t]*$", content))
        is_fig_caption_txt = bool(re.match(rf"^>\s*\*\*(?:Figures?|Figs?\.?)\s+{_REF_ID_PAT}", content, flags=re.I) and len(content) < 380)
        starts_numbered_heading = bool(re.match(r"^\s*#{1,6}\s+(?:\d+(?:\.\d+)*|[IVX]{1,5}\.\d+)\b", content))

        if is_fig_caption_txt:
            return "figure_caption"
        if bib_refs >= 2 or author_proc_refs >= 1 or (is_exact_biblio_h1 and not has_md_pipe_table and not starts_numbered_heading):
            return "bibliography"
        if (
            (has_md_pipe_table and norm_hits >= 1)
            or norm_list_lines >= 3
            or bool(re.search(r"(?im)^#{1,3}\s+(?:normalisation|normes)\b", content))
        ):
            return "normative_ref"
        if has_md_pipe_table:
            return "table"

        sec_str = strip_accents(h1_root).lower()
        if re.match(r"^(?:\d+\.?\s+)?(?:normalisation|normes)\b", sec_str):
            if "$$" not in content and not starts_numbered_heading and (norm_hits >= 1 or len(WORD_RE.findall(content)) < 25):
                return "normative_ref"
        return "body"

    @staticmethod
    def _parse_sec_tuple(heading_txt: str, section_stack: dict[int, str] | None = None) -> tuple[str, tuple[int, ...]] | None:
        """Extrait (namespace, tuple_numérique) pour le contrôle de monotonicité (chapitres, romains, annexes A.1)."""
        m_chap = re.match(
            r"^(chapitre|chapter|partie|part|annexes?|annex|anhang|appendix)\s+([IVXLCDM]+\b|\d+\b|[A-Z](?=\s|$|[:–—.(]))",
            heading_txt,
            re.I,
        )
        if m_chap:
            kind_lbl = m_chap.group(1).lower()
            ns = "annexe" if kind_lbl.startswith(("annex", "anhang", "appendix")) else "chap"
            raw_n = m_chap.group(2).upper()
            if raw_n in ROMAN_MAP:
                val = ROMAN_MAP[raw_n]
            elif raw_n.isdigit():
                val = int(raw_n)
            elif len(raw_n) == 1 and raw_n.isalpha():
                val = ord(raw_n) - ord("A") + 1
            else:
                val = None
            return (ns, (val,)) if val is not None else None

        m_num = re.match(r"^(A\d+|[IVX]{1,5}|[A-Z]|\d+)((?:\.\d+)*)\.?\s+", heading_txt)
        if not m_num:
            return None
        head, rest = m_num.group(1), m_num.group(2)
        tail = tuple(int(x) for x in rest.lstrip(".").split(".")) if rest else ()

        if head.startswith("A") and len(head) >= 2 and head[1:].isdigit():
            return (f"annex_{head}", tail)
        if len(head) == 1 and head.isalpha() and tail:
            if head == "I" and (not section_stack or not re.match(r"^(?:annexes?|annex|anhang|appendix)\s+I\b", section_stack.get(1, ""), re.I)):
                return ("roman_sec", (1, *tail))
            return (f"annex_{head}", tail)
        if head.upper() in ROMAN_MAP:
            return ("roman_sec", (ROMAN_MAP[head.upper()], *tail))
        if head.isdigit():
            return ("arabic_sec", (int(head), *tail))
        return None

    @staticmethod
    def _clean_single_line_author(raw: str) -> str:
        line = raw.splitlines()[0].strip()
        line = re.sub(r"^(?:[-*•]\s*)", "", line).strip("* ").rstrip(".,;:")
        if not line or len(line) > 60 or len(line.split()) > 5 or BAD_COVER_TITLE_RE.search(line):
            return ""
        return line

    @staticmethod
    def _is_non_cover_heading(cand: str) -> bool:
        return bool(
            BAD_COVER_TITLE_RE.search(cand)
            or GENERIC_SECTION_TITLE_RE.match(cand)
            or EXACT_BIBLIO_H1_RE.match(cand)
            or _ALGORITHM_TITLE_RE.match(cand)
        )

    @staticmethod
    def _extract_cover_title_and_author(
        cover_pages_segs: list[list[str]],
        fallback_title: str,
    ) -> tuple[str, str]:
        doc_title = fallback_title
        doc_author = ""

        # 1. Privilégie les titres `#`/`##` sur p. 1..3 (en ignorant bandeaux, Algorithm N, biblio et titres génériques)
        heading_candidates: list[str] = []
        for segs in cover_pages_segs:
            for seg in segs:
                headings_in_seg = [
                    (len(m.group(1)), m.group(2).strip().strip("*").strip())
                    for m in re.finditer(r"^(#{1,2})\s+(.+)$", seg, flags=re.MULTILINE)
                ]
                for idx_h, (lvl, cand) in enumerate(headings_in_seg):
                    if len(cand) >= 6 and not _is_non_cover_heading(cand):
                        if (
                            lvl == 1
                            and idx_h + 1 < len(headings_in_seg)
                            and headings_in_seg[idx_h + 1][0] == 2
                            and not _is_non_cover_heading(headings_in_seg[idx_h + 1][1])
                            and len(cand) + len(headings_in_seg[idx_h + 1][1]) <= 200
                        ):
                            cand = f"{cand} — {headings_in_seg[idx_h + 1][1]}"
                        heading_candidates.append(cand)
            if heading_candidates:
                doc_title = heading_candidates[0][:220].strip()
                break

        if doc_title == fallback_title:
            for segs in cover_pages_segs:
                found_line = ""
                for seg in segs[:6]:
                    if is_toc_block_text(seg):
                        continue
                    for raw_ln in seg.splitlines():
                        raw_s = raw_ln.strip()
                        if raw_s.startswith(("- ", "* ", "• ", "|")) or re.search(r"\s[—–-]\s*(?:\d+|[ivxlcdm]+)\s*$", raw_s, re.I):
                            continue
                        ln = re.sub(r"\s+", " ", raw_s.strip("*#")).strip()
                        if (
                            15 <= len(ln) <= 220
                            and not ln[0].islower()
                            and not (ln.endswith(".") and len(ln.split()) > 10)
                            and not _is_non_cover_heading(ln)
                            and not ln.lower().startswith(("par ", "hal ", "http", "submitted", "©", "copyright", "management centre"))
                            and not re.search(r"all\s+rights\s+reserved", ln, re.I)
                            and sum(1 for c in ln if c.isalpha()) >= 10
                        ):
                            found_line = ln
                            break
                    if found_line:
                        break
                if found_line:
                    doc_title = found_line[:220].strip()
                    break

        # 2. Recherche de l'auteur (espaces horizontaux [ \t]+ uniquement)
        full_cover = "\n\n".join(s for segs in cover_pages_segs[:2] for s in segs[:6])
        name_pat = r"([A-ZÉÈÊÀÂÎÔÛÇ][A-Za-zÀ-ÿ'’-]+(?:[ \t]+[A-ZÉÈÊÀÂÎÔÛÇ][A-Za-zÀ-ÿ'’-]+){1,3})"
        patterns_author = [
            rf"(?im)^(?:pr[ée]sent[ée]e?(?:[ \t]+et[ \t]+soutenue(?:[ \t]+publiquement)?)?[ \t]+)?par[ \t]*:?[ \t]*\n{{0,2}}[ \t]*(?:[-*•][ \t]*)?\*{{0,2}}{name_pat}\*{{0,2}}[ \t]*$",
            rf"(?m)^{name_pat}[ \t]*\n+(?:To[ \t]+cite[ \t]+this[ \t]+version\b)",
            rf"(?m)^To[ \t]+cite[ \t]+this[ \t]+version[ \t]*:[ \t]*\n+{name_pat}\.",
        ]
        for pat in patterns_author:
            m_a = re.search(pat, full_cover)
            if m_a:
                cand_a = _clean_single_line_author(m_a.group(1))
                if cand_a:
                    doc_author = cand_a
                    break

        return doc_title, doc_author

    @staticmethod
    def _clause_language(text: str) -> str | None:
        """Indice prudent pour les versions parallèles de clauses en anglais, français ou allemand."""
        tokens = set(re.findall(r"[^\W\d_]+", text.casefold()))
        markers = {
            "en": {"the", "and", "of", "for", "with", "shall", "this", "are", "from"},
            "fr": {"les", "des", "pour", "dans", "une", "du", "aux", "avec", "est"},
            "de": {"der", "die", "das", "und", "für", "den", "dem", "mit", "von"},
        }
        scores = sorted((len(tokens & words), lang) for lang, words in markers.items())
        best, lang = scores[-1]
        return lang if best >= 2 and best - scores[-2][0] >= 2 else None

    @staticmethod
    def _strip_header_folio_prefix(hdr: str) -> str:
        """Retire un éventuel numéro de page en préfixe d'en-tête de chapitre (`100 CHAPITRE 6...` -> `CHAPITRE 6...`)."""
        h = re.sub(r"\s+", " ", (hdr or "").strip())
        return re.sub(
            r"^\d{1,4}\s+(?=(?:CHAPITRE|CHAPTER|PARTIE|PART|ANNEXE|ANNEX|ANHANG|APPENDIX)\b)",
            "",
            h,
            flags=re.I,
        ).strip()

    @staticmethod
    def _running_header_doc_sig(hdr: str) -> str:
        """Signature canonique d'un en-tête courant (code norme ISO, chapitre/annexe, ou titre document)."""
        h = _strip_header_folio_prefix(hdr)
        if not h:
            return ""
        m_iso = re.search(r"\b(?:(?:BS|NF|DIN)\s*)?(?:EN\s*)?(ISO(?:/[A-Z]+)?\s+\d{3,5}(?:-\d+)*)\b", h, re.I)
        if m_iso:
            return re.sub(r"\s+", " ", m_iso.group(1).upper())
        m_ch = CHAPTER_ROOT_RE.match(h)
        if m_ch:
            return strip_accents(m_ch.group(0)).casefold()
        words_h = [w for w in re.findall(r"[A-Za-zÀ-ÿ0-9]{2,}", strip_accents(h).casefold())]
        return " ".join(words_h[:5]) if words_h else ""

    @staticmethod
    def merge_consecutive_qcm_choice_blocks(items: list[dict]) -> list[dict]:
        """Fusionne en un seul bloc les choix QCM consécutifs (ex: A/B + C/D ou a/b + c/d) sous une même question."""
        if len(items) < 2:
            return items

        def _choice_letters(blk: dict) -> list[str]:
            if blk.get("kind") != "text":
                return []
            lns = [ln.strip() for ln in (blk.get("content") or "").splitlines() if ln.strip()]
            if not lns:
                return []
            letters: list[str] = []
            for ln in lns:
                m = _QCM_CHOICE_LINE_RE.match(ln)
                if not m:
                    return []
                letters.append(m.group(1).upper())
            return letters

        merged: list[dict] = []
        for it in items:
            cur_letters = _choice_letters(it)
            if cur_letters and merged:
                prev = merged[-1]
                prev_letters = _choice_letters(prev)
                if prev_letters and ord(cur_letters[0]) > ord(prev_letters[-1]):
                    pb = prev.get("bbox") or [0, 0, 0, 0]
                    cb = it.get("bbox") or [0, 0, 0, 0]
                    if len(pb) == 4 and len(cb) == 4:
                        y_gap = cb[1] - pb[3]
                        x_diff = abs(cb[0] - pb[0])
                        if -6.0 <= y_gap <= 48.0 and x_diff <= 40.0:
                            prev = dict(prev)
                            prev["content"] = prev["content"].rstrip() + "\n" + it["content"].lstrip()
                            prev["bbox"] = list(_union_box([tuple(pb), tuple(cb)]))
                            merged[-1] = prev
                            continue
            merged.append(it)
        return merged

    @staticmethod
    def _promote_page1_root_title_item(items: list[dict]) -> list[dict]:
        """Conserve `# ` sur le titre racine (`p001__b01`) quand Docling le classe en titre/en-tête multi-ligne sans `#`."""
        if not items:
            return items
        first_idx = next((idx for idx, it in enumerate(items) if it.get("kind") != "picture"), None)
        if first_idx is None:
            return items
        it = items[first_idx]
        if it.get("kind") != "text":
            return items
        content = (it.get("content") or "").strip()
        if not content or content.startswith(("#", "|", ">", "-", "*", "•", "$$")):
            return items
        em = it.get("extraction_meta") or {}
        d_lbl = str(em.get("docling_label") or "").lower()
        if d_lbl not in ("title", "section_header"):
            return items
        lns = [ln.strip().strip("*").strip() for ln in content.splitlines() if ln.strip()]
        joined = re.sub(r"\s+", " ", " ".join(lns)).strip()
        if (
            1 <= len(lns) <= 3
            and 10 <= len(joined) <= 180
            and not joined.endswith((".", "?", ";", ","))
            and not _is_non_cover_heading(joined)
            and not re.match(r"^\d{1,3}\.\s+", joined)
            and not is_toc_block_text(content)
        ):
            updated = dict(it)
            updated["content"] = f"# {joined}"
            out = list(items)
            out[first_idx] = updated
            return out
        return items

    @staticmethod
    def build_validated_document(
        doc_id: str,
        raw_doc_name: str,
        total_pages: int,
        raw_pages_blocks: dict[int, list[dict]],
        page_texts_clean: dict[int, str],
        vlm_alerts: list[str],
        timings: dict[str, float],
        page_words_clean: dict[int, list[tuple[float, float, float, float, str]]] | None = None,
        anchor_sources: dict[int, Literal["pymupdf", "docling_ocr", "none"]] | None = None,
        repair_counts: dict[int, int] | None = None,
        running_headers: dict[int, str] | None = None,
        page_non_blank: dict[int, bool] | None = None,
        repair_trace: list[dict] | None = None,
    ) -> tuple[dict, str, dict]:
        """Assemble le JSON validé Pydantic (doc_id <= 50 car.), exécute les Hard Gates unifiés (natifs + scans) et rend le Markdown."""
        from pydantic import BaseModel, Field

        doc_id = slugify_doc_id(doc_id)

        class CNDMetadata(BaseModel):
            source_standard: str | None = None
            methods: list[str] = Field(default_factory=list)
            standards_cited: list[str] = Field(default_factory=list)
            figure_refs: list[str] = Field(default_factory=list)
            table_refs: list[str] = Field(default_factory=list)

        class ContentBlock(BaseModel):
            block_id: str
            page_no: int
            order_in_page: int
            block_type: Literal["toc", "body", "table", "figure_asset", "figure_caption", "normative_ref", "bibliography"]
            bbox: list[float]
            section_path: list[str] = Field(default_factory=list)
            content: str = ""
            asset_path: str | None = None
            structured_data: dict | None = None
            extraction_meta: dict | None = None
            cnd_metadata: CNDMetadata = Field(default_factory=CNDMetadata)

        class PageRecord(BaseModel):
            page_no: int
            is_toc: bool = False
            source_standard: str | None = None
            anchor_source: Literal["pymupdf", "docling_ocr", "none"] = "pymupdf"
            vlm_crops: int = 0
            figures_saved: int = 0
            repair_actions: int = 0
            pdf_word_count: int = 0
            extracted_word_count: int = 0
            blocks: list[ContentBlock] = Field(default_factory=list)

        class QAReport(BaseModel):
            status: Literal["PASS", "WARN", "QUARANTINE"]
            hard_gates: dict[str, bool]
            blocking_errors: list[str] = Field(default_factory=list)
            warnings: list[str] = Field(default_factory=list)
            missing_normative_codes: list[str] = Field(default_factory=list)
            stats: dict[str, int | float] = Field(default_factory=dict)
            repair_trace: list[dict] = Field(default_factory=list)

        class DocumentRecord(BaseModel):
            schema_version: str = SCHEMA_VERSION
            doc_id: str
            title: str = ""
            author: str = ""
            extractor: str = f"pdf2md-extractor+{MODEL_ID}"
            total_pages: int
            qa: QAReport
            pages: list[PageRecord]

        # Pré-nettoyage : suppression pieds de page éditeur, callout légendes, ISBN tireté, fusion `par`+auteur et choix QCM
        empty_table_blocks_by_page: dict[int, int] = {}
        for pno in range(1, total_pages + 1):
            p_items = raw_pages_blocks.get(pno, [])
            merged_items: list[dict] = []
            idx_i = 0
            while idx_i < len(p_items):
                cur = dict(p_items[idx_i])
                if is_empty_ocr_comment(cur["content"]):
                    # Un document sur l'OCR peut lui-même citer cette consigne.
                    printed = " ".join(page_texts_clean.get(pno, "").casefold().split())
                    if " ".join(cur["content"].casefold().split()) not in printed:
                        vlm_alerts.append(f"Commentaire OCR écarté p.{pno} (bloc {idx_i + 1})")
                        cur["content"] = ""
                if cur["kind"] == "toc":
                    cur["content"] = restore_toc_folios(cur["content"], cur.get("toc_spans", []))
                if cur["kind"] != "picture":
                    cur["content"] = strip_publisher_footers(cur["content"], page_no=pno)
                    if cur["kind"] == "text":
                        cur_is_cap = (cur.get("extraction_meta") or {}).get("docling_label") == "caption"
                        cur["content"] = ensure_caption_callout(cur["content"], is_caption=cur_is_cap)
                        cur["content"] = restore_hyphenated_isbn(cur["content"], anchor_text=page_texts_clean.get(pno, ""))
                    if not cur["content"].strip():
                        if cur["kind"] == "table":
                            empty_table_blocks_by_page[pno] = empty_table_blocks_by_page.get(pno, 0) + 1
                        idx_i += 1
                        continue
                if (
                    pno in (1, 2)
                    and cur["kind"] == "text"
                    and re.fullmatch(r"par\s*:?", cur["content"].strip(), flags=re.I)
                    and idx_i + 1 < len(p_items)
                    and p_items[idx_i + 1]["kind"] == "text"
                ):
                    nxt = p_items[idx_i + 1]
                    nxt_txt = re.sub(r"^(?:[-*•]\s*)", "", nxt["content"].strip())
                    cur["content"] = f"par {nxt_txt}"
                    cur["bbox"] = list(_union_box([tuple(cur["bbox"]), tuple(nxt["bbox"])]))
                    merged_items.append(cur)
                    idx_i += 2
                    continue
                merged_items.append(cur)
                idx_i += 1
            merged_items = merge_consecutive_qcm_choice_blocks(merged_items)
            if pno == 1:
                merged_items = _promote_page1_root_title_item(merged_items)
            raw_pages_blocks[pno] = merged_items

        cover_pages_segs = [
            [normalize_headings(it["content"]) for it in raw_pages_blocks.get(pno, []) if it["kind"] not in ("picture", "toc")]
            for pno in range(1, min(4, total_pages + 1))
        ]
        doc_title, doc_author = _extract_cover_title_and_author(cover_pages_segs, raw_doc_name)
        norm_doc_title_cmp = re.sub(r"\W+", "", strip_accents(doc_title).lower())

        section_stack: dict[int, str] = {}
        pages_records: list[PageRecord] = []
        sec_nums_by_ns: dict[str, list[tuple[int, ...]]] = {}
        previous_clause = None
        translation_ns = None
        current_ns = "intro"
        last_hdr_sig = ""

        pdf_cap_line_re = re.compile(
            rf"^((?:Figures?|Figs?\.?|Tableaux?|Tables?|Tabellen?|Tabs?\.?)\s+{_REF_ID_PAT})\s*[:–—-]\s*(.{{6,}})$",
            re.I,
        )

        _STALE_BIB_NORM_ROOT_RE = re.compile(
            r"^(?:\d+\.?\s+)?(?:normalisation|normes?|bibliographie|bibliography|r[ée]f[ée]rences?|ouvrages?|revues?|logiciels?|organisme|r[ée]glementation)\b",
            re.I,
        )

        for pno in range(1, total_pages + 1):
            hdr_raw = (running_headers or {}).get(pno, "")
            hdr_clean = _strip_header_folio_prefix(hdr_raw)
            hdr_sig = _running_header_doc_sig(hdr_raw)
            page_source_standard = extract_source_standard_from_header(hdr_raw)
            if running_headers is not None:
                if hdr_sig and last_hdr_sig and hdr_sig != last_hdr_sig:
                    section_stack = {}
                    previous_clause = None
                    translation_ns = None
                    current_ns = f"hdr_{pno}_{hdr_sig[:20]}"
                elif not hdr_sig and last_hdr_sig.startswith("ISO ") and bool(page_texts_clean.get(pno, "").strip()):
                    section_stack = {}
                    previous_clause = None
                    translation_ns = None
                    current_ns = f"hdr_{pno}_reset"
                if hdr_sig:
                    last_hdr_sig = hdr_sig
                if hdr_clean and CHAPTER_ROOT_RE.match(hdr_clean) and 1 not in section_stack:
                    section_stack[1] = hdr_clean

            # Règle P1.6 : ne jamais propager un état `bibliography` ou `normative_ref` à la page suivante
            if 1 in section_stack and (
                EXACT_BIBLIO_H1_RE.match(section_stack[1])
                or _STALE_BIB_NORM_ROOT_RE.match(strip_accents(section_stack[1]).casefold())
            ):
                section_stack = {k: v for k, v in section_stack.items() if k != 1}
                if not section_stack:
                    previous_clause = None
                    translation_ns = None

            items = raw_pages_blocks.get(pno, [])
            non_pic_items = [it for it in items if it["kind"] != "picture"]
            is_toc = bool(non_pic_items) and all(it["kind"] == "toc" for it in non_pic_items)

            raw_page_norm = strip_accents(" ".join(it["content"] for it in non_pic_items)).lower()
            has_qcm_or_eq = bool(re.search(r"(?:^|\n)\s*\d{1,3}\.\s+[A-Z]|\$\$", "\n".join(it["content"] for it in non_pic_items)))
            page_is_non_technical = bool(NON_TECH_PROMO_RE.search(raw_page_norm)) and not has_qcm_or_eq

            item_leading_nums: dict[int, int] = {}
            for idx_it, it in enumerate(items):
                if it["kind"] == "text":
                    lns = [l.strip() for l in it["content"].splitlines() if l.strip()]
                    if len(lns) == 1:
                        m_ln = re.match(r"^(\d{1,2})\.\s+\S", lns[0])
                        if m_ln:
                            item_leading_nums[idx_it] = int(m_ln.group(1))

            page_blocks: list[ContentBlock] = []
            block_counter = 0
            saw_bare_chapter_on_page = False

            for idx_it, it in enumerate(items):
                kind = it["kind"]
                raw_content = it["content"]

                has_adjacent_num_sibling = False
                if idx_it in item_leading_nums:
                    cur_n = item_leading_nums[idx_it]
                    for adj in (idx_it - 1, idx_it + 1):
                        if adj in item_leading_nums and abs(item_leading_nums[adj] - cur_n) == 1:
                            has_adjacent_num_sibling = True

                sub_parts: list[tuple[str, bool]] = []
                if kind == "text":
                    for part_txt, part_is_toc in split_mixed_toc_and_prose(raw_content):
                        if part_is_toc:
                            sub_parts.append((part_txt.strip(), True))
                        else:
                            non_empty_lns = [l for l in part_txt.splitlines() if l.strip()]
                            norm_c = normalize_headings(
                                part_txt,
                                is_standalone_block=(len(non_empty_lns) == 1),
                                allow_standalone_num=(not has_adjacent_num_sibling),
                            )
                            for s_seg in split_markdown_by_headings(norm_c):
                                sub_parts.append((s_seg, is_toc_block_text(s_seg)))
                elif kind == "toc":
                    mixed_parts = split_mixed_toc_and_prose(raw_content)
                    has_real_prose = pno == 1 and any(not pt_toc and len(WORD_RE.findall(pt)) >= 25 for pt, pt_toc in mixed_parts)
                    if has_real_prose:
                        is_toc = False
                        for part_txt, part_is_toc in mixed_parts:
                            sub_parts.append((normalize_headings(part_txt) if not part_is_toc else part_txt.strip(), part_is_toc))
                    else:
                        sub_parts = [(raw_content.strip(), True)]
                elif kind == "table" and not is_toc_block_text(raw_content) and any(
                    ln.strip() and not ln.strip().startswith(("|", ">")) for ln in raw_content.splitlines()
                ):
                    # Si un bloc `table` Docling contient des titres/clauses ISO avant/après un tableau (ISO-17635 p. 9, Iso-9712 p. 17)
                    norm_c = normalize_headings(raw_content)
                    for s_seg in split_markdown_by_headings(norm_c):
                        sub_parts.append((s_seg, is_toc_block_text(s_seg)))
                else:
                    sub_parts = [(raw_content, False)]

                raw_split_frags = (it.get("extraction_meta") or {}).get("_split_table_html_fragments") or []
                grid_sub_count = sum(1 for s_p, _ in sub_parts if "| ---" in s_p)
                split_tbl_idx = 0

                for seg, seg_forced_toc in sub_parts:
                    if kind != "picture" and not seg.strip():
                        continue

                    seg_is_toc = kind != "picture" and (is_toc or seg_forced_toc or is_toc_block_text(seg))
                    block_counter += 1

                    merged_unhashed_chap_sub = False
                    if (
                        not seg_is_toc
                        and saw_bare_chapter_on_page
                        and kind == "text"
                        and not seg.lstrip().startswith("#")
                        and 1 in section_stack
                    ):
                        seg_lines = [l.strip() for l in seg.splitlines() if l.strip()]
                        cand_sub = " ".join(seg_lines).strip()
                        if (
                            1 <= len(seg_lines) <= 2
                            and 4 <= len(cand_sub) <= 105
                            and not cand_sub.endswith(".")
                            and not re.match(r"^(?:see|voir|sommaire|table\s+des\s+mati[èe]res)\b", cand_sub, re.I)
                        ):
                            section_stack[1] = f"{section_stack[1]} : {cand_sub}"
                            seg = f"## {cand_sub}"
                            saw_bare_chapter_on_page = False
                            merged_unhashed_chap_sub = True

                    # Reset immédiat d'une racine `bibliography`/`normative_ref` dès qu'une figure apparaît
                    if kind == "picture" and 1 in section_stack and (
                        EXACT_BIBLIO_H1_RE.match(section_stack[1])
                        or _STALE_BIB_NORM_ROOT_RE.match(strip_accents(section_stack[1]).casefold())
                    ):
                        del section_stack[1]

                    if not seg_is_toc and not merged_unhashed_chap_sub and kind in ("text", "table", "toc"):
                        for m in re.finditer(r"^(#{1,6})\s+(.+)$", seg, flags=re.MULTILINE):
                            lvl = len(m.group(1))
                            heading_txt = m.group(2).strip()
                            if pno in (1, 2, 3) and BAD_COVER_TITLE_RE.search(heading_txt):
                                continue
                            if re.fullmatch(r"sommaire|table\s+des\s+mati[èe]res|contents|inhalt", heading_txt, flags=re.I):
                                continue

                            cand_cmp = re.sub(r"\W+", "", strip_accents(heading_txt).lower())
                            if pno <= 3 and total_pages > 10 and cand_cmp == norm_doc_title_cmp:
                                continue

                            is_chap_root = bool(CHAPTER_ROOT_RE.match(heading_txt))
                            is_top_unnumbered = bool(TOP_UNNUMBERED_H1_RE.match(heading_txt))
                            parsed_sec = _parse_sec_tuple(heading_txt, section_stack)

                            if (
                                lvl in (1, 2)
                                and saw_bare_chapter_on_page
                                and not is_chap_root
                                and parsed_sec is None
                                and not is_top_unnumbered
                                and 1 in section_stack
                            ):
                                section_stack[1] = f"{section_stack[1]} : {heading_txt}"
                                saw_bare_chapter_on_page = False
                                continue

                            if parsed_sec is not None and parsed_sec[0].startswith("annex_"):
                                annex_letter = parsed_sec[0].split("_")[1]
                                if 1 not in section_stack or not re.match(
                                    rf"^(?:annexes?|annex|anhang|appendix)\s+{annex_letter}\b", section_stack[1], re.I
                                ):
                                    section_stack = {1: f"Annex {annex_letter}"}
                                    current_ns = f"annex_root_{annex_letter}"
                                lvl = max(2, _heading_level_for_num(heading_txt.split()[0]))

                            if (
                                parsed_sec is not None
                                and parsed_sec[0] in ("arabic_sec", "roman_sec")
                                and 1 in section_stack
                                and _STALE_BIB_NORM_ROOT_RE.match(strip_accents(section_stack[1]).casefold())
                            ):
                                del section_stack[1]

                            has_active_root = 1 in section_stack and (
                                bool(CHAPTER_ROOT_RE.match(section_stack[1]))
                                or _parse_sec_tuple(section_stack[1], section_stack) is not None
                            )
                            if (
                                lvl == 1
                                and not is_chap_root
                                and parsed_sec is None
                                and has_active_root
                                and not is_top_unnumbered
                            ):
                                continue

                            if parsed_sec is not None and parsed_sec[0] == "arabic_sec" and len(parsed_sec[1]) == 1 and lvl == 1:
                                root = (pno, current_ns, parsed_sec[1])
                                language = _clause_language(seg[m.start():])
                                if previous_clause and root == previous_clause[0]:
                                    original_language = previous_clause[1]
                                    translation_ns = (
                                        f"{current_ns}:translation:{pno}:{parsed_sec[1][0]}:{language}"
                                        if language and original_language and language != original_language else None
                                    )
                                else:
                                    previous_clause = (root, language)
                                    translation_ns = None

                            if is_chap_root or (lvl == 1 and is_top_unnumbered):
                                lvl = 1
                                previous_clause = translation_ns = None
                                current_ns = f"root_{pno}_{heading_txt[:20]}"
                                bare_clean = re.sub(r"\s*\((?:normative|informative|informativ)\)\s*", "", heading_txt, flags=re.I)
                                saw_bare_chapter_on_page = is_chap_root and not re.search(r"[:–—-]", bare_clean)

                            if parsed_sec is not None and parsed_sec[0] in ("arabic_sec", "roman_sec") and lvl > 1:
                                for anc_k in [k for k in section_stack if k < lvl]:
                                    anc_p = _parse_sec_tuple(section_stack[anc_k], section_stack)
                                    if (
                                        anc_p is not None
                                        and anc_p[0] == parsed_sec[0]
                                        and anc_p[1]
                                        and parsed_sec[1]
                                        and anc_p[1][0] != parsed_sec[1][0]
                                    ):
                                        del section_stack[anc_k]

                            section_stack[lvl] = heading_txt
                            for deeper in [k for k in section_stack if k > lvl]:
                                del section_stack[deeper]

                            if parsed_sec is not None and not is_chap_root:
                                ns = translation_ns if parsed_sec[0] == "arabic_sec" and translation_ns else current_ns
                                ns_key = f"{ns}:{parsed_sec[0]}"
                                sec_nums_by_ns.setdefault(ns_key, []).append(parsed_sec[1])

                    sec_path = [section_stack[k] for k in sorted(section_stack)]
                    if kind == "formula":
                        eff_kind = "text"
                    elif kind in ("toc", "table") and not seg_is_toc and "| ---" not in seg:
                        eff_kind = "text"
                    else:
                        eff_kind = kind
                    btype = "toc" if seg_is_toc else infer_block_type(eff_kind, seg, sec_path)

                    standards = extract_standards_cited(seg) if btype != "toc" else []
                    fig_refs = sorted({f"Figure {re.sub(r'[–—-]', '.', n)}" for n in FIG_REF_RE.findall(seg)}) if btype != "toc" else []
                    tab_refs = sorted({f"Tableau {re.sub(r'[–—-]', '.', n)}" for n in TAB_REF_RE.findall(seg)}) if btype != "toc" else []
                    methods = infer_cnd_methods(seg, sec_path, btype, page_is_non_technical=page_is_non_technical)

                    blk_meta = dict(it.get("extraction_meta") or {}) if it.get("extraction_meta") is not None else None
                    if blk_meta is not None:
                        blk_meta.pop("_split_table_html_fragments", None)
                    has_md_grid = "| ---" in seg
                    if btype in ("table", "normative_ref") and has_md_grid:
                        if blk_meta is None:
                            blk_meta = {}
                        if not blk_meta.get("benchmark_table"):
                            frag_html = (
                                raw_split_frags[split_tbl_idx]
                                if (raw_split_frags and len(raw_split_frags) == grid_sub_count and split_tbl_idx < len(raw_split_frags))
                                else ""
                            )
                            tmp_tbl_blk = {"content": seg, "extraction_meta": blk_meta}
                            record_table_structure(tmp_tbl_blk, frag_html, enable_canonical_table_ir=True)
                        split_tbl_idx += 1
                    elif blk_meta is not None:
                        blk_meta.pop("benchmark_table", None)

                    page_blocks.append(
                        ContentBlock(
                            block_id=f"{doc_id}__p{pno:03d}__b{block_counter:02d}",
                            page_no=pno,
                            order_in_page=block_counter,
                            block_type=btype,
                            bbox=[round(c, 1) for c in it["bbox"]],
                            section_path=sec_path,
                            content=seg,
                            asset_path=it.get("asset_path"),
                            structured_data=it.get("structured_data"),
                            extraction_meta=blk_meta,
                            cnd_metadata=CNDMetadata(
                                source_standard=page_source_standard,
                                methods=methods,
                                standards_cited=standards,
                                figure_refs=fig_refs,
                                table_refs=tab_refs,
                            ),
                        )
                    )

            # Filet de sécurité : récupère toute légende explicite `Figure X – ...` présente dans les mots PDF (par colonne) mais omise par le VLM
            clean_p_txt = page_texts_clean.get(pno, "")
            p_words_clean = page_words_clean.get(pno, []) if page_words_clean else []
            if not is_toc and p_words_clean:
                pdf_caps = extract_pdf_captions_from_words(p_words_clean)
                inserted_cap = False
                for cap_ln, cap_bbox in pdf_caps:
                    m_cap = pdf_cap_line_re.match(cap_ln)
                    if not m_cap:
                        continue
                    cap_parts = re.split(r"\s+", m_cap.group(1).strip(), maxsplit=1)
                    kind_tok = r"(?:figures?|figs?\.?)" if cap_parts[0].lower().startswith("fig") else r"(?:tableaux?|tables?|tabellen?|tabs?\.?)"
                    id_tok = cap_parts[1] if len(cap_parts) > 1 else ""
                    id_tok_pat = re.escape(re.sub(r"[–—-]", ".", id_tok)).replace(r"\.", r"[.\-–—]")
                    cap_id_pat = rf"{kind_tok}\s*{id_tok_pat}"
                    cap_tail_words = [strip_accents(w).lower() for w in WORD_RE.findall(m_cap.group(2)) if len(w) >= 4][:5]

                    has_cap_already = False
                    for b in page_blocks:
                        bc = b.content or ""
                        if re.search(rf"(?:^|\*\*|>|#{{1,4}})\s*{cap_id_pat}\s*[:–—-]", bc, re.I | re.M):
                            has_cap_already = True
                            break
                        for m_id in re.finditer(rf"\b{cap_id_pat}\b", bc, re.I):
                            after_slice = strip_accents(bc[m_id.end() : m_id.end() + 95]).lower()
                            if cap_tail_words and (sum(1 for tw in cap_tail_words if tw in after_slice) / len(cap_tail_words)) >= 0.60:
                                has_cap_already = True
                                break
                        if has_cap_already:
                            break

                    if not has_cap_already:
                        is_fig_cap = cap_parts[0].lower().startswith("fig")
                        cap_md = f"> **{cap_ln}**"
                        cx0, cy0, cx1, cy1 = cap_bbox
                        ins_pos: int | None = None
                        if is_fig_cap:
                            best_dist = 1e9
                            for idx_b, b in enumerate(page_blocks):
                                if b.block_type == "figure_asset" and len(b.bbox) == 4:
                                    bx0, by0, bx1, by1 = b.bbox
                                    if min(bx1, cx1) <= max(bx0, cx0):
                                        continue
                                    if _containment(cap_bbox, tuple(b.bbox)) >= 0.8:
                                        ins_pos = idx_b + 1
                                        break
                                    if by0 <= cy0 and -20.0 <= cy0 - by1 <= 2 * (cy1 - cy0):
                                        dist = abs(cy0 - by1)
                                        if dist < best_dist:
                                            best_dist = dist
                                            ins_pos = idx_b + 1
                        if ins_pos is None:
                            for idx_b, b in enumerate(page_blocks):
                                if len(b.bbox) == 4:
                                    bx0, by0, bx1, _by1 = b.bbox
                                    if min(bx1, cx1) > max(bx0, cx0) and by0 >= cy0 - 4.0:
                                        ins_pos = idx_b
                                        break
                        anchor = page_blocks[ins_pos - 1] if ins_pos else None
                        if ins_pos == 0 and page_blocks:
                            anchor = page_blocks[0]
                        if ins_pos is None and page_blocks:
                            anchor = page_blocks[-1]
                        sec_now = list(anchor.section_path) if anchor else []
                        new_blk = ContentBlock(
                            block_id=f"{doc_id}__p{pno:03d}__b{block_counter + 1:02d}",
                            page_no=pno,
                            order_in_page=block_counter + 1,
                            block_type="figure_caption" if is_fig_cap else "body",
                            bbox=[round(float(c), 1) for c in cap_bbox],
                            section_path=sec_now,
                            content=cap_md,
                            asset_path=None,
                            cnd_metadata=CNDMetadata(
                                source_standard=page_source_standard,
                                methods=infer_cnd_methods(cap_md, sec_now, "figure_caption" if is_fig_cap else "body"),
                                standards_cited=extract_standards_cited(cap_md),
                                figure_refs=sorted({f"Figure {re.sub(r'[–—-]', '.', n)}" for n in FIG_REF_RE.findall(cap_md)}),
                                table_refs=sorted({f"Tableau {re.sub(r'[–—-]', '.', n)}" for n in TAB_REF_RE.findall(cap_md)}),
                            ),
                        )
                        if ins_pos is None:
                            page_blocks.append(new_blk)
                        else:
                            page_blocks.insert(ins_pos, new_blk)
                        inserted_cap = True

                if inserted_cap:
                    for seq_i, b in enumerate(page_blocks, 1):
                        b.order_in_page = seq_i
                        b.block_id = f"{doc_id}__p{pno:03d}__b{seq_i:02d}"
                    block_counter = len(page_blocks)

            # Héritage P2.8 : si un bloc tableau/normative_ref a `methods == []`, hérite de sa légende ou de `section_path`
            for idx_b, b in enumerate(page_blocks):
                if b.block_type in ("table", "normative_ref") and not b.cnd_metadata.methods:
                    inherited: list[str] = []
                    if idx_b > 0:
                        prev_b = page_blocks[idx_b - 1]
                        prev_em = prev_b.extraction_meta or {}
                        prev_is_tbl_cap = (
                            prev_em.get("docling_label") == "caption"
                            or bool(re.match(r"^>\s*\*\*(?:Tableaux?|Tables?|Tabellen?|Tabs?\.?)\b", prev_b.content.strip(), re.I))
                        )
                        if prev_is_tbl_cap and prev_b.cnd_metadata.methods:
                            inherited = list(prev_b.cnd_metadata.methods)
                    if not inherited and b.section_path:
                        inherited = infer_cnd_methods(" ".join(b.section_path), [], "body", page_is_non_technical=page_is_non_technical)
                    if inherited:
                        b.cnd_metadata.methods = sorted(set(inherited))

            non_fig_blocks = [b for b in page_blocks if b.block_type != "figure_asset"]
            if non_fig_blocks and all(b.block_type == "toc" for b in non_fig_blocks):
                is_toc = True

            pdf_wc = len(WORD_RE.findall(clean_p_txt))
            ext_wc = sum(
                len(WORD_RE.findall(LATEX_CMD_NOISE_RE.sub(" ", TABLE_BAND_ROW_RE.sub(" ", b.content))))
                for b in page_blocks
                if b.block_type != "figure_asset"
            )
            pages_records.append(
                PageRecord(
                    page_no=pno,
                    is_toc=is_toc,
                    source_standard=page_source_standard,
                    anchor_source=(anchor_sources or {}).get(pno, "pymupdf" if pdf_wc > 0 else "none"),
                    vlm_crops=sum(1 for it in items if it["kind"] != "picture" or it.get("figure_ocr") or it.get("structured_data") is not None),
                    figures_saved=sum(1 for it in items if it["kind"] == "picture"),
                    repair_actions=(repair_counts or {}).get(pno, 0),
                    pdf_word_count=pdf_wc,
                    extracted_word_count=ext_wc,
                    blocks=page_blocks,
                )
            )

        # --- Exécution des Hard Gates CND (natifs + scans via ancre unifiée) ---
        warnings = [
            alert for alert in vlm_alerts
            if alert.startswith(("Texte de figure ", "Commentaire OCR écarté "))
        ]
        blocking = [alert for alert in vlm_alerts if alert not in warnings]

        latex_ok = True
        loop_ok = True
        dot_loop_ok = True
        rowspan_ok = True
        norm_table_ok = True
        table_align_ok = True
        accents_ok = True

        for p in pages_records:
            p_words_qa = (page_words_clean or {}).get(p.page_no, [])
            for b in p.blocks:
                if b.block_type == "figure_asset":
                    sd_fig = b.structured_data if isinstance(b.structured_data, dict) else {}
                    fig_sum = str(sd_fig.get("summary") or "")
                    if fig_sum and FIGURE_PROMPT_LEAK_RE.search(fig_sum):
                        warnings.append(f"Fuite de consignes prompt dans résumé figure : {b.block_id}")
                    if b.content.replace(r"\$", "").count("$$") % 2 != 0 or has_latex_spacing_loop(b.content):
                        latex_ok = False
                        blocking.append(f"HARD GATE LaTeX déséquilibré ou boucle d'espacement : {b.block_id}")
                    continue
                if b.content.replace(r"\$", "").count("$$") % 2 != 0 or has_latex_spacing_loop(b.content):
                    latex_ok = False
                    blocking.append(f"HARD GATE LaTeX déséquilibré ou boucle d'espacement : {b.block_id}")

                if has_dot_leader_loop(b.content):
                    dot_loop_ok = False
                    loop_ok = False
                    blocking.append(f"HARD GATE boucle pointillés détectée : {b.block_id}")

                if b.block_type != "toc" and has_loop(b.content, is_toc=False):
                    loop_ok = False
                    blocking.append(f"HARD GATE boucle détectée : {b.block_id}")

                if b.block_type == "body" and has_french_accent_drift(b.content):
                    accents_ok = False
                    warnings.append(f"Dérive d'accents français (< 1.5%) : {b.block_id}")

                if b.block_type in ("table", "normative_ref") and "| ---" in b.content:
                    if p.anchor_source == "pymupdf" and p_words_qa and len(b.bbox) == 4:
                        if detect_native_table_row_shift(b.content, p_words_qa, tuple(b.bbox)):
                            table_align_ok = False
                            blocking.append(f"HARD GATE décalage vertical de lignes de tableau détecté : {b.block_id}")
                    subcol_issues = detect_table_subcolumn_shift(b.content)
                    if subcol_issues:
                        table_align_ok = False
                        blocking.append(
                            f"HARD GATE décalage de sous-colonnes dans tableau ({'; '.join(subcol_issues[:2])}) : {b.block_id}"
                        )
                    empty_first_col = len(re.findall(r"^\|\s*\|", b.content, flags=re.MULTILINE))
                    if empty_first_col >= 4:
                        rowspan_ok = False
                        warnings.append(f"Tableau avec {empty_first_col} cellules vides en col 1 : {b.block_id}")

                    tbl_lines = [l.strip() for l in b.content.splitlines() if l.strip().startswith("|")]
                    if len(tbl_lines) >= 3:
                        hdr_cells = [c.strip().lower() for c in tbl_lines[0].strip("|").split("|")]
                        date_cols = [i for i, h in enumerate(hdr_cells) if h in ("date", "année", "annee")]
                        multi_norm_rows = 0
                        date_overflow_rows = 0
                        for rline in tbl_lines[2:]:
                            if re.match(r"^\|?\s*:?-{2,}:?\s*\|", rline):
                                continue
                            cells = [c.strip() for c in rline.strip("|").split("|")]
                            if b.block_type == "normative_ref":
                                norm_cols = sum(1 for c in cells if COL_START_NORM_RE.match(c))
                                if norm_cols >= 2:
                                    multi_norm_rows += 1
                            for dc in date_cols:
                                if dc < len(cells) and len(cells[dc]) > 15:
                                    date_overflow_rows += 1
                        if multi_norm_rows >= 2:
                            norm_table_ok = False
                            blocking.append(
                                f"HARD GATE fusion horizontale de tableaux normatifs ({multi_norm_rows} lignes multi-normes) : {b.block_id}"
                            )
                        if date_overflow_rows >= 2:
                            norm_table_ok = False
                            blocking.append(
                                f"HARD GATE colonne Date invalide > 15 car. ({date_overflow_rows} lignes) : {b.block_id}"
                            )

        mono_ok = True
        for _, seq in sec_nums_by_ns.items():
            for prev, curr in zip(seq, seq[1:]):
                if curr < prev and curr[0] >= prev[0] - 1:
                    mono_ok = False
                    blocking.append(f"HARD GATE inversion sections : {'.'.join(map(str, prev))} -> {'.'.join(map(str, curr))}")

        def norm_key(s: str) -> str:
            s = s.replace("\xa0", " ")
            s = re.sub(r"[–—‑.]", "-", s.upper())
            s = re.sub(r"\s+", " ", s).strip()
            s = re.sub(r"\b(NF|PREN|EN|ISO|DIN|ASTM|XP)(\d)", r"\1 \2", s)
            return re.sub(r"\s+", " ", s)

        missing_norms: list[str] = []
        for p in pages_records:
            if p.is_toc:
                continue
            raw_p = COPYRIGHT_YEAR_ISO_RE.sub(" ", page_texts_clean.get(p.page_no, "").replace("\xa0", " "))
            raw_p = re.sub(r"\s+", " ", raw_p)
            ext_p = re.sub(r"\s+", " ", " ".join(b.content for b in p.blocks if b.content))
            pdf_norms_p = {norm_key(m.group(1)) for m in STRICT_NORM_RE.finditer(raw_p)}
            ext_norms_p = {norm_key(m.group(1)) for m in STRICT_NORM_RE.finditer(ext_p)}
            for mn in sorted(pdf_norms_p - ext_norms_p):
                missing_norms.append(f"p.{p.page_no}:{mn}")
        norm_recall_ok = len(missing_norms) == 0
        if not norm_recall_ok:
            blocking.append(f"HARD GATE normes manquantes par page ({len(missing_norms)}) : {', '.join(missing_norms[:10])}")

        coverage_ok = True
        numeric_recall_ok = True
        anchor_match_ok = True

        def _ascii_bigrams(txt: str) -> set[tuple[str, str]]:
            norm_t = unicodedata.normalize("NFKD", txt or "").encode("ascii", "ignore").decode().lower()
            toks = re.findall(r"[a-z]{3,}", norm_t)
            return set(zip(toks, toks[1:]))

        for p in pages_records:
            if p.is_toc:
                continue
            # Porte 14 : le contenu extrait doit appartenir à la page (couche native PyMuPDF).
            # Détecte un contenu étranger (sorties VLM décalées entre pages d'un lot GPU) : recouvrement
            # bigrammes ~0,00-0,06 sur pages contaminées vs 0,6-0,95 sur pages saines (1 faux positif / 554).
            if (anchor_sources or {}).get(p.page_no, "pymupdf" if p.pdf_word_count > 0 else "none") == "pymupdf":
                ref_txt_anchor = page_texts_clean.get(p.page_no, "")
                ref_bg = _ascii_bigrams(ref_txt_anchor)
                ext_bg = _ascii_bigrams(" ".join(b.content for b in p.blocks if b.content and b.block_type != "figure_asset"))
                if len(ref_bg) >= 40 and len(ext_bg) >= 20:
                    own_overlap = len(ext_bg & ref_bg) / len(ext_bg)
                    if own_overlap < 0.10:
                        # Bloquant seulement si la couche native est représentative ET lisible ; sinon simple alerte.
                        # (fr-bench 721 p. : bloque les 7 vraies contaminations, 0 faux positif ;
                        #  les scans OCRisés à couche invisible et les polices sans ToUnicode passent en WARN)
                        n_ref_tok = len(re.findall(
                            r"[a-z]{3,}",
                            unicodedata.normalize("NFKD", ref_txt_anchor).encode("ascii", "ignore").decode().lower(),
                        ))
                        lexical_ratio = n_ref_tok / max(1, len(ref_txt_anchor.split()))
                        representative = (
                            p.pdf_word_count >= 300
                            and p.pdf_word_count >= 0.5 * p.extracted_word_count
                            and lexical_ratio >= 0.4
                        )
                        if representative:
                            anchor_match_ok = False
                            blocking.append(
                                f"HARD GATE contenu étranger à la page p.{p.page_no} "
                                f"(recouvrement bigrammes avec la couche native = {own_overlap:.2f})"
                            )
                            print(
                                f"[QA][ALERT] {doc_id} p.{p.page_no} : contenu extrait étranger à la page "
                                f"(recouvrement {own_overlap:.2f}) — décalage VLM probable",
                                flush=True,
                            )
                        else:
                            warnings.append(
                                f"Page {p.page_no} : couche native partielle ou illisible, contrôle d'ancrage non concluant "
                                f"(recouvrement {own_overlap:.2f}, {p.pdf_word_count} mots natifs / {p.extracted_word_count} extraits)"
                            )
            p_words_qa = (page_words_clean or {}).get(p.page_no, [])
            fig_boxes_p = [
                tuple(b.bbox) for b in p.blocks
                if b.block_type == "figure_asset" and len(b.bbox) == 4
            ]
            if fig_boxes_p and p_words_qa:
                non_fig_words_p = [
                    w[4] for w in p_words_qa
                    if not any(_containment(w[:4], fb) >= 0.60 for fb in fig_boxes_p)
                ]
                ref_txt_p = " ".join(non_fig_words_p)
            else:
                ref_txt_p = page_texts_clean.get(p.page_no, "")
            ext_txt_p = " ".join(b.content for b in p.blocks if b.content)
            ref_nums = extract_numeric_tokens(ref_txt_p)
            if len(ref_nums) >= 10:
                ext_nums = extract_numeric_tokens(ext_txt_p)
                num_rec = len(ref_nums & ext_nums) / len(ref_nums)
                if num_rec < 0.50:
                    numeric_recall_ok = False
                    warnings.append(
                        f"Page {p.page_no} : rappel numérique faible ({len(ref_nums & ext_nums)}/{len(ref_nums)}, {num_rec:.2f})"
                    )

            if p.pdf_word_count < 100:
                continue
            ratio = p.extracted_word_count / p.pdf_word_count
            eq_blocks_on_page = sum(b.content.replace(r"\$", "").count("$$") // 2 for b in p.blocks if b.block_type != "figure_asset")
            low_thresh = 0.48 if p.figures_saved > 0 else 0.65
            high_thresh = 2.15 if eq_blocks_on_page >= 3 else 1.55
            if ratio < low_thresh:
                warnings.append(f"Page {p.page_no} : déficit mots ({p.extracted_word_count}/{p.pdf_word_count}, ratio={ratio:.2f})")
            elif ratio > high_thresh:
                coverage_ok = False
                blocking.append(
                    f"HARD GATE suspicion hallucination p.{p.page_no} ({p.extracted_word_count}/{p.pdf_word_count}, ratio={ratio:.2f})"
                )

        non_blank_extracted_ok = True
        for p in pages_records:
            page_has_visual_or_text = (
                bool((page_non_blank or {}).get(p.page_no, False))
                or p.pdf_word_count >= 15
            )
            if page_has_visual_or_text and p.extracted_word_count == 0 and p.figures_saved == 0:
                non_blank_extracted_ok = False
                blocking.append(
                    f"HARD GATE page non blanche sans contenu extrait : p.{p.page_no}"
                )

        # Porte 13 : aucun bloc `table` routé ne doit ressortir vide ni laisser une légende `Tableau X` orpheline
        tables_extracted_ok = True
        orphan_tbl_cap_re = re.compile(
            rf"^>\s*\*\*(?:Tableaux?|Tables?|Tabellen?|Tabs?\.?)\s+{_REF_ID_PAT}\b",
            re.I,
        )
        for p in pages_records:
            empty_cnt = empty_table_blocks_by_page.get(p.page_no, 0)
            if empty_cnt > 0:
                tables_extracted_ok = False
                blocking.append(
                    f"HARD GATE bloc tableau vide après extraction : p.{p.page_no} ({empty_cnt} tableau(x))"
                )
            if not p.is_toc:
                extracted_tbl_cnt = sum(1 for b in p.blocks if b.block_type in ("table", "normative_ref"))
                if extracted_tbl_cnt == 0 and empty_cnt == 0 and p.figures_saved == 0:
                    orphan_caps = [
                        b for b in p.blocks
                        if b.block_type == "body"
                        and orphan_tbl_cap_re.match(b.content.strip())
                        and (not b.bbox or len(b.bbox) < 4 or b.bbox[1] < 720.0)
                    ]
                    if orphan_caps:
                        tables_extracted_ok = False
                        blocking.append(
                            f"HARD GATE légende de tableau orpheline sans tableau extrait : p.{p.page_no}"
                        )

        hard_gates = {
            "latex_balanced": latex_ok,
            "no_loops": loop_ok,
            "dot_leader_loop_free": dot_loop_ok,
            "section_monotonicity": mono_ok,
            "normative_recall_per_page": norm_recall_ok,
            "normative_table_integrity": norm_table_ok,
            "no_hallucination_spike": coverage_ok,
            "table_rowspan_clean": rowspan_ok,
            "table_row_alignment_ok": table_align_ok,
            "french_accents_ok": accents_ok,
            "numeric_recall_ok": numeric_recall_ok,
            "non_blank_page_extracted": non_blank_extracted_ok,
            "tables_extracted_ok": tables_extracted_ok,
            "content_matches_anchor": anchor_match_ok,
        }
        status: Literal["PASS", "WARN", "QUARANTINE"] = (
            "QUARANTINE" if blocking else ("WARN" if warnings else "PASS")
        )

        figures_analyzed = sum(
            1 for p in pages_records for b in p.blocks
            if b.block_type == "figure_asset" and (b.structured_data is not None or bool(b.content.strip()))
        )
        qa = QAReport(
            status=status,
            hard_gates=hard_gates,
            blocking_errors=blocking,
            warnings=warnings,
            missing_normative_codes=missing_norms,
            stats={
                "total_pages": total_pages,
                "total_blocks": sum(len(p.blocks) for p in pages_records),
                "vlm_crops": sum(p.vlm_crops for p in pages_records),
                "figures_saved": sum(p.figures_saved for p in pages_records),
                "figures_analyzed": figures_analyzed,
                "repair_actions": sum(p.repair_actions for p in pages_records),
                **{k: round(v, 2) if isinstance(v, float) else v for k, v in timings.items()},
            },
            repair_trace=list(repair_trace or []),
        )

        doc_obj = DocumentRecord(
            doc_id=doc_id,
            title=doc_title,
            author=doc_author,
            total_pages=total_pages,
            qa=qa,
            pages=pages_records,
        )

        md_parts: list[str] = [f"# {doc_obj.title}"]
        if doc_obj.author:
            md_parts.append(f"*Auteur : {doc_obj.author}*")

        norm_doc_title = re.sub(r"\W+", "", strip_accents(doc_obj.title).lower())
        for p in doc_obj.pages:
            if p.is_toc:
                continue
            page_chunks: list[str] = []
            for b in p.blocks:
                if b.block_type == "toc":
                    continue
                if b.block_type == "figure_asset" and b.asset_path:
                    fig_md = f"![Figure p.{p.page_no}]({b.asset_path})"
                    if b.content.strip():
                        fig_lines = [l.rstrip() for l in b.content.splitlines() if l.strip()]
                        hdr_label = (
                            "Analyse visuelle structurée de la figure :"
                            if b.structured_data is not None
                            else "Contenu textuel de la figure :"
                        )
                        fig_md += f"\n\n> *{hdr_label}*\n" + "\n".join(f"> {l}" for l in fig_lines)
                    page_chunks.append(fig_md)
                elif b.content:
                    chunk_txt = b.content
                    if p.page_no == 1:
                        m_first_h1 = re.match(r"^#\s+([^\n]+)\n*", chunk_txt)
                        if m_first_h1:
                            cand_norm = re.sub(r"\W+", "", strip_accents(m_first_h1.group(1)).lower())
                            if cand_norm == norm_doc_title:
                                chunk_txt = chunk_txt[m_first_h1.end() :].strip()
                    if chunk_txt:
                        page_chunks.append(chunk_txt)
            if page_chunks:
                pg_marker = (
                    f"<!-- page: {p.page_no} | source_standard: {p.source_standard} -->"
                    if p.source_standard
                    else f"<!-- page: {p.page_no} -->"
                )
                md_parts.append(f"{pg_marker}\n\n" + "\n\n".join(page_chunks))

        final_md = re.sub(r"\n{3,}", "\n\n", "\n\n".join(md_parts)).strip() + "\n"
        return doc_obj.model_dump(), final_md, qa.model_dump()

# Alias rétro-compatibles vers les méthodes de classe
format_standard_code = DocumentBuilder.format_standard_code
_normalize_spaced_header_text = DocumentBuilder._normalize_spaced_header_text
extract_source_standard_from_header = DocumentBuilder.extract_source_standard_from_header
extract_standards_cited = DocumentBuilder.extract_standards_cited
_detect_uppercase_cnd_acronyms = DocumentBuilder._detect_uppercase_cnd_acronyms
infer_cnd_methods = DocumentBuilder.infer_cnd_methods
infer_block_type = DocumentBuilder.infer_block_type
_parse_sec_tuple = DocumentBuilder._parse_sec_tuple
_clean_single_line_author = DocumentBuilder._clean_single_line_author
_is_non_cover_heading = DocumentBuilder._is_non_cover_heading
_extract_cover_title_and_author = DocumentBuilder._extract_cover_title_and_author
_clause_language = DocumentBuilder._clause_language
_strip_header_folio_prefix = DocumentBuilder._strip_header_folio_prefix
_running_header_doc_sig = DocumentBuilder._running_header_doc_sig
merge_consecutive_qcm_choice_blocks = DocumentBuilder.merge_consecutive_qcm_choice_blocks
_promote_page1_root_title_item = DocumentBuilder._promote_page1_root_title_item
build_validated_document = DocumentBuilder.build_validated_document

__all__ = [
    "DocumentBuilder",
    "HEADER_SOURCE_STANDARD_RE",
    "HEADER_SECONDARY_SOURCE_RE",
    "_ALGORITHM_TITLE_RE",
    "_QCM_CHOICE_LINE_RE",
    "format_standard_code",
    "_normalize_spaced_header_text",
    "extract_source_standard_from_header",
    "extract_standards_cited",
    "_detect_uppercase_cnd_acronyms",
    "infer_cnd_methods",
    "infer_block_type",
    "_parse_sec_tuple",
    "_clean_single_line_author",
    "_is_non_cover_heading",
    "_extract_cover_title_and_author",
    "_clause_language",
    "_strip_header_folio_prefix",
    "_running_header_doc_sig",
    "merge_consecutive_qcm_choice_blocks",
    "_promote_page1_root_title_item",
    "build_validated_document",
]
