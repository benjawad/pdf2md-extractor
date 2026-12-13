"""Routage géométrique des régions, détection TOC, colonnes, sauvetage scans/figures, triage et audit de réparation."""

import math
import re
import unicodedata
from collections import Counter

from .cleaning import _TOC_LEADER_LINE_RE, has_dot_leader_loop
from .models import Region, RepairAction, _containment, _union_box
from .pdf_signals import (
    compute_band_ink_and_trim,
    compute_region_thumbnail_sig,
    extract_docling_page_signals,
    extract_numeric_tokens,
)
from .prompts import LATEX_CMD_NOISE_RE
from .tables import detect_table_subcolumn_shift
from .taxonomy import (
    CHAPTER_ROOT_RE,
    CND_PROTECTED_MARGIN_LINE_RE,
    COL_START_NORM_RE,
    COPYRIGHT_YEAR_ISO_RE,
    STRICT_NORM_RE,
    SUBSTANTIVE_BOTTOM_CONTENT_RE,
    TOC_LABELS,
    WORD_RE,
    strip_accents,
)

_TABULAR_CUE_LINE_RE = re.compile(
    r"(?:\b\d{1,2}:\d{2}(?::\d{2})?\b"
    r"|\b\d{2}/\d{2}/\d{2,4}\b"
    r"|\d+[.,]\d+\s*%"
    r"|(?:€|\$|£|CHF|k€|M€)"
    r"|\b\d+(?:[.,]\d+)?\s*(?:%|mm|cm|km|kg|mg|MPa|GPa|kPa|Hz|kHz|MHz|dB|°C|km/h)\b)",
    re.I,
)
_DECIMAL_VAL_RE = re.compile(r"(?<!\d)(?:\d+[.,]\d{1,4})(?!\.\d)")
_STANDALONE_NUM_RE = re.compile(r"(?<![A-Za-zÀ-ÿ\d.])\d+(?:[.,]\d+)?(?![A-Za-zÀ-ÿ\d.])")
_EXPLICIT_TOC_TITLE_RE = re.compile(
    r"^(?:table\s+des\s+mati[èe]res|table\s+of\s+contents|contents|sommaire|inhalt|inhaltsverzeichnis|liste\s+des\s+(?:figures|tableaux))$",
    re.I,
)

class LayoutRouter:
    """Transforme la mise en page Docling/PyMuPDF en régions prêtes pour le VLM et audite les réparations."""

    @staticmethod
    def is_short_form_dot_field(text: str, bbox: tuple[float, float, float, float] | None = None) -> bool:
        """Identifie un champ de formulaire court à pointillés (ex: Code postal ..... Téléphone .....) à ne pas promouvoir en `toc`."""
        lines = [l.strip() for l in (text or "").splitlines() if l.strip()]
        if bbox is not None:
            if (bbox[3] - bbox[1]) >= 52.0:
                return False
            return len(lines) <= 3
        if len(lines) <= 2 and not any(re.search(r"(?:^|\s|—)\s*(?:\d{1,3}|[ivxlcdm]{1,6})\s*$", l, re.I) for l in lines):
            return True
        return False

    @staticmethod
    def is_toc_block_text(text: str) -> bool:
        """Détecte un bloc de sommaire (points de conduite, liste hiérarchique, ou tableau ref/section)."""
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        if not lines:
            return False
        first_clean = re.sub(r"^[#>*\s-]+|\*+$", "", lines[0]).strip()
        if re.fullmatch(
            r"(?:sommaire|table\s+des\s+mati[èe]res|contents|inhalt|liste\s+des\s+figures|liste\s+des\s+tableaux)",
            first_clean,
            flags=re.I,
        ):
            return True

        # Sommaire rendu en tableau Markdown 2 colonnes (`| M 4 131 - 2 | 1. Techniques électromagnétiques |`)
        if "| ---" in text:
            tbl_rows = [l for l in lines if l.startswith("|") and not re.match(r"^\|\s*:?-{2,}:?\s*\|", l)]
            if len(tbl_rows) >= 4:
                ref_pat = re.compile(r"^(?:(?:Doc\.\s*)?[A-Z]\s*\d[\d\s–—-]*|[—–-]\s*\d+|\d{1,3})$", re.I)
                sec_pat = re.compile(r"^(?:\d+(?:\.\d+)*\.?\s+|pour\s+en\s+savoir\s+plus|objectifs|introduction|conclusion)", re.I)
                toc_rows = 0
                section_numbers = []
                for rl in tbl_rows:
                    cells = [c.strip() for c in rl.strip("|").split("|")]
                    if len(cells) == 2 and (
                        (ref_pat.match(cells[0]) and sec_pat.match(cells[1]))
                        or (ref_pat.match(cells[1]) and sec_pat.match(cells[0]))
                    ):
                        toc_rows += 1
                        label = cells[1] if ref_pat.fullmatch(cells[0]) else cells[0]
                        section = re.match(r"^(\d+(?:\.\d+)*)\.?\s+[^\W\d_]", label)
                        if section:
                            section_numbers.append(tuple(map(int, section[1].split("."))))
                if (toc_rows / len(tbl_rows)) >= 0.60 and any(len(n) > 1 for n in section_numbers) and all(
                    a < b for a, b in zip(section_numbers, section_numbers[1:])
                ):
                    return True

        dot_page = sum(1 for l in lines if _TOC_LEADER_LINE_RE.search(l))
        if dot_page >= 4 and (dot_page / len(lines)) >= 0.35:
            return True
        if len(lines) >= 3 and dot_page >= 2 and (dot_page / len(lines)) >= 0.65:
            return True
        if len(lines) >= 6:
            sec_page = sum(
                1
                for l in lines
                if re.match(r"^(?:#+\s*)?(?:[-*•]\s*)?(?:[IVX]{1,5}\.\d+|[A-Z]\.\d+|\d+(?:\.\d+)+)\b.*\s+\d{1,3}$", l)
            )
            if sec_page >= 5 and (sec_page / len(lines)) >= 0.55:
                return True
        return False

    @staticmethod
    def split_mixed_toc_and_prose(text: str) -> list[tuple[str, bool]]:
        """Sépare un chapeau/résumé en prose d'un sommaire à points de conduite dans un même bloc."""
        raw_lines = text.splitlines()
        total_dots = sum(1 for l in raw_lines if _TOC_LEADER_LINE_RE.search(l.strip()))
        if total_dots < 3:
            return [(text, is_toc_block_text(text))]

        tagged_lines: list[tuple[str, bool]] = []
        in_toc_zone = False
        for ln in raw_lines:
            s = ln.strip()
            if not s:
                tagged_lines.append((ln, in_toc_zone))
                continue
            is_dot = bool(_TOC_LEADER_LINE_RE.search(s))
            is_sommaire_hdr = bool(
                re.fullmatch(r"[#>*\s-]*(?:sommaire|table\s+des\s+mati[èe]res|contents|inhalt)[*\s:]*", s, re.I)
            )
            is_short_toc_cont = in_toc_zone and len(s) < 72 and not s.endswith(".") and not s.startswith("#")
            if is_dot or is_sommaire_hdr or is_short_toc_cont:
                in_toc_zone = True
                tagged_lines.append((ln, True))
            else:
                in_toc_zone = False
                tagged_lines.append((ln, False))

        grouped: list[tuple[list[str], bool]] = []
        for ln, is_t in tagged_lines:
            if grouped and grouped[-1][1] == is_t:
                grouped[-1][0].append(ln)
            else:
                grouped.append(([ln], is_t))

        out = [("\n".join(lns).strip(), is_t) for lns, is_t in grouped if "\n".join(lns).strip()]
        if any(t for _, t in out) and any(not t for _, t in out):
            return out
        return [(text, is_toc_block_text(text))]

    @staticmethod
    def visible_toc_spans(page) -> list[tuple]:
        """Positions horizontales et lignes de base du texte visible, sans charger les images."""
        spans = []
        for block in page.get_text("dict", flags=0)["blocks"]:
            for line in block.get("lines", []):
                if line["dir"][0] < 0.99:
                    continue
                for span in line["spans"]:
                    text = span["text"].strip()
                    if text and span.get("alpha", 255) and span.get("char_flags", 24) & 24:
                        spans.append((span["origin"][1], span["bbox"][0], span["bbox"][2], span["size"], text))
        return spans

    @staticmethod
    def restore_toc_folios(markdown: str, spans: list[tuple]) -> str:
        """Rétablit les destinations imprimées des puces dont le titre correspond exactement."""
        def title_key(label: str) -> str:
            label = unicodedata.normalize("NFKC", label).casefold().replace("’", "'")
            return " ".join(label.split())

        # Grouper par ligne de base. La hauteur des boîtes varie avec la police des pointillés.
        rows = []
        for span in sorted(spans):
            baseline = span[0]
            if not rows or baseline - rows[-1][0] > 0.30 * span[3]:
                rows.append((baseline, []))
            rows[-1][1].append(span)

        candidates = []
        for _, row in rows:
            row.sort(key=lambda w: w[1])
            text = " ".join(w[4] for w in row)
            match = re.fullmatch(r"(.+?)([.…·]{2,}\s*|…\s*|\s+)(\d{1,4}|[ivxlcdm]{1,8})", text.strip(), re.I)
            if not match:
                continue
            label, separator, folio = match.groups()
            if not any(c.isalpha() for c in label):
                continue
            # Sans pointillés, exiger un véritable espace de colonne avant le folio.
            if not separator.strip() and (row[-1][4] != folio or len(row) < 2
                                          or row[-1][1] - row[-2][2] < row[-1][3]):
                continue
            candidates.append((title_key(label), folio, row[-1][2]))

        destinations = {}
        destinations_no_num = {}
        for label, folio, right in candidates:
            if sum(abs(other_right - right) <= 4 for _, _, other_right in candidates) >= 3:
                destinations.setdefault(label, []).append(folio)
                stripped_num = re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", label).strip()
                if stripped_num and stripped_num != label:
                    destinations_no_num.setdefault(stripped_num, []).append(folio)
        lines = markdown.splitlines(keepends=True)
        entries = []
        for i, line in enumerate(lines):
            match = re.fullmatch(r"([ \t]*(?:[-*•]|#{1,6})[ \t]+)([^\r\n]+?)([ \t]*)(\r?\n)?", line)
            if match:
                body = match[2]
                # Ne duplique jamais un folio déjà présent (`— 76`) ni le titre principal `# TABLE DES MATIÈRES`
                if re.search(r"[—–-]\s*(?:\d{1,4}|[ivxlcdm]{1,6})\s*$", body, re.I):
                    continue
                if match[1].lstrip().startswith("# ") and re.fullmatch(
                    r"(?:sommaire|table\s+des\s+mati[èe]res|table\s+of\s+contents|contents|inhalt)",
                    body.strip(),
                    re.I,
                ):
                    continue
                label = re.sub(r"\*\*([^*]+)\*\*", r"\1", body)
                entries.append((i, match, title_key(label)))
        occurrences = Counter(key for _, _, key in entries)
        for i, match, key in entries:
            folios = destinations.get(key, [])
            if not folios:
                folios = destinations_no_num.get(key, [])
            if len(folios) == 1 and occurrences[key] == 1:
                lines[i] = f"{match[1]}{match[2]} — {folios[0]}{match[3]}{match[4] or ''}"
        return "".join(lines)

    @staticmethod
    def _has_tabular_data_cues(text: str) -> bool:
        """Détecte les indices forts d'un tableau de données (classement, budget, annuaire, stats) jamais TOC."""
        lines = [l.strip() for l in (text or "").splitlines() if l.strip()]
        if len(lines) < 4:
            return False
        cue_lines = 0
        multi_num_lines = 0
        for ln in lines:
            # Retire un éventuel numéro hiérarchique en début de ligne (ex: `1.2.3 Titre`) avant comptage
            body = re.sub(r"^\s*\d+(?:\.\d+)+\.?\s+", "", ln)
            if _TABULAR_CUE_LINE_RE.search(body):
                cue_lines += 1
                multi_num_lines += 1
                continue
            nums = _STANDALONE_NUM_RE.findall(body)
            if len(nums) >= 3:
                multi_num_lines += 1
                if _DECIMAL_VAL_RE.search(body):
                    cue_lines += 1
            elif len(nums) >= 2 and _DECIMAL_VAL_RE.search(body):
                cue_lines += 1
        n_lines = len(lines)
        if cue_lines >= 4 and (cue_lines / n_lines) >= 0.25:
            return True
        if multi_num_lines >= 5 and (multi_num_lines / n_lines) >= 0.30:
            return True
        return False

    @staticmethod
    def _is_toc_page(pymupdf_text: str, page_no: int) -> bool:
        """Détecte les tables des matières globales avec preuves positives (jamais sur tableaux numériques/classements)."""
        lines = [l.strip() for l in (pymupdf_text or "").splitlines() if l.strip()]
        if not lines:
            return False

        has_chapter_opener = any(CHAPTER_ROOT_RE.match(l) for l in lines[:5]) and any(
            re.fullmatch(r"sommaire", l, flags=re.I) for l in lines[:12]
        )
        if has_chapter_opener:
            return False

        # Garde-fou anti-faux-TOC : classements sportifs, budgets, inventaires, séries statistiques
        if _has_tabular_data_cues(pymupdf_text):
            return False

        dot_leaders = sum(1 for l in lines if _TOC_LEADER_LINE_RE.search(l))
        if dot_leaders >= 5 and (dot_leaders / len(lines)) >= 0.40:
            return True

        has_explicit_toc_title = any(
            _EXPLICIT_TOC_TITLE_RE.fullmatch(re.sub(r"^[#>*\s-]+|\*+$", "", l).strip())
            for l in lines[:6]
        )
        if len(lines) >= 5:
            def _ends_with_plausible_folio(ln: str) -> bool:
                if re.search(r"\(\d{4}\)\.?$", ln):
                    return False
                m_fol = re.search(r"(?:^|\s|\.)(\d{1,4}|[ivxlcdm]{1,6})\s*$", ln, re.I)
                if not m_fol:
                    return False
                tok = m_fol.group(1)
                if tok.isdigit():
                    val = int(tok)
                    if val <= 0 or val > 2500:
                        return False
                return True

            end_with_pno = sum(1 for l in lines if _ends_with_plausible_folio(l))
            has_sec_entries = sum(
                1
                for l in lines
                if re.match(
                    r"^(?:chapitre|chapter|partie|part|annexes?|annex|[IVX]{1,5}\.\d+|[A-Z]\.\d+|\d+\.\d+)\b",
                    l,
                    flags=re.I,
                )
            )
            if has_explicit_toc_title and (end_with_pno / len(lines)) >= 0.50:
                return True
            if has_sec_entries >= 4 and (end_with_pno / len(lines)) >= 0.65:
                return True

        return False

    @staticmethod
    def _rescue_uncovered_raster_figures(
        raw_by_page: dict[int, list[Region]],
        page_sizes: dict[int, tuple[float, float]],
        page_image_boxes: dict[int, list[tuple[float, float, float, float, int, int]]],
        page_words_clean: dict[int, list[tuple[float, float, float, float, str]]],
        scanned_pages: set[int],
    ) -> dict[int, list[Region]]:
        """
        Récupère les figures matricielles omises par Docling (ex: Leleux Figure C.3 p. 172)
        et regroupe les sous-panneaux côte à côte sans traverser de texte/légende intermédiaire.
        """
        out: dict[int, list[Region]] = {}
        for pno, regs in raw_by_page.items():
            if pno <= 1 or pno in scanned_pages:
                out[pno] = list(regs)
                continue
            pw, ph = page_sizes[pno]
            page_area = max(1.0, pw * ph)
            existing_media = [r.bbox for r in regs if r.kind in ("picture", "table")]
            p_words = page_words_clean.get(pno, [])

            candidates: list[tuple[float, float, float, float]] = []
            for x0, y0, x1, y1, px_w, px_h in page_image_boxes.get(pno, []):
                bw, bh = x1 - x0, y1 - y0
                if bw < 75.0 or bh < 50.0 or px_w < 120 or px_h < 80:
                    continue
                if y0 < 0.06 * ph or y1 > 0.91 * ph:
                    continue
                if (bw * bh) > 0.75 * page_area:
                    continue
                ibox = (x0, y0, x1, y1)
                if any(_containment(ibox, em) >= 0.45 for em in existing_media):
                    continue
                words_in = sum(1 for w in p_words if _containment(w[:4], ibox) >= 0.65)
                if words_in > 12:
                    continue
                candidates.append(ibox)

            clusters: list[tuple[float, float, float, float]] = []
            for box in sorted(candidates, key=lambda b: (b[1], b[0])):
                merged_flag = False
                for idx_c, cbox in enumerate(clusters):
                    x_gap = max(0.0, max(box[0], cbox[0]) - min(box[2], cbox[2]))
                    top, bottom = max(box[1], cbox[1]), min(box[3], cbox[3])
                    common_height = bottom - top
                    if common_height < 0.5 * min(box[3] - box[1], cbox[3] - cbox[1]):
                        continue
                    left_edge, right_edge = min(box[2], cbox[2]), max(box[0], cbox[0])
                    text_between = any(
                        left_edge < (w[0] + w[2]) / 2 < right_edge and top < (w[1] + w[3]) / 2 < bottom
                        for w in p_words
                    )
                    if x_gap <= 24.0 and not text_between:
                        clusters[idx_c] = _union_box([cbox, box])
                        merged_flag = True
                        break
                if not merged_flag:
                    clusters.append(box)

            out[pno] = list(regs) + [Region(page_no=pno, kind="picture", bbox=cb) for cb in clusters]
        return out

    @staticmethod
    def _filter_recurring_and_margin_pictures(
        raw_by_page: dict[int, list[Region]],
        page_sizes: dict[int, tuple[float, float]],
        scanned_pages: set[int] | None = None,
        page_pic_sigs: dict[tuple[int, tuple[float, float, float, float]], bytes] | None = None,
    ) -> dict[int, list[Region]]:
        """
        Ignore les logos de marge, les scans pleine page et les logos récurrents (>= 3 pages),
        tout en préservant les graphiques scientifiques distincts qui partagent une même zone géométrique.
        """
        scanned = scanned_pages or set()
        sigs = page_pic_sigs or {}

        pic_instances: list[tuple[int, tuple[float, float, float, float]]] = []
        for pno, regs in raw_by_page.items():
            pw, ph = page_sizes[pno]
            page_area = max(1.0, pw * ph)
            for r in regs:
                if r.kind == "picture":
                    area = (r.bbox[2] - r.bbox[0]) * (r.bbox[3] - r.bbox[1])
                    if area < 0.65 * page_area:
                        pic_instances.append((pno, r.bbox))

        def _sig_similar(s1: bytes, s2: bytes) -> bool:
            if not s1 or not s2 or len(s1) != len(s2):
                return False
            ink = sum(255 - min(a, b) for a, b in zip(s1, s2))
            return ink > 0 and sum(abs(a - b) for a, b in zip(s1, s2)) <= 0.05 * ink

        recurring_instances: set[tuple[int, tuple[float, float, float, float]]] = set()
        for pno, bb in pic_instances:
            pw, ph = page_sizes[pno]
            page_area = max(1.0, pw * ph)
            area = (bb[2] - bb[0]) * (bb[3] - bb[1])
            is_logo_sized = area < 0.08 * page_area or (bb[3] - bb[1]) < 0.10 * ph
            matches = [
                (op, obb)
                for op, obb in pic_instances
                if op != pno and max(abs(bb[k] - obb[k]) for k in range(4)) <= 5.0
            ]
            if len({op for op, _ in matches}) < 2:
                continue
            if is_logo_sized and (pno, bb) in sigs:
                cur_sig = sigs[(pno, bb)]
                sim_pages = {op for op, obb in matches if (op, obb) in sigs and _sig_similar(cur_sig, sigs[(op, obb)])}
                if len(sim_pages) >= 2:
                    recurring_instances.add((pno, bb))

        out: dict[int, list[Region]] = {}
        for pno, regs in raw_by_page.items():
            pw, ph = page_sizes[pno]
            page_area = max(1.0, pw * ph)
            kept: list[Region] = []
            for r in regs:
                if r.kind == "picture":
                    area = (r.bbox[2] - r.bbox[0]) * (r.bbox[3] - r.bbox[1])
                    if pno in scanned and area >= 0.65 * page_area:
                        continue
                    if r.bbox[1] >= 0.90 * ph or r.bbox[3] <= 0.08 * ph:
                        continue
                    if (pno, r.bbox) in recurring_instances:
                        continue
                kept.append(r)
            out[pno] = kept
        return out

    @staticmethod
    def _rescue_scanned_page_uncovered_bands(
        regs: list[Region],
        page,
        pno: int,
        page_w: float,
        page_h: float,
    ) -> list[Region]:
        """
        Sur une page scannée partiellement détectée par Docling (ex: ISO-6520-1 p. 18, 43, 44 ou 4e de couv.),
        récupère toute bande horizontale (>= 28 pt, encre sombre < 185 >= 0.005) non couverte jusqu'au bas utile (0.968 H).
        """
        if page is None or not regs:
            return regs
        lo, hi = 0.065 * page_h, 0.968 * page_h
        ivs = sorted(
            (max(lo, r.bbox[1]), min(hi, r.bbox[3]))
            for r in regs
            if r.bbox[3] > lo and r.bbox[1] < hi
        )
        merged: list[tuple[float, float]] = []
        for a, b in ivs:
            if merged and a <= merged[-1][1] + 2.0:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))

        gaps: list[tuple[float, float]] = []
        cur = lo
        for a, b in merged:
            if a - cur >= 28.0:
                gaps.append((cur, a))
            cur = max(cur, b)
        if hi - cur >= 28.0:
            gaps.append((cur, hi))

        extra: list[Region] = []
        for gy0, gy1 in gaps:
            ink, ty0, ty1 = compute_band_ink_and_trim(page, gy0, gy1)
            if (ty1 - ty0) >= 16.0 and ink >= 0.005:
                extra.append(Region(page_no=pno, kind="text", bbox=(0.0, ty0, page_w, ty1)))

        return sorted(regs + extra, key=lambda r: (r.bbox[1], r.bbox[0])) if extra else regs

    @staticmethod
    def _is_scanned_poster_or_cover_page(
        orig_regs: list[Region],
        page,
        page_w: float,
        page_h: float,
        page_words: list[tuple[float, float, float, float, str]],
    ) -> bool:
        """
        Détecte une page scannée de type couverture / 4e de couverture / affiche mono-colonne peu dense
        où Docling a manqué le bandeau titre haut ou le bloc bas (prix/ISBN/éditeur) alors que l'encre sombre
        y est présente. La lecture pleine page évite alors les coupures et faux crops sur fond illustré.
        """
        if not orig_regs or len(page_words) >= 220:
            return False
        if any(r.kind in ("table", "toc", "formula") for r in orig_regs):
            return False
        if any(r.kind == "picture" and r.subtype in ("chart", "flowchart", "schematic") for r in orig_regs):
            return False
        if _is_multi_column_page(orig_regs, page_w):
            return False

        min_y0 = min(r.bbox[1] for r in orig_regs)
        max_y1 = max(r.bbox[3] for r in orig_regs)
        missed_top = min_y0 >= 0.22 * page_h
        missed_bot = max_y1 <= 0.82 * page_h
        if not (missed_top or missed_bot):
            return False

        if page is None:
            return missed_top and missed_bot

        top_has_dark_ink = False
        if missed_top:
            ink_t, ty0, ty1 = compute_band_ink_and_trim(page, 0.05 * page_h, min_y0)
            top_has_dark_ink = (ty1 - ty0) >= 16.0 and ink_t >= 0.005

        bot_has_dark_ink = False
        if missed_bot:
            ink_b, by0, by1 = compute_band_ink_and_trim(page, max_y1, 0.97 * page_h)
            bot_has_dark_ink = (by1 - by0) >= 16.0 and ink_b >= 0.005

        return top_has_dark_ink or bot_has_dark_ink

    @staticmethod
    def _merge_same_line_fragments(regs: list[Region]) -> list[Region]:
        """Fusionne les fragments texte coupés horizontalement sur une même ligne (hors légendes isolées)."""
        if len(regs) < 2:
            return regs
        items = sorted(regs, key=lambda r: (round(r.bbox[1] / 4.0), r.bbox[0]))
        merged: list[Region] = []
        for r in items:
            if (
                merged
                and r.kind == "text"
                and merged[-1].kind == "text"
                and not r.separate_text
                and not merged[-1].separate_text
                and (r.bbox[3] - r.bbox[1]) <= 38.0
                and (merged[-1].bbox[3] - merged[-1].bbox[1]) <= 38.0
            ):
                prev = merged[-1]
                y_ov = min(prev.bbox[3], r.bbox[3]) - max(prev.bbox[1], r.bbox[1])
                min_h = max(1.0, min(prev.bbox[3] - prev.bbox[1], r.bbox[3] - r.bbox[1]))
                x_gap = r.bbox[0] - prev.bbox[2]
                if (y_ov / min_h >= 0.50 or abs(prev.bbox[1] - r.bbox[1]) <= 5.0) and -2.0 <= x_gap <= 8.5:
                    merged[-1] = Region(page_no=r.page_no, kind="text", bbox=_union_box([prev.bbox, r.bbox]))
                    continue
            merged.append(r)
        return merged

    @staticmethod
    def _merge_adjacent_captions(regs: list[Region]) -> list[Region]:
        """Fusionne les fragments verticaux d'une même légende multilingue/multi-lignes (`is_caption=True`, ex: Tabelle B.1 p. 24)."""
        if len(regs) < 2:
            return regs
        items = sorted(regs, key=lambda r: (r.bbox[1], r.bbox[0]))
        out: list[Region] = []
        for r in items:
            if (
                out
                and r.kind == "text"
                and r.is_caption
                and out[-1].kind == "text"
                and out[-1].is_caption
            ):
                prev = out[-1]
                v_gap = r.bbox[1] - prev.bbox[3]
                h_ov = min(prev.bbox[2], r.bbox[2]) - max(prev.bbox[0], r.bbox[0])
                if -4.0 <= v_gap <= 8.0 and h_ov > 15.0:
                    out[-1] = Region(
                        page_no=r.page_no,
                        kind="text",
                        bbox=_union_box([prev.bbox, r.bbox]),
                        is_caption=True,
                        docling_label="caption",
                    )
                    continue
            out.append(r)
        return out

    @staticmethod
    def _try_split_two_col_region(
        reg: Region,
        page_w: float,
        page_words: list[tuple[float, float, float, float, str]],
        page_drawings: list[dict],
    ) -> list[Region]:
        """Découpe verticale par gouttière centrale pour les doubles tableaux / colonnes fusionnés."""
        x0, y0, x1, y1 = reg.bbox
        if reg.separate_text or reg.kind not in ("table", "text") or (x1 - x0) <= 0.75 * page_w:
            return [reg]

        sub_words = [
            wd for wd in page_words
            if wd[3] > y0 + 2.0 and wd[1] < y1 - 2.0 and wd[2] > x0 and wd[0] < x1
        ]
        if len(sub_words) < 8:
            return [reg]

        lo, hi = 0.44 * page_w, 0.56 * page_w
        ivs = sorted((max(lo, wd[0]), min(hi, wd[2])) for wd in sub_words if wd[2] > lo and wd[0] < hi)
        merged_ivs: list[tuple[float, float]] = []
        for a, b in ivs:
            if merged_ivs and a <= merged_ivs[-1][1] + 0.5:
                merged_ivs[-1] = (merged_ivs[-1][0], max(merged_ivs[-1][1], b))
            else:
                merged_ivs.append((a, b))

        gaps: list[tuple[float, float, float]] = []
        cur = lo
        for a, b in merged_ivs:
            if a > cur:
                gaps.append((cur, a, a - cur))
            cur = max(cur, b)
        if hi > cur:
            gaps.append((cur, hi, hi - cur))

        best_gap = max(gaps, key=lambda g: g[2]) if gaps else (0.0, 0.0, 0.0)
        gx0, gx1, gw = best_gap
        if gw < 14.0:
            return [reg]

        h_by_y: dict[int, list[tuple[float, float]]] = {}
        for dr in page_drawings:
            r = dr.get("rect")
            if r and (y0 + 3.0) <= r.y0 and r.y1 <= (y1 - 3.0) and (r.y1 - r.y0) <= 4.0 and (r.x1 - r.x0) >= 8.0:
                yk = int(round(r.y0))
                h_by_y.setdefault(yk, []).append((float(r.x0), float(r.x1)))
        for segs in h_by_y.values():
            segs.sort()
            m_segs: list[tuple[float, float]] = []
            for a, b in segs:
                if m_segs and a <= m_segs[-1][1] + 3.0:
                    m_segs[-1] = (m_segs[-1][0], max(m_segs[-1][1], b))
                else:
                    m_segs.append((a, b))
            if any(a < gx0 - 8.0 and b > gx1 + 8.0 for a, b in m_segs):
                return [reg]

        left_w = [wd for wd in sub_words if wd[2] <= gx0 + 0.5]
        right_w = [wd for wd in sub_words if wd[0] >= gx1 - 0.5]
        if not left_w or not right_w:
            return [reg]

        l_span = max(w[2] for w in left_w) - min(w[0] for w in left_w)
        r_span = max(w[2] for w in right_w) - min(w[0] for w in right_w)
        if l_span < 0.30 * page_w or r_span < 0.30 * page_w:
            return [reg]

        l_x0 = min(w[0] for w in left_w)
        r_x0 = min(w[0] for w in right_w)
        left_norms = sum(1 for w in left_w if w[0] <= l_x0 + 42.0 and COL_START_NORM_RE.match(w[4]))
        right_norms = sum(1 for w in right_w if w[0] <= r_x0 + 42.0 and COL_START_NORM_RE.match(w[4]))

        ly = sorted({round(w[1]) for w in left_w})
        ry = sorted({round(w[1]) for w in right_w})
        unmatched_l = sum(1 for y in ly if not any(abs(y - y2) <= 2.0 for y2 in ry))
        unmatched_r = sum(1 for y in ry if not any(abs(y - y2) <= 2.0 for y2 in ly))

        if not ((left_norms >= 2 and right_norms >= 2) or (unmatched_l >= 2 and unmatched_r >= 2)):
            return [reg]

        left_box = (
            max(x0, min(w[0] for w in left_w) - 2.0),
            max(y0, min(w[1] for w in left_w) - 2.0),
            min(gx0 - 0.5, max(w[2] for w in left_w) + 2.0),
            min(y1, max(w[3] for w in left_w) + 2.0),
        )
        right_box = (
            max(gx1 + 0.5, min(w[0] for w in right_w) - 2.0),
            max(y0, min(w[1] for w in right_w) - 2.0),
            min(x1, max(w[2] for w in right_w) + 2.0),
            min(y1, max(w[3] for w in right_w) + 2.0),
        )
        return [
            Region(page_no=reg.page_no, kind=reg.kind, bbox=left_box, is_caption=reg.is_caption),
            Region(page_no=reg.page_no, kind=reg.kind, bbox=right_box, is_caption=reg.is_caption),
        ]

    @staticmethod
    def _is_multi_column_page(regs: list[Region], page_w: float) -> bool:
        """Détecte une vraie mise en page multi-colonnes, en ignorant un encart latéral étroit à droite."""
        has_full_width_body = sum(
            1
            for r in regs
            if r.kind == "text" and (r.bbox[2] - r.bbox[0]) > 0.65 * page_w and (r.bbox[3] - r.bbox[1]) > 25.0
        ) >= 1
        tt = [r for r in regs if r.kind in ("text", "table") and (r.bbox[2] - r.bbox[0]) >= 0.14 * page_w]
        for i in range(len(tt)):
            a = tt[i].bbox
            for j in range(i + 1, len(tt)):
                b = tt[j].bbox
                y_ov = min(a[3], b[3]) - max(a[1], b[1])
                x_gap = max(a[0], b[0]) - min(a[2], b[2])
                if y_ov > 8.0 and x_gap >= 10.0:
                    right_x0 = max(a[0], b[0])
                    min_w = min(a[2] - a[0], b[2] - b[0])
                    if has_full_width_body and right_x0 > 0.65 * page_w and min_w < 0.24 * page_w:
                        continue
                    return True
        return False

    @staticmethod
    def _route_mono_column_page(
        regs: list[Region],
        pno: int,
        page_w: float,
        page_h: float,
        merge_native_formulas: bool = False,
    ) -> list[Region]:
        """Tri strict par y0 sur page mono-colonne sans jamais avaler une légende (`is_caption=True`) ni un encart."""
        ordered = sorted(regs, key=lambda r: (r.bbox[1], r.bbox[0]))
        out: list[Region] = []

        allowed_kinds = ("text", "formula") if merge_native_formulas else ("text",)

        for r in ordered:
            curr_is_side_callout = r.kind == "text" and r.bbox[0] > 0.62 * page_w and (r.bbox[2] - r.bbox[0]) < 0.32 * page_w
            if r.kind in allowed_kinds and not r.separate_text and not curr_is_side_callout and out:
                target_idx: int | None = None
                if (
                    out[-1].kind in allowed_kinds
                    and not out[-1].separate_text
                    and not (out[-1].bbox[0] > 0.62 * page_w and r.bbox[2] < out[-1].bbox[0])
                ):
                    target_idx = -1
                elif (
                    len(out) >= 2
                    and out[-2].kind in allowed_kinds
                    and not out[-2].separate_text
                    and (out[-1].kind == "picture" or (out[-1].kind == "text" and out[-1].bbox[0] > 0.62 * page_w))
                    and (min(r.bbox[2], out[-1].bbox[2]) - max(r.bbox[0], out[-1].bbox[0])) <= 0.0
                ):
                    target_idx = -2

                if target_idx is not None and (out[target_idx].kind == "text" or r.kind == "text"):
                    prev = out[target_idx]
                    v_gap = r.bbox[1] - prev.bbox[3]
                    u_box = _union_box([prev.bbox, r.bbox])
                    comb_h = u_box[3] - u_box[1]
                    prev_is_indented_eq = prev.bbox[0] > 0.28 * page_w and (prev.bbox[2] - prev.bbox[0]) < 0.65 * page_w
                    curr_is_indented_eq = r.bbox[0] > 0.28 * page_w and (r.bbox[2] - r.bbox[0]) < 0.65 * page_w
                    same_left_flow = abs(r.bbox[0] - prev.bbox[0]) <= 48.0
                    involves_formula = (prev.kind == "formula") or (r.kind == "formula")
                    blocked_media_kinds = ("table", "picture") if merge_native_formulas else ("table", "picture", "formula")

                    swallows_other = any(
                        m is not prev and m is not r and _containment(m.bbox, u_box) >= 0.25
                        for m in ordered
                    )
                    has_intervening_media = any(
                        (m.kind in blocked_media_kinds or m.separate_text)
                        and m.bbox[3] > prev.bbox[3] - 2.0
                        and m.bbox[1] < r.bbox[1] + 2.0
                        and min(u_box[2], m.bbox[2]) - max(u_box[0], m.bbox[0]) > 15.0
                        for m in ordered
                    )

                    if not swallows_other and not has_intervening_media and comb_h <= 0.84 * page_h:
                        if (
                            (involves_formula and v_gap <= 24.0)
                            or v_gap < 4.0
                            or (v_gap < 11.5 and (same_left_flow or (not prev_is_indented_eq and not curr_is_indented_eq)))
                        ):
                            out[target_idx] = Region(page_no=pno, kind="text", bbox=u_box)
                            continue
            out.append(r)

        return LayoutRouter._merge_narrow_text_mini_crops(out, pno, page_w, page_h)

    @staticmethod
    def _merge_narrow_text_mini_crops(
        regs: list[Region],
        pno: int,
        page_w: float,
        page_h: float,
        *,
        max_narrow_w: float = 40.0,
    ) -> list[Region]:
        """
        Fusionne les mini-crops texte trop étroits (< 40 pt, ex: cases QCM `☐ A. / ☐ B.` sur C1 P13
        ou numéro isolé sur C3 P10) avec leur voisin sur la même ligne ou, à défaut, verticalement
        avec le bloc texte adjacent afin d'éviter que LightOnOCR-3 ne les interprète comme `<figure>`.
        """
        if len(regs) < 2:
            return regs
        cur = list(regs)
        for _ in range(4):
            merged_any = False
            i = 0
            while i < len(cur):
                r = cur[i]
                rw = r.bbox[2] - r.bbox[0]
                rh = r.bbox[3] - r.bbox[1]
                if r.kind != "text" or r.separate_text or r.is_caption or rw >= max_narrow_w or rh >= 85.0:
                    i += 1
                    continue

                # 1. Priorité au voisin texte sur la même ligne (chevauchement vertical >= 40 %)
                best_j: int | None = None
                best_score = 1e9
                for j, nb in enumerate(cur):
                    if j == i or nb.kind != "text" or nb.separate_text or nb.is_caption:
                        continue
                    v_ov = min(r.bbox[3], nb.bbox[3]) - max(r.bbox[1], nb.bbox[1])
                    min_h = max(1.0, min(rh, nb.bbox[3] - nb.bbox[1]))
                    if v_ov >= 0.40 * min_h:
                        h_gap = max(0.0, max(nb.bbox[0] - r.bbox[2], r.bbox[0] - nb.bbox[2]))
                        if h_gap <= 45.0:
                            u_box = _union_box([r.bbox, nb.bbox])
                            blocks_other = any(
                                k not in (i, j)
                                and cur[k].kind in ("picture", "table", "formula")
                                and _containment(cur[k].bbox, u_box) >= 0.20
                                for k in range(len(cur))
                            )
                            if not blocks_other and h_gap < best_score:
                                best_score = h_gap
                                best_j = j

                # 2. À défaut de voisin horizontal (ex: QCM `☐ A./B.` sans texte à droite), fusion verticale
                if best_j is None:
                    for j, nb in enumerate(cur):
                        if j == i or nb.kind != "text" or nb.separate_text or nb.is_caption:
                            continue
                        v_gap = max(nb.bbox[1] - r.bbox[3], r.bbox[1] - nb.bbox[3])
                        if v_gap > 24.0:
                            continue
                        aligned_x = (
                            abs(r.bbox[0] - nb.bbox[0]) <= 36.0
                            or (nb.bbox[0] - 10.0 <= r.bbox[0] and r.bbox[2] <= nb.bbox[2] + 10.0)
                        )
                        if not aligned_x:
                            continue
                        u_box = _union_box([r.bbox, nb.bbox])
                        if (u_box[3] - u_box[1]) > 0.84 * page_h:
                            continue
                        blocks_other = any(
                            k not in (i, j)
                            and (cur[k].kind in ("picture", "table", "formula") or cur[k].separate_text)
                            and cur[k].bbox[3] > min(r.bbox[3], nb.bbox[3]) - 2.0
                            and cur[k].bbox[1] < max(r.bbox[1], nb.bbox[1]) + 2.0
                            and min(u_box[2], cur[k].bbox[2]) - max(u_box[0], cur[k].bbox[0]) > 10.0
                            for k in range(len(cur))
                        )
                        if not blocks_other:
                            # Préfère un voisin plus large juste au-dessus (énoncé QCM), sinon le plus proche
                            pref = max(0.0, v_gap) - (6.0 if (nb.bbox[3] <= r.bbox[1] + 2.0 and (nb.bbox[2] - nb.bbox[0]) >= max_narrow_w) else 0.0)
                            if pref < best_score:
                                best_score = pref
                                best_j = j

                if best_j is not None:
                    keep_idx = min(i, best_j)
                    drop_idx = max(i, best_j)
                    u_box = _union_box([cur[keep_idx].bbox, cur[drop_idx].bbox])
                    cur[keep_idx] = Region(
                        page_no=pno,
                        kind="text",
                        bbox=u_box,
                        docling_label=cur[keep_idx].docling_label or "text",
                    )
                    cur.pop(drop_idx)
                    merged_any = True
                    break
                i += 1
            if not merged_any:
                break
        return cur

    @staticmethod
    def _estimate_col_spans(regs: list[Region]) -> list[list[float]]:
        col_sources = [r for r in regs if r.kind in ("text", "table")] or regs
        col_spans: list[list[float]] = []

        for r in sorted(col_sources, key=lambda x: -(x.bbox[2] - x.bbox[0])):
            x0, _, x1, _ = r.bbox
            best_i, best_ov = -1, 0.0
            for i, (cx0, cx1) in enumerate(col_spans):
                ov = min(x1, cx1) - max(x0, cx0)
                if ov > best_ov:
                    best_ov, best_i = ov, i
            if best_i >= 0 and best_ov >= 0.55 * max(1.0, x1 - x0):
                col_spans[best_i][0] = min(col_spans[best_i][0], x0)
                col_spans[best_i][1] = max(col_spans[best_i][1], x1)
            else:
                col_spans.append([x0, x1])

        col_spans.sort(key=lambda s: s[0])
        merged: list[list[float]] = []
        for s in col_spans:
            if merged:
                prev = merged[-1]
                ov = min(prev[1], s[1]) - max(prev[0], s[0])
                min_w = max(1.0, min(prev[1] - prev[0], s[1] - s[0]))
                if ov / min_w >= 0.50:
                    prev[1] = max(prev[1], s[1])
                    continue
            merged.append(s)
        return merged

    @staticmethod
    def _spans_incompatible(top_spans: list[list[float]], bot_spans: list[list[float]]) -> bool:
        if len(bot_spans) == 1:
            b = bot_spans[0]
            overlaps = sum(1 for t in top_spans if (min(b[1], t[1]) - max(b[0], t[0])) > 12.0)
            return overlaps >= 2
        if len(top_spans) == 1:
            t = top_spans[0]
            overlaps = sum(1 for b in bot_spans if (min(b[1], t[1]) - max(b[0], t[0])) > 12.0)
            return overlaps >= 2
        if len(top_spans) != len(bot_spans):
            return True
        for a in bot_spans:
            if sum(1 for b in top_spans if (min(a[1], b[1]) - max(a[0], b[0])) > 12.0) >= 2:
                return True
        return False

    @staticmethod
    def _split_band_by_ycut(band: list[Region]) -> list[list[Region]]:
        if len(band) < 2:
            return [band] if band else []

        ordered = sorted(band, key=lambda r: (r.bbox[1], r.bbox[0]))
        running_max_y1 = ordered[0].bbox[3]

        for i in range(1, len(ordered)):
            gap = ordered[i].bbox[1] - running_max_y1
            if gap >= 4.0:
                top_part, bot_part = ordered[:i], ordered[i:]
                if _spans_incompatible(_estimate_col_spans(top_part), _estimate_col_spans(bot_part)):
                    return _split_band_by_ycut(top_part) + _split_band_by_ycut(bot_part)
            running_max_y1 = max(running_max_y1, ordered[i].bbox[3])

        return [ordered]

    @staticmethod
    def _group_single_band_by_columns(
        band: list[Region],
        pno: int,
        page_w: float,
        page_h: float,
        merge_native_formulas: bool = False,
    ) -> list[Region]:
        if not band:
            return []
        if not _is_multi_column_page(band, page_w):
            return _route_mono_column_page(band, pno, page_w, page_h, merge_native_formulas=merge_native_formulas)

        merged_spans = _estimate_col_spans(band)
        if not merged_spans:
            return sorted(band, key=lambda r: (r.bbox[1], r.bbox[0]))

        cols: list[list[Region]] = [[] for _ in merged_spans]
        for r in band:
            cx = (r.bbox[0] + r.bbox[2]) / 2.0
            best_i = min(
                range(len(merged_spans)),
                key=lambda i: 0.0
                if merged_spans[i][0] <= cx <= merged_spans[i][1]
                else min(abs(cx - merged_spans[i][0]), abs(cx - merged_spans[i][1])),
            )
            cols[best_i].append(r)

        out: list[Region] = []
        for col_items in cols:
            col_items.sort(key=lambda r: r.bbox[1])
            has_text_in_col = any(ci.kind == "text" and not ci.is_caption for ci in col_items)
            merge_formula_in_col = merge_native_formulas and has_text_in_col
            text_buf: list[tuple[float, float, float, float]] = []

            def flush():
                nonlocal text_buf
                if text_buf:
                    out.append(Region(page_no=pno, kind="text", bbox=_union_box(text_buf)))
                    text_buf = []

            for r in col_items:
                if r.kind == "text" and r.separate_text:
                    flush()
                    out.append(r)
                elif r.kind == "text" or (merge_formula_in_col and r.kind == "formula"):
                    if text_buf and (
                        max(r.bbox[3], max(b[3] for b in text_buf)) - min(r.bbox[1], min(b[1] for b in text_buf))
                    ) > 0.88 * page_h:
                        flush()
                    text_buf.append(r.bbox)
                elif r.kind in ("table", "picture", "formula", "toc"):
                    flush()
                    out.append(r)
            flush()
        return out

    @staticmethod
    def _group_band_by_columns(
        band: list[Region],
        pno: int,
        page_w: float,
        page_h: float,
        merge_native_formulas: bool = False,
    ) -> list[Region]:
        out: list[Region] = []
        for sub_band in _split_band_by_ycut(band):
            out.extend(_group_single_band_by_columns(sub_band, pno, page_w, page_h, merge_native_formulas=merge_native_formulas))
        return out

    @staticmethod
    def _extract_embedded_centered_headers(
        regs: list[Region],
        page_w: float,
        page_words: list[tuple[float, float, float, float, str]],
    ) -> list[Region]:
        """Détache un titre centré sur l'axe médian englobé par Docling en tête de la colonne centrale."""
        if len(regs) < 2:
            return regs

        out: list[Region] = []
        for r in regs:
            if r.kind != "text" or r.separate_text:
                out.append(r)
                continue
            x0, y0, x1, y1 = r.bbox
            cx = (x0 + x1) / 2.0
            side_cols = [
                o for o in regs
                if o is not r
                and o.kind in ("text", "table")
                and min(y1, o.bbox[3]) - max(y0, o.bbox[1]) > 25.0
                and (o.bbox[2] <= x0 + 5.0 or o.bbox[0] >= x1 - 5.0)
            ]
            if side_cols and 0.40 * page_w <= cx <= 0.60 * page_w:
                min_side_y0 = min(o.bbox[1] for o in side_cols)
                if min_side_y0 - y0 >= 12.0:
                    top_words = [
                        w for w in page_words
                        if w[1] >= y0 - 2.0 and w[3] <= min_side_y0 - 3.0 and w[2] > x0 - 30.0 and w[0] < x1 + 30.0
                    ]
                    rest_words = [
                        w for w in page_words
                        if w[1] >= min_side_y0 - 2.0 and w[3] <= y1 + 2.0 and w[2] > x0 - 2.0 and w[0] < x1 + 2.0
                    ]
                    if top_words and rest_words:
                        hdr_box = (
                            min(w[0] for w in top_words),
                            min(w[1] for w in top_words),
                            max(w[2] for w in top_words),
                            max(w[3] for w in top_words),
                        )
                        if hdr_box[0] < 0.47 * page_w and hdr_box[2] > 0.53 * page_w:
                            body_box = (x0, min(w[1] for w in rest_words), x1, y1)
                            out.append(Region(page_no=r.page_no, kind="text", bbox=hdr_box))
                            out.append(Region(page_no=r.page_no, kind="text", bbox=body_box))
                            continue
            out.append(r)
        return out

    @staticmethod
    def _is_barrier(r: Region, all_regs: list[Region], page_w: float) -> bool:
        """Identifie les vraies barrières pleine largeur (> 58 % W) ou titres centrés sur l'axe 47..53 % W."""
        w = r.bbox[2] - r.bbox[0]
        h = r.bbox[3] - r.bbox[1]
        if w > 0.58 * page_w:
            return True

        cx = (r.bbox[0] + r.bbox[2]) / 2.0
        straddles_center = r.bbox[0] < 0.47 * page_w and r.bbox[2] > 0.53 * page_w
        centered = r.bbox[0] > 0.10 * page_w and r.bbox[2] < 0.90 * page_w
        if straddles_center and centered and 0.41 * page_w <= cx <= 0.59 * page_w and h <= 45.0:
            has_y_neighbor = any(
                other is not r and min(r.bbox[3], other.bbox[3]) - max(r.bbox[1], other.bbox[1]) > 3.0
                for other in all_regs
            )
            if not has_y_neighbor:
                return True
        return False

    @staticmethod
    def _is_borderless_qcm_list(
        bbox: tuple[float, float, float, float],
        page_words: list[tuple[float, float, float, float, str]],
        page_drawings: list[dict],
    ) -> bool:
        """Détecte une liste de choix QCM sans bordures classée à tort en `table` par Docling (EA_Niv3 p. 36 Q61)."""
        x0, y0, x1, y1 = bbox
        # Un tracé PDF peut regrouper toute la grille sous un seul rectangle englobant.
        for drawing in page_drawings:
            for item in drawing.get("items", []):
                if item[0] == "l":
                    a, b = item[1:3]
                    left, right = sorted((a.x, b.x))
                    top, bottom = sorted((a.y, b.y))
                elif item[0] == "re":
                    left, top, right, bottom = item[1]
                else:
                    continue
                overlap_x = min(x1, right) - max(x0, left)
                overlap_y = min(y1, bottom) - max(y0, top)
                horizontal = overlap_x >= 0.5 * (x1 - x0) and any(y0 <= y <= y1 for y in (top, bottom))
                vertical = overlap_y >= 0.5 * (y1 - y0) and any(x0 <= x <= x1 for x in (left, right))
                if (horizontal and (item[0] == "re" or bottom - top <= 2)) or (
                    vertical and (item[0] == "re" or right - left <= 2)
                ):
                    return False

        sub_w = [
            w for w in page_words
            if w[3] > y0 - 2.0 and w[1] < y1 + 2.0 and w[2] > x0 - 4.0 and w[0] < x1 + 4.0
        ]
        if not sub_w:
            return False

        by_line: dict[int, list[tuple[float, float, float, float, str]]] = {}
        for w in sub_w:
            by_line.setdefault(int(round(w[3] / 4.0)), []).append(w)

        option = re.compile(r"^(?:([-!☐□☑☒✓•])\s*)?([a-z])[.)]\s+\S", re.I)
        labels = []
        has_checkbox = False
        for baseline in sorted(by_line):
            line = " ".join(w[4] for w in sorted(by_line[baseline], key=lambda w: w[0]))
            match = option.match(line.strip())
            if match:
                labels.append(ord(match[2].lower()))
                has_checkbox |= match[1] in {"!", "☐", "□", "☑", "☒", "✓"}
        return has_checkbox and len(labels) >= 3 and all(b == a + 1 for a, b in zip(labels, labels[1:]))

    @staticmethod
    def compute_safe_clip_rect(
        reg: Region,
        neighbors: list[Region],
        page_w: float,
        page_h: float,
    ) -> tuple[float, float, float, float]:
        """Padding plafonné à 48 % de l'écart avec tout voisin (zéro débordement / crop padding bleed)."""
        x0, y0, x1, y1 = reg.bbox
        if reg.kind == "table":
            pad_l = pad_r = pad_t = pad_b = 8.0
        else:
            pad_l = 5.0
            pad_r = 5.0
            pad_t = 5.0 if reg.kind == "text" else 4.5
            pad_b = 6.0 if reg.kind == "text" else 4.5

        for other in neighbors:
            if other is reg:
                continue
            ox0, oy0, ox1, oy1 = other.bbox

            if min(x1, ox1) - max(x0, ox0) > 4.0:
                if oy1 <= y0 + 2.0:
                    pad_t = min(pad_t, max(0.0, y0 - oy1) * 0.48)
                elif oy0 >= y1 - 2.0:
                    pad_b = min(pad_b, max(0.0, oy0 - y1) * 0.48)

            if min(y1, oy1) - max(y0, oy0) > 4.0:
                if ox1 <= x0 + 2.0:
                    pad_l = min(pad_l, max(0.0, x0 - ox1) * 0.48)
                elif ox0 >= x1 - 2.0:
                    pad_r = min(pad_r, max(0.0, ox0 - x1) * 0.48)

        return (
            max(0.0, x0 - pad_l),
            max(0.0, y0 - pad_t),
            min(page_w, x1 + pad_r),
            min(page_h, y1 + pad_b),
        )

    @staticmethod
    def _is_picture_actually_table(
        reg: Region,
        page_words: list[tuple[float, float, float, float, str]],
        page_drawings: list[dict],
        page_w: float,
        page_h: float,
    ) -> bool:
        """Détecte un tableau classé à tort `picture` par Docling (grille vectorielle ou >= 3 colonnes alignées)."""
        if reg.kind != "picture":
            return False
        if (reg.subtype or "").lower() in ("chart", "flowchart", "schematic", "photo", "logo"):
            return False
        rx0, ry0, rx1, ry1 = reg.bbox
        rw, rh = rx1 - rx0, ry1 - ry0
        if rw < 0.25 * page_w or rh < 0.06 * page_h:
            return False
        if not page_words:
            return False

        in_words = [w for w in page_words if _containment(w[:4], reg.bbox) >= 0.50]
        if len(in_words) < 12:
            return False

        # Regroupe les mots en lignes visuelles par ordonnée y1
        lines: list[list[tuple[float, float, float, float, str]]] = []
        for w in sorted(in_words, key=lambda it: (it[3], it[0])):
            if lines and abs(w[3] - lines[-1][0][3]) <= 4.5:
                lines[-1].append(w)
            else:
                lines.append([w])
        if len(lines) < 4:
            return False

        # Compte les filets horizontaux/verticaux vectoriels dans la région
        h_rules = 0
        v_rules = 0
        for d in (page_drawings or []):
            r = d.get("rect")
            if r is None:
                continue
            dx0, dy0, dx1, dy1 = float(r.x0), float(r.y0), float(r.x1), float(r.y1)
            if dx1 < rx0 - 2 or dx0 > rx1 + 2 or dy1 < ry0 - 2 or dy0 > ry1 + 2:
                continue
            dw, dh = dx1 - dx0, dy1 - dy0
            if dw >= 0.25 * rw and dh <= 3.5:
                h_rules += 1
            elif dh >= 0.25 * rh and dw <= 3.5:
                v_rules += 1

        # Découpe chaque ligne en cellules par écart horizontal significatif
        heights = sorted(max(4.0, w[3] - w[1]) for w in in_words)
        med_h = heights[len(heights) // 2]
        gap_thresh = max(12.0, 1.45 * med_h)

        row_cells: list[list[tuple[float, str]]] = []
        for ln in lines:
            ln_sorted = sorted(ln, key=lambda it: it[0])
            cells: list[tuple[float, list[str]]] = [(ln_sorted[0][0], [ln_sorted[0][4]])]
            prev_x1 = ln_sorted[0][2]
            for w in ln_sorted[1:]:
                if (w[0] - prev_x1) >= gap_thresh:
                    cells.append((w[0], [w[4]]))
                else:
                    cells[-1][1].append(w[4])
                prev_x1 = max(prev_x1, w[2])
            row_cells.append([(cx, " ".join(toks)) for cx, toks in cells])

        multi_cell_rows = [rc for rc in row_cells if len(rc) >= 2]
        min_row_ratio = 0.55 if (h_rules >= 3 and v_rules >= 2) else 0.65
        if len(multi_cell_rows) < 4 or (len(multi_cell_rows) / len(row_cells)) < min_row_ratio:
            return False

        # Agrège les débuts de colonnes alignées (tolérance ±10 pt)
        col_anchors: list[list[float]] = []
        for rc in multi_cell_rows:
            for cx, _ in rc:
                placed = False
                for grp in col_anchors:
                    if abs(cx - (sum(grp) / len(grp))) <= 10.0:
                        grp.append(cx)
                        placed = True
                        break
                if not placed:
                    col_anchors.append([cx])

        min_col_support = max(3, int(0.45 * len(multi_cell_rows)))
        strong_cols = [grp for grp in col_anchors if len(grp) >= min_col_support]
        if len(strong_cols) < 2:
            return False

        if h_rules >= 3 and (v_rules >= 2 or len(strong_cols) >= 2):
            return True
        if len(strong_cols) >= 3:
            return True

        # 2 colonnes sans filets : exige des cellules courtes ou numériques (exclut un bloc prose 2 colonnes)
        all_cells = [txt for rc in multi_cell_rows for _, txt in rc]
        short_or_num = sum(
            1 for txt in all_cells
            if len(txt.split()) <= 4 or bool(_STANDALONE_NUM_RE.search(txt))
        )
        return (short_or_num / max(1, len(all_cells))) >= 0.55

    @staticmethod
    def _rescue_shattered_vector_grid_table(
        regs: list[Region],
        pno: int,
        page_w: float,
        page_h: float,
        page_words: list[tuple[float, float, float, float, str]],
        page_drawings: list[dict],
    ) -> list[Region]:
        """
        P1 : Récupère un tableau vectoriel éclaté par Docling en de multiples petits blocs `text`/`picture`
        sans aucun bloc `table` (ex: grilles de tarifs/guides de pêche à 10–24 blocs alignés).
        """
        if not page_drawings or not page_words or any(r.kind == "table" for r in regs):
            return regs
        h_segs: list[tuple[float, float, float, float]] = []
        v_segs: list[tuple[float, float, float, float]] = []
        for d in page_drawings:
            r = d.get("rect")
            if r is None:
                continue
            dx0, dy0, dx1, dy1 = float(r.x0), float(r.y0), float(r.x1), float(r.y1)
            dw, dh = dx1 - dx0, dy1 - dy0
            if dw >= 0.25 * page_w and dh <= 3.5 and 0.04 * page_h <= dy0 <= 0.96 * page_h:
                h_segs.append((dx0, dy0, dx1, dy1))
            elif dh >= 0.14 * page_h and dw <= 3.5 and 0.02 * page_w <= dx0 <= 0.98 * page_w:
                v_segs.append((dx0, dy0, dx1, dy1))
        if len(h_segs) < 4 or len(v_segs) < 2:
            return regs
        grid_box = _union_box(h_segs + v_segs)
        gw, gh = grid_box[2] - grid_box[0], grid_box[3] - grid_box[1]
        if gw < 0.35 * page_w or gh < 0.14 * page_h:
            return regs
        in_words = [w for w in page_words if _containment(w[:4], grid_box) >= 0.50]
        if len(in_words) < 15:
            return regs
        # Vérifie qu'il existe au moins 4 lignes multi-cellules alignées dans la grille
        probe_reg = Region(page_no=pno, kind="picture", bbox=grid_box, subtype="")
        if not _is_picture_actually_table(probe_reg, page_words, page_drawings, page_w, page_h):
            return regs
        # Conserve les régions extérieures à la grille et remplace les fragments internes par 1 `table`
        outside = [r for r in regs if _containment(r.bbox, grid_box) < 0.45]
        # N'écrase jamais un graphique/schéma explicite
        if any(r.kind == "picture" and (r.subtype or "").lower() in ("chart", "flowchart", "schematic") for r in regs if _containment(r.bbox, grid_box) >= 0.45):
            return regs
        return outside + [
            Region(
                page_no=pno,
                kind="table",
                bbox=grid_box,
                docling_label="vector_grid_table_recovered",
            )
        ]

    @staticmethod
    def _median_rendered_word_height_px(
        page_words: list[tuple[float, float, float, float, str]] | None,
        page_w: float,
        page_h: float,
        *,
        dpi: int = 300,
        max_dim: int = 2048,
    ) -> float | None:
        """
        hauteur médiane (px) des boîtes-mots PyMuPDF une fois la page rendue pour le VLM
        (`dpi` puis `thumbnail(max_dim)` -> échelle `min(dpi/72, max_dim/grand_côté)` px/pt).
        Proxy direct de la lisibilité du petit texte en pleine page. None si aucun mot exploitable.
        """
        hs = sorted(
            w[3] - w[1]
            for w in (page_words or [])
            if 0.0 < (w[3] - w[1]) < 60.0 and len(str(w[4])) >= 2
        )
        if not hs:
            return None
        scale = min(dpi / 72.0, max_dim / max(1.0, page_w, page_h))
        return hs[len(hs) // 2] * scale

    @staticmethod
    def _should_use_fullpage_fast_path(
        split_regs: list[Region],
        page_regions: list[Region],
        *,
        pno: int,
        total_pages: int,
        page_w: float,
        page_h: float,
        is_scanned: bool,
        page_drawings: list[dict],
        page_text: str,
        page_words: list[tuple[float, float, float, float, str]] | None = None,
        render_dpi: int = 300,
        render_max_dim: int = 2048,
        min_glyph_px: float = 0.0,
        glyph_guard_min_words: int = 600,
    ) -> bool:
        """
        P0 #2 : Détermine si une page gagne à être traitée en 1 appel pleine page LightOnOCR-3
        au lieu du découpage Docling (multicolumn, handwritten, forms, prose sur-fragmentée).
        Garde-fous stricts :
        - Jamais si présence d'un `table`, `toc`, ou `formula` (préserve TableIR, TOC folios, LaTeX CND)
        - Jamais si présence d'un graphique/schéma technique (`chart`, `flowchart`, `schematic`)
        - Sur multi-pages (`total_pages >= 2`, CND) : jamais si présence d'une `picture` (préserve 100 % figure_asset)
        - Sur mono-page (`total_pages == 1`) : préserve les pages `graphics` à grande figure non scannée (< 8 blocs)
        """
        all_regs = split_regs or page_regions
        if not all_regs:
            return False
        if any(r.kind in ("table", "toc", "formula") for r in all_regs):
            return False
        if any(r.kind in ("table", "toc", "formula") for r in page_regions):
            return False
        pics = [r for r in all_regs if r.kind == "picture"]
        if any((r.subtype or "").lower() in ("chart", "flowchart", "schematic") for r in pics):
            return False
        if total_pages >= 2 and pics:
            return False

        # garde-fou de lisibilité — page native dense dont le petit texte deviendrait illisible
        # une fois toute la page réduite à `render_max_dim` px -> on garde les crops Docling
        # (fr-bench : `tiny_text` pleine page sur A3/doubles pages 83,0 % -> 64,2 % sans ce garde-fou).
        if (
            min_glyph_px > 0.0
            and not is_scanned
            and page_words
            and len(page_words) >= glyph_guard_min_words
        ):
            med_px = LayoutRouter._median_rendered_word_height_px(
                page_words, page_w, page_h, dpi=render_dpi, max_dim=render_max_dim
            )
            if med_px is not None and med_px < min_glyph_px:
                return False

        page_area = max(1.0, page_w * page_h)
        vlm_count = sum(1 for r in page_regions if r.kind != "picture")
        raw_non_pic = sum(1 for r in all_regs if r.kind != "picture")
        is_multi_col = _is_multi_column_page(split_regs, page_w)

        # Préserve nos gains sur `graphics` (`+1,17 %`) : figure substantielle sur page numérique peu fragmentée
        has_large_digital_graphic = (
            (not is_scanned)
            and any(((r.bbox[2] - r.bbox[0]) * (r.bbox[3] - r.bbox[1])) >= 0.12 * page_area for r in pics)
        )
        if has_large_digital_graphic and vlm_count < 8 and not (is_multi_col and vlm_count >= 4):
            return False

        # Trigger A : Page scannée manuscrite / cursive fragmentée ou confondue avec `picture`
        if is_scanned and len(page_drawings or []) < 25:
            if total_pages == 1 and (len(all_regs) >= 2 or bool(pics)):
                return True
            if total_pages >= 2 and vlm_count >= 4 and not pics:
                return True

        # Trigger B : Page multi-colonnes fragmentée par Docling (`multicolumn` : 83,6 % des échecs)
        if is_multi_col:
            if total_pages == 1 and (vlm_count >= 3 or raw_non_pic >= 4):
                return True
            if total_pages >= 2 and vlm_count >= 6 and not pics:
                return True

        # Trigger C : Formulaire ou page texte hyper-fragmentée (`forms` ~ 19,6 crops/page, `tiny_text` éclaté)
        if total_pages == 1 and (vlm_count >= 8 or raw_non_pic >= 10):
            return True

        return False

    @staticmethod
    def _rescue_uncovered_body_text_regions(
        page_regions: list[Region],
        pno: int,
        page_w: float,
        page_h: float,
        page_words: list[tuple[float, float, float, float, str]],
        *,
        enable_cnd_margin_protection: bool = True,
        preserve_monopage_margins: bool = False,
    ) -> list[Region]:
        """Récupère les zones de texte du corps (y ∈ [7.5%, 90.5%]) ou notes CND protégées omises par Docling."""
        if not page_words:
            return page_regions

        if preserve_monopage_margins:
            body_y_min = 0.0
            body_y_max = page_h
        else:
            body_y_min = 0.04 * page_h if pno == 1 else 0.075 * page_h
            body_y_max = 0.905 * page_h

        uncovered = [
            w for w in page_words
            if max((_containment(w[:4], r.bbox) for r in page_regions), default=0.0) < 0.30
        ]
        if not uncovered:
            return page_regions

        # Regroupe en lignes visuelles pour vérifier la zone corps et le garde-fou CND
        raw_lines: list[list[tuple[float, float, float, float, str]]] = []
        for w in sorted(uncovered, key=lambda it: (it[3], it[0])):
            if raw_lines and abs(w[3] - raw_lines[-1][0][3]) <= 4.5:
                raw_lines[-1].append(w)
            else:
                raw_lines.append([w])

        kept_lines: list[tuple[tuple[float, float, float, float], int, bool]] = []
        for ln in raw_lines:
            ordered = sorted(ln, key=lambda it: it[0])
            lx0 = min(it[0] for it in ordered)
            ly0 = min(it[1] for it in ordered)
            lx1 = max(it[2] for it in ordered)
            ly1 = max(it[3] for it in ordered)
            line_str = " ".join(it[4] for it in ordered).strip()
            in_body = (ly0 >= body_y_min and ly1 <= body_y_max)
            is_cnd_protected = bool(
                enable_cnd_margin_protection
                and CND_PROTECTED_MARGIN_LINE_RE.match(line_str)
            )
            if in_body or is_cnd_protected:
                kept_lines.append(((lx0, ly0, lx1, ly1), len(ordered), is_cnd_protected))

        if not kept_lines:
            return page_regions

        # Regroupe les lignes proches verticalement et se chevauchant horizontalement en blocs de sauvetage
        clusters: list[dict] = []
        for lbox, wcnt, is_prot in sorted(kept_lines, key=lambda it: (it[0][1], it[0][0])):
            merged = False
            for cl in clusters:
                cb = cl["bbox"]
                v_gap = lbox[1] - cb[3]
                h_overlap = min(lbox[2], cb[2]) - max(lbox[0], cb[0])
                near_h = h_overlap >= -24.0 or abs(lbox[0] - cb[0]) <= 30.0
                if -4.0 <= v_gap <= 26.0 and near_h:
                    cl["bbox"] = _union_box([cb, lbox])
                    cl["words"] += wcnt
                    cl["protected"] = cl["protected"] or is_prot
                    merged = True
                    break
            if not merged:
                clusters.append({"bbox": lbox, "words": wcnt, "protected": is_prot})

        rescued: list[Region] = []
        for cl in clusters:
            if cl["words"] < (2 if cl["protected"] else 4):
                continue
            bx0, by0, bx1, by1 = cl["bbox"]
            pad_box = (
                max(0.0, bx0 - 4.0),
                max(0.0, by0 - 3.0),
                min(page_w, bx1 + 4.0),
                min(page_h, by1 + 3.0),
            )
            if any(_containment(pad_box, r.bbox) >= 0.50 for r in page_regions):
                continue
            rescued.append(
                Region(
                    page_no=pno,
                    kind="text",
                    bbox=pad_box,
                    docling_label="coverage_rescue",
                )
            )

        if not rescued:
            return page_regions

        out = list(page_regions)
        for rg in sorted(rescued, key=lambda r: (r.bbox[1], r.bbox[0])):
            # Insère dans l'ordre vertical juste avant la première région commençant plus bas
            ins_idx = len(out)
            for idx, existing in enumerate(out):
                if existing.bbox[1] > rg.bbox[1] + 6.0:
                    ins_idx = idx
                    break
            out.insert(ins_idx, rg)
        return out

    @staticmethod
    def build_page_regions(
        docling_doc,
        page_sizes: dict[int, tuple[float, float]],
        page_texts_clean: dict[int, str],
        page_words_clean: dict[int, list[tuple[float, float, float, float, str]]],
        page_drawings: dict[int, list[dict]],
        page_image_boxes: dict[int, list[tuple[float, float, float, float, int, int]]] | None = None,
        page_body_ink: dict[int, float] | None = None,
        pdf_pages: dict[int, object] | None = None,
        page_pic_sigs: dict[tuple[int, tuple[float, float, float, float]], bytes] | None = None,
        pre_extracted_raw_by_page: dict[int, list[Region]] | None = None,
        pre_had_raw_visuals: dict[int, bool] | None = None,
        scanned_pages_override: set[int] | None = None,
        *,
        enable_picture_table_recovery: bool = True,
        enable_vector_grid_table_recovery: bool = True,
        enable_body_coverage_audit: bool = True,
        enable_cnd_margin_protection: bool = True,
        enable_monopage_margin_preservation: bool = True,
        enable_fullpage_fast_path: bool = True,
        fullpage_render_dpi: int = 300,
        fullpage_render_max_dim: int = 2048,
        fullpage_min_glyph_px: float = 0.0,
        fullpage_glyph_guard_min_words: int = 600,
    ) -> dict[int, list[Region]]:
        """
        Transforme la sortie Docling en régions routées (Docling + VLM) :
        - Conserve les labels fins Docling (`document_index` -> `toc`, `formula`, `table` + TableFormer,
          `picture` + sous-type classifié, `caption`)
        - Accepte les ancres texte/mots unifiées (PyMuPDF natif OU OCR Docling sur scans)
        - Sauvetage des figures matricielles multi-panneaux omises & filtrage signature 16x16 des logos
        - Sauvetage des bandes de texte non couvertes sur pages scannées + déclassement faux tableaux QCM
        """
        total_pages = len(page_sizes)
        if pre_extracted_raw_by_page is not None:
            raw_by_page: dict[int, list[Region]] = {p: list(pre_extracted_raw_by_page.get(p, [])) for p in page_sizes}
            had_raw_visuals: dict[int, bool] = {
                p: bool((pre_had_raw_visuals or {}).get(p, any(r.kind == "picture" for r in raw_by_page[p])))
                for p in page_sizes
            }
        else:
            raw_by_page, _, _, had_raw_visuals = extract_docling_page_signals(
                [(docling_doc, {})],
                page_sizes,
                enable_monopage_margin_preservation=enable_monopage_margin_preservation,
            )

        # Normalise les micro-fragments `formula` inline (< 16 pt haut et < 18% largeur) en `text`
        for pno, (pw, _ph) in page_sizes.items():
            norm_regs: list[Region] = []
            for r in raw_by_page[pno]:
                if r.kind == "formula" and ((r.bbox[3] - r.bbox[1]) < 16.0 and (r.bbox[2] - r.bbox[0]) < 0.18 * pw):
                    norm_regs.append(
                        Region(
                            page_no=r.page_no,
                            kind="text",
                            bbox=r.bbox,
                            is_caption=r.is_caption,
                            docling_label=r.docling_label,
                            confidence=r.confidence,
                            ocr_text=r.ocr_text,
                        )
                    )
                else:
                    norm_regs.append(r)
            raw_by_page[pno] = norm_regs

        img_map = page_image_boxes or {}
        if scanned_pages_override is not None:
            scanned_pages = set(scanned_pages_override)
        else:
            scanned_pages = set()
            for pno, (pw, ph) in page_sizes.items():
                if page_texts_clean.get(pno, "").strip():
                    continue
                page_area = max(1.0, pw * ph)
                has_full_raster = any(
                    ((ib[2] - ib[0]) * (ib[3] - ib[1])) >= 0.65 * page_area
                    for ib in img_map.get(pno, [])
                )
                if not has_full_raster:
                    has_full_raster = any(
                        r.kind == "picture" and ((r.bbox[2] - r.bbox[0]) * (r.bbox[3] - r.bbox[1])) >= 0.65 * page_area
                        for r in raw_by_page[pno]
                    )
                if has_full_raster and (page_body_ink is None or page_body_ink.get(pno, 0.0) >= 0.004):
                    scanned_pages.add(pno)

        # Sauvetage des figures matricielles non couvertes sur pages numériques avant filtrage des logos
        if img_map:
            raw_by_page = _rescue_uncovered_raster_figures(raw_by_page, page_sizes, img_map, page_words_clean, scanned_pages)

        # Calcule les miniatures manquantes pour les figures sauvées ou candidates récurrentes si pdf_pages est fourni
        sigs_map: dict[tuple[int, tuple[float, float, float, float]], bytes] = dict(page_pic_sigs or {})
        if pdf_pages:
            for pno, regs in raw_by_page.items():
                if pno not in pdf_pages:
                    continue
                pw, ph = page_sizes[pno]
                page_area = max(1.0, pw * ph)
                for r in regs:
                    if r.kind == "picture" and (pno, r.bbox) not in sigs_map:
                        area = (r.bbox[2] - r.bbox[0]) * (r.bbox[3] - r.bbox[1])
                        if area < 0.65 * page_area:
                            sigs_map[(pno, r.bbox)] = compute_region_thumbnail_sig(pdf_pages[pno], r.bbox)

        filtered_by_page = _filter_recurring_and_margin_pictures(
            raw_by_page, page_sizes, scanned_pages=scanned_pages, page_pic_sigs=sigs_map
        )

        routed: dict[int, list[Region]] = {}
        for pno in sorted(page_sizes):
            page_w, page_h = page_sizes[pno]
            regs = filtered_by_page[pno]

            # Détection TOC durcie — exige une preuve positive de sommaire et rejette tout tableau de données
            page_txt_p = page_texts_clean.get(pno, "")
            non_pic_regs = [r for r in regs if r.kind != "picture"]
            has_docling_table = any(r.kind == "table" for r in non_pic_regs)
            docling_toc_regs = [r for r in non_pic_regs if r.kind == "toc" or r.docling_label in TOC_LABELS]
            docling_toc_dominant = (
                bool(docling_toc_regs)
                and not has_docling_table
                and (len(docling_toc_regs) / max(1, len(non_pic_regs))) >= 0.35
            )
            toc_eval_text = page_txt_p.strip() or "\n".join(
                (r.ocr_text or "").strip() for r in non_pic_regs if (r.ocr_text or "").strip()
            )
            has_tab_cues = _has_tabular_data_cues(toc_eval_text)
            is_positive_toc = _is_toc_page(toc_eval_text, pno) or (
                bool(toc_eval_text) and is_toc_block_text(toc_eval_text) and not has_tab_cues
            )
            allow_unverified_scan_toc = (
                docling_toc_dominant
                and not toc_eval_text
                and (len(docling_toc_regs) / max(1, len(non_pic_regs))) >= 0.80
            )
            if (is_positive_toc and not has_docling_table and not has_tab_cues) or allow_unverified_scan_toc:
                non_pic = [r.bbox for r in non_pic_regs]
                body_box = _union_box(non_pic) if non_pic else (0.0, 0.05 * page_h, page_w, page_h * 0.91)
                routed[pno] = [Region(page_no=pno, kind="toc", bbox=body_box, region_id=1, docling_label="document_index")]
                continue

            # Reclasse tout bloc `document_index` rejeté comme faux TOC vers `table` ou `text`
            if docling_toc_regs:
                reclassified_regs: list[Region] = []
                for r in regs:
                    if r.kind == "toc" or r.docling_label in TOC_LABELS:
                        reg_txt = (r.ocr_text or "").strip() or page_txt_p
                        new_kind = "table" if (_has_tabular_data_cues(reg_txt) or has_tab_cues) else "text"
                        reclassified_regs.append(
                            Region(
                                page_no=r.page_no,
                                kind=new_kind,
                                bbox=r.bbox,
                                docling_label="false_toc_reclassified",
                                confidence=r.confidence,
                                ocr_text=r.ocr_text,
                            )
                        )
                    else:
                        reclassified_regs.append(r)
                regs = reclassified_regs

            # Phase 2 : Récupération d'un tableau classé à tort `picture` par Docling
            p_words_pre = page_words_clean.get(pno, [])
            p_draws_pre = page_drawings.get(pno, [])
            if enable_picture_table_recovery and any(r.kind == "picture" for r in regs):
                recovered_pic_regs: list[Region] = []
                for r in regs:
                    if r.kind == "picture" and _is_picture_actually_table(r, p_words_pre, p_draws_pre, page_w, page_h):
                        recovered_pic_regs.append(
                            Region(
                                page_no=r.page_no,
                                kind="table",
                                bbox=r.bbox,
                                docling_label="picture_table_recovered",
                                confidence=r.confidence,
                                ocr_text=r.ocr_text,
                            )
                        )
                    else:
                        recovered_pic_regs.append(r)
                regs = recovered_pic_regs

            # P1 : Récupération d'une grille tabulaire vectorielle éclatée sans aucun bloc `table`
            if enable_vector_grid_table_recovery and not any(r.kind == "table" for r in regs):
                regs = _rescue_shattered_vector_grid_table(
                    regs, pno, page_w, page_h, p_words_pre, p_draws_pre
                )

            vlm_candidates = [r for r in regs if r.kind != "picture"]
            if not vlm_candidates:
                is_cover_candidate = pno in (1, 2, total_pages) and (
                    had_raw_visuals[pno] or len(page_drawings.get(pno, [])) > 10 or bool(page_texts_clean.get(pno, "").strip())
                )
                has_dense_vectors_or_ink = (
                    len(page_drawings.get(pno, [])) >= 40
                    or (page_body_ink is not None and page_body_ink.get(pno, 0.0) >= 0.008)
                )
                if is_cover_candidate:
                    routed[pno] = [Region(page_no=pno, kind="text", bbox=(0.0, 0.02 * page_h, page_w, 0.96 * page_h), region_id=1)]
                elif pno in scanned_pages:
                    routed[pno] = [Region(page_no=pno, kind="text", bbox=(0.0, 0.04 * page_h, page_w, 0.94 * page_h), region_id=1)]
                elif not regs and (page_texts_clean.get(pno, "").strip() or has_dense_vectors_or_ink):
                    lbl = "vector_page_fallback" if not page_texts_clean.get(pno, "").strip() else "text"
                    routed[pno] = [
                        Region(
                            page_no=pno,
                            kind="text",
                            bbox=(0.0, 0.03 * page_h, page_w, 0.96 * page_h),
                            region_id=1,
                            docling_label=lbl,
                        )
                    ]
                else:
                    for rid, rg in enumerate(regs, 1):
                        rg.region_id = rid
                    routed[pno] = regs
                continue

            p_words = page_words_clean.get(pno, [])
            p_draws = page_drawings.get(pno, [])

            page_area_r = max(1.0, page_w * page_h)
            # Ne jamais laisser une grande image de fond (>= 25 % de la page) effacer le texte superposé
            non_text_boxes = [
                r.bbox for r in regs
                if r.kind != "text"
                and not (
                    r.kind == "picture"
                    and ((r.bbox[2] - r.bbox[0]) * (r.bbox[3] - r.bbox[1])) >= 0.25 * page_area_r
                )
            ]
            deduped: list[Region] = []
            for r in regs:
                if r.kind == "text" and not r.separate_text and any(_containment(r.bbox, nt) >= 0.80 for nt in non_text_boxes):
                    continue
                if any(
                    prev.kind == r.kind
                    and (not (r.separate_text or prev.separate_text) or r.docling_label == prev.docling_label)
                    and (_containment(r.bbox, prev.bbox) >= 0.78 or _containment(prev.bbox, r.bbox) >= 0.78)
                    for prev in deduped
                ):
                    continue
                if r.kind == "table" and p_words and _is_borderless_qcm_list(r.bbox, p_words, p_draws):
                    r = Region(page_no=r.page_no, kind="text", bbox=r.bbox, docling_label="qcm_list")
                deduped.append(r)

            # Sauvetage d'une page illustrée/magazine avalée en 1 seule grande `picture` (>= 60 %) sans aucun bloc texte principal
            has_body_content = any(
                (r.kind in ("table", "formula", "toc")) or (r.kind == "text" and not r.separate_text)
                for r in deduped
            )
            if not has_body_content:
                page_has_native_text = bool(page_texts_clean.get(pno, "").strip())
                rescued_deduped: list[Region] = []
                for r in deduped:
                    r_area = (r.bbox[2] - r.bbox[0]) * (r.bbox[3] - r.bbox[1])
                    words_in_pic = sum(1 for w in p_words if _containment(w[:4], r.bbox) >= 0.50)
                    pic_has_text_or_scan = (
                        (pno in scanned_pages)
                        or (not page_has_native_text)
                        or (words_in_pic >= 15)
                        or (len(WORD_RE.findall(r.ocr_text or "")) >= 15)
                    )
                    if (
                        r.kind == "picture"
                        and r.subtype not in ("chart", "flowchart", "schematic")
                        and r_area >= 0.60 * page_area_r
                        and pic_has_text_or_scan
                    ):
                        rescued_deduped.append(
                            Region(
                                page_no=r.page_no,
                                kind="text",
                                bbox=r.bbox,
                                docling_label="giant_picture_text_fallback",
                                confidence=r.confidence,
                                ocr_text=r.ocr_text,
                            )
                        )
                    else:
                        rescued_deduped.append(r)
                deduped = rescued_deduped

            deduped = _merge_same_line_fragments(deduped)
            deduped = _merge_adjacent_captions(deduped)

            split_regs: list[Region] = []
            for r in deduped:
                split_regs.extend(_try_split_two_col_region(r, page_w, p_words, p_draws))

            split_regs = _extract_embedded_centered_headers(split_regs, page_w, p_words)
            merge_native_formulas = (pno not in scanned_pages)

            if pno in scanned_pages:
                scan_page_obj = pdf_pages.get(pno) if pdf_pages else None
                if _is_scanned_poster_or_cover_page(split_regs, scan_page_obj, page_w, page_h, p_words):
                    routed[pno] = [
                        Region(
                            page_no=pno,
                            kind="text",
                            bbox=(0.0, 0.03 * page_h, page_w, 0.97 * page_h),
                            region_id=1,
                            docling_label="scanned_poster",
                        )
                    ]
                    continue
                if scan_page_obj is not None:
                    split_regs = _rescue_scanned_page_uncovered_bands(split_regs, scan_page_obj, pno, page_w, page_h)

            if not _is_multi_column_page(split_regs, page_w):
                page_regions = _route_mono_column_page(
                    split_regs, pno, page_w, page_h, merge_native_formulas=merge_native_formulas
                )
            else:
                barriers = sorted([r for r in split_regs if _is_barrier(r, split_regs, page_w)], key=lambda r: r.bbox[1])
                barrier_ids = {id(b) for b in barriers}
                narrow = [r for r in split_regs if id(r) not in barrier_ids]

                compact_barriers: list[Region] = []
                for b in barriers:
                    if (
                        b.kind == "text"
                        and not b.separate_text
                        and compact_barriers
                        and compact_barriers[-1].kind == "text"
                        and not compact_barriers[-1].separate_text
                        and (b.bbox[1] - compact_barriers[-1].bbox[3]) <= 24.0
                        and abs(b.bbox[0] - compact_barriers[-1].bbox[0]) <= 0.12 * page_w
                        and not any(
                            n.bbox[3] > compact_barriers[-1].bbox[3] and n.bbox[1] < b.bbox[1]
                            for n in narrow
                        )
                    ):
                        compact_barriers[-1].bbox = _union_box([compact_barriers[-1].bbox, b.bbox])
                    else:
                        compact_barriers.append(b)

                page_regions = []
                y_cursor = -1e9
                for bar in compact_barriers:
                    band = [r for r in narrow if y_cursor <= (r.bbox[1] + r.bbox[3]) / 2.0 < bar.bbox[1]]
                    page_regions.extend(_group_band_by_columns(band, pno, page_w, page_h, merge_native_formulas=merge_native_formulas))
                    page_regions.append(bar)
                    # Conserve les régions étroites chevauchant verticalement une barrière
                    y_cursor = bar.bbox[1]

                tail = [r for r in narrow if (r.bbox[1] + r.bbox[3]) / 2.0 >= y_cursor]
                page_regions.extend(_group_band_by_columns(tail, pno, page_w, page_h, merge_native_formulas=merge_native_formulas))

            vlm_count = sum(1 for r in page_regions if r.kind != "picture")
            if (vlm_count > 14 and all(r.kind == "text" and not r.separate_text for r in page_regions)
                    and not _is_multi_column_page(page_regions, page_w)):
                page_regions = [Region(page_no=pno, kind="text", bbox=_union_box([r.bbox for r in page_regions]))]

            # P0 #2 : Fast-Path Pleine Page pour multicolumn, handwritten, forms & prose sur-fragmentée
            if enable_fullpage_fast_path and _should_use_fullpage_fast_path(
                split_regs,
                page_regions,
                pno=pno,
                total_pages=total_pages,
                page_w=page_w,
                page_h=page_h,
                is_scanned=(pno in scanned_pages),
                page_drawings=p_draws,
                page_text=page_txt_p,
                page_words=p_words,
                render_dpi=fullpage_render_dpi,
                render_max_dim=fullpage_render_max_dim,
                min_glyph_px=fullpage_min_glyph_px,
                glyph_guard_min_words=fullpage_glyph_guard_min_words,
            ):
                fp_bbox = (
                    (0.0, 0.0, page_w, page_h)
                    if (total_pages == 1 and enable_monopage_margin_preservation)
                    else (0.0, 0.03 * page_h, page_w, 0.96 * page_h)
                )
                page_regions = [
                    Region(
                        page_no=pno,
                        kind="text",
                        bbox=fp_bbox,
                        region_id=1,
                        docling_label="fullpage_fast_path",
                        # régions texte Docling fines (légendes, encadrés inclus), dans l'ordre de lecture
                        shadow_regions=[
                            Region(
                                page_no=r.page_no,
                                kind=r.kind,
                                bbox=tuple(r.bbox),
                                is_caption=r.is_caption,
                                region_id=r.region_id,
                                docling_label=r.docling_label,
                            )
                            for r in split_regs
                            if r.kind == "text"
                        ],
                    )
                ]
            elif enable_body_coverage_audit and p_words:
                page_regions = _rescue_uncovered_body_text_regions(
                    page_regions,
                    pno,
                    page_w,
                    page_h,
                    p_words,
                    enable_cnd_margin_protection=enable_cnd_margin_protection,
                    preserve_monopage_margins=(total_pages == 1 and enable_monopage_margin_preservation),
                )

            for rid, rg in enumerate(page_regions, 1):
                rg.region_id = rid
            routed[pno] = page_regions

        return routed

    @staticmethod
    def split_region_vertically(
        reg: Region,
        page_h: float,
        page_words: list[tuple[float, float, float, float, str]] | None = None,
        overlap: float = 24.0,
    ) -> list[Region]:
        """Découpe une région texte trop haute en 2 bandes (sur un interstice entre lignes si connu) pour éviter la troncature."""
        x0, y0, x1, y1 = reg.bbox
        h = y1 - y0
        if reg.kind != "text" or h < 0.68 * page_h:
            return [reg]

        mid = (y0 + y1) / 2.0
        cut_y = mid

        if page_words:
            in_words = sorted(
                (w for w in page_words if w[3] > y0 + 10.0 and w[1] < y1 - 10.0 and w[2] > x0 and w[0] < x1),
                key=lambda w: w[1],
            )
            # Regroupe par lignes horizontales et cherche le meilleur interstice dans [38%, 62%] de la hauteur
            intervals: list[tuple[float, float]] = []
            for w in in_words:
                if intervals and w[1] <= intervals[-1][1] + 2.0:
                    intervals[-1] = (intervals[-1][0], max(intervals[-1][1], w[3]))
                else:
                    intervals.append((w[1], w[3]))

            lo_band = y0 + 0.38 * h
            hi_band = y0 + 0.62 * h
            best_gap = -1.0
            for (_, a_y1), (b_y0, _) in zip(intervals, intervals[1:]):
                g_mid = (a_y1 + b_y0) / 2.0
                gap = b_y0 - a_y1
                if lo_band <= g_mid <= hi_band and gap > best_gap:
                    best_gap = gap
                    cut_y = g_mid

            if best_gap >= 3.0:
                return [
                    Region(page_no=reg.page_no, kind="text", bbox=(x0, y0, x1, min(y1, cut_y + 2.0)), docling_label=reg.docling_label),
                    Region(page_no=reg.page_no, kind="text", bbox=(x0, max(y0, cut_y - 2.0), x1, y1), docling_label=reg.docling_label),
                ]

        return [
            Region(page_no=reg.page_no, kind="text", bbox=(x0, y0, x1, min(y1, cut_y + overlap * 0.5)), docling_label=reg.docling_label),
            Region(page_no=reg.page_no, kind="text", bbox=(x0, max(y0, cut_y - overlap * 0.5), x1, y1), docling_label=reg.docling_label),
        ]

    @staticmethod
    def needs_visual_page_triage(
        regs: list[Region],
        pno: int,
        page_w: float,
        page_h: float,
        is_scanned: bool,
        page_ink: float = 0.0,
    ) -> bool:
        """
        Détermine si une page scannée a subi un effondrement de layout Docling (<= 1 bloc générique
        sans tableau ni figure ni TOC) et bénéficie d'un mini-triage visuel Qwen basse résolution.
        """
        if not is_scanned or page_ink < 0.004:
            return False
        if not regs:
            return True
        if any(r.kind in ("toc", "table", "picture") or r.docling_label == "fullpage_fast_path" for r in regs):
            return False
        non_pic = [r for r in regs if r.kind != "picture"]
        if len(non_pic) == 1:
            r = non_pic[0]
            if (r.bbox[3] - r.bbox[1]) >= 0.58 * page_h and (r.bbox[2] - r.bbox[0]) >= 0.55 * page_w:
                return True
        return False

    @staticmethod
    def apply_page_triage_plan(
        regs: list[Region],
        plan: dict | None,
        pno: int,
        page_w: float,
        page_h: float,
        page_words: list[tuple[float, float, float, float, str]] | None = None,
    ) -> list[Region]:
        """
        Applique le JSON `PageTriagePlan` retourné par Qwen pour corriger un effondrement de layout
        sur page scannée (TOC cachée, tableau hybride ignoré, courbe/schéma ignoré, split anti-troncature).
        """
        if not isinstance(plan, dict):
            return regs

        page_kind = str(plan.get("page_kind") or "prose").strip().lower()
        has_missed_table = bool(plan.get("has_missed_table", False))
        has_chart_or_schematic = bool(plan.get("has_chart_or_schematic", False))
        fig_subtype = str(plan.get("figure_subtype") or "none").strip().lower()
        needs_split = bool(plan.get("needs_vertical_split", False))

        base_box = _union_box([r.bbox for r in regs]) if regs else (0.0, 0.04 * page_h, page_w, 0.94 * page_h)
        bx0, by0, bx1, by1 = base_box

        def _parse_y_norm(raw_val) -> tuple[float, float] | None:
            if not isinstance(raw_val, list) or len(raw_val) != 2:
                return None
            try:
                a, b = float(raw_val[0]), float(raw_val[1])
            except Exception:
                return None
            if a > b:
                a, b = b, a
            a = max(0.0, min(1000.0, a))
            b = max(0.0, min(1000.0, b))
            if (b - a) < 95.0:
                return None
            return (a / 1000.0 * page_h, b / 1000.0 * page_h)

        if page_kind == "toc":
            return [Region(page_no=pno, kind="toc", bbox=base_box, region_id=1, docling_label="triage_toc")]

        carved: list[Region] = []
        special_bands: list[tuple[float, float, Literal["table", "picture"], str]] = []

        if has_missed_table and not any(r.kind == "table" for r in regs):
            t_span = _parse_y_norm(plan.get("table_bbox_y_norm"))
            if t_span:
                special_bands.append((max(by0, t_span[0]), min(by1, t_span[1]), "table", ""))
            elif page_kind == "table_dominant":
                return [Region(page_no=pno, kind="table", bbox=base_box, region_id=1, docling_label="triage_table")]

        if has_chart_or_schematic and fig_subtype in ("chart", "flowchart", "schematic") and not any(r.kind == "picture" for r in regs):
            f_span = _parse_y_norm(plan.get("figure_bbox_y_norm"))
            if f_span:
                special_bands.append((max(by0, f_span[0]), min(by1, f_span[1]), "picture", fig_subtype))

        if special_bands:
            special_bands.sort(key=lambda b: b[0])
            cursor_y = by0
            for sy0, sy1, skind, ssub in special_bands:
                if sy0 - cursor_y >= 26.0:
                    carved.append(Region(page_no=pno, kind="text", bbox=(bx0, cursor_y, bx1, sy0), docling_label="triage_text"))
                if sy1 > max(cursor_y, sy0) + 18.0:
                    carved.append(
                        Region(
                            page_no=pno,
                            kind=skind,
                            bbox=(bx0, max(cursor_y, sy0), bx1, sy1),
                            docling_label=f"triage_{skind}",
                            subtype=ssub,
                            confidence=0.85,
                        )
                    )
                cursor_y = max(cursor_y, sy1)
            if by1 - cursor_y >= 26.0:
                carved.append(Region(page_no=pno, kind="text", bbox=(bx0, cursor_y, bx1, by1), docling_label="triage_text"))
            out_regs = carved or regs
        else:
            out_regs = list(regs)

        # Anti-troncature : split vertical des très hautes bandes texte denses
        final_regs: list[Region] = []
        for r in out_regs:
            if r.kind == "text" and (needs_split or (page_words and len(page_words) >= 380)) and (r.bbox[3] - r.bbox[1]) >= 0.72 * page_h:
                final_regs.extend(split_region_vertically(r, page_h, page_words))
            else:
                final_regs.append(r)

        for rid, rg in enumerate(final_regs, 1):
            rg.region_id = rid
        return final_regs

    @staticmethod
    def audit_page_extraction_for_repair(
        pno: int,
        page_blocks: list[dict],
        page_size: tuple[float, float],
        anchor_text: str,
        anchor_words: list[tuple[float, float, float, float, str]],
        block_runtime_meta: dict[int, dict],
        *,
        anchor_source: str = "",
    ) -> list[RepairAction]:
        """
        Contrôleur agentique sélectif : analyse la sortie Passe 1 d'une page face à son ancre
        (PyMuPDF sur natif ou OCR Docling sur scan) et n'émet des `RepairAction` que sur échec avéré.
        """
        pw, ph = page_size
        actions: list[RepairAction] = []
        claimed_slots: set[int] = set()

        # 1. Actions au niveau bloc : boucles pointillés -> TOC, pseudo-tableau aplati -> table, troncature explicite
        for idx, blk in enumerate(page_blocks):
            kind = blk.get("kind", "text")
            if kind == "picture":
                continue
            txt = blk.get("content", "") or ""
            meta = block_runtime_meta.get(idx, {})
            bbox = tuple(blk.get("bbox", (0.0, 0.0, pw, ph)))

            # 1a. Sommaire mal routé en `text` : exige une preuve positive de TOC (jamais un formulaire à pointillés)
            has_positive_toc_signal = (
                is_toc_block_text(txt)
                or _is_toc_page(anchor_text or "", pno)
                or sum(1 for ln in txt.splitlines() if _TOC_LEADER_LINE_RE.search(ln.strip())) >= 3
            ) and not _has_tabular_data_cues(txt)
            if (
                kind == "text"
                and not is_short_form_dot_field(txt, bbox)
                and has_positive_toc_signal
                and (
                    meta.get("stopped_dot_loop")
                    or has_dot_leader_loop(txt)
                    or meta.get("finish_reason") == "length"
                )
            ):
                actions.append(
                    RepairAction(
                        page_no=pno,
                        slot_idx=idx,
                        action="reroute_toc",
                        bbox=bbox,
                        reason="Sommaire confirmé avec boucle pointillés ou troncature routé en texte",
                    )
                )
                claimed_slots.add(idx)
                continue

            # 1b. Tableau aplati dans un bloc `text` (balises HTML partielles ou dense colonnes de chiffres/normes)
            if kind == "text" and idx not in claimed_slots:
                if re.search(r"<(?:tr|td|th)\b", txt, flags=re.I) and "<table" not in txt.lower():
                    actions.append(
                        RepairAction(
                            page_no=pno,
                            slot_idx=idx,
                            action="reroute_table",
                            bbox=bbox,
                            reason="Balises HTML tabulaires orphelines dans un bloc texte",
                        )
                    )
                    claimed_slots.add(idx)
                    continue

            # 1b-bis. Tableau vide après Passe 1 -> sauvetage ciblé systématique bloc par bloc (toutes les tables vides)
            if kind == "table" and idx not in claimed_slots and not txt.strip():
                actions.append(
                    RepairAction(
                        page_no=pno,
                        slot_idx=idx,
                        action="crosscheck_ocr",
                        bbox=bbox,
                        reason="Bloc tableau vide après Passe 1",
                        missing_tokens=[],
                    )
                )
                claimed_slots.add(idx)
                continue

            # 1b-ter. Tableau existant présentant un décalage de sous-colonnes détecté (ex: sous-en-tête vide à droite)
            if kind == "table" and idx not in claimed_slots and detect_table_subcolumn_shift(txt):
                actions.append(
                    RepairAction(
                        page_no=pno,
                        slot_idx=idx,
                        action="reroute_table",
                        bbox=bbox,
                        reason="Décalage de sous-colonnes détecté dans tableau",
                    )
                )
                claimed_slots.add(idx)
                continue

            # 1c. Troncature `finish_reason == "length"` sur un grand bloc `text` -> zoom sur le tiers inférieur
            if kind == "text" and meta.get("finish_reason") == "length" and idx not in claimed_slots:
                x0, y0, x1, y1 = bbox
                if (y1 - y0) >= 0.35 * ph:
                    zoom_y0 = max(y0, y0 + 0.58 * (y1 - y0))
                    actions.append(
                        RepairAction(
                            page_no=pno,
                            slot_idx=idx,
                            action="zoom_reread",
                            bbox=(x0, zoom_y0, x1, y1),
                            reason="Troncature finish_reason=length en bas de région",
                        )
                    )
                    claimed_slots.add(idx)

        # 2. Actions basées sur l'ancre OCR / PyMuPDF (déficit bas de page, normes ou nombres manquants)
        ref_text = (anchor_text or "").strip()
        if not ref_text and not anchor_words:
            return actions

        full_ext = "\n".join(b.get("content", "") for b in page_blocks if b.get("kind") != "picture")
        if is_toc_block_text(full_ext) or any(b.get("kind") == "toc" for b in page_blocks):
            return actions

        ref_words_list = WORD_RE.findall(ref_text)
        ext_words_list = WORD_RE.findall(LATEX_CMD_NOISE_RE.sub(" ", full_ext))
        ref_wc = len(ref_words_list)
        ext_wc = len(ext_words_list)

        # 2a. Déficit bas de page (ex: formule Reynolds coupée p. 11)
        if ref_wc >= 35 and anchor_words and (ext_wc / max(1, ref_wc)) < 0.78:
            ext_norm = strip_accents(full_ext).lower()
            bot_words = [w for w in anchor_words if w[1] >= 0.62 * ph and w[3] <= 0.94 * ph and len(w[4]) >= 4]
            if len(bot_words) >= 6:
                missing_bot = [w for w in bot_words if strip_accents(w[4]).lower() not in ext_norm]
                if (len(missing_bot) / len(bot_words)) >= 0.45:
                    sub_box = (
                        max(0.0, min(w[0] for w in missing_bot) - 12.0),
                        max(0.0, min(w[1] for w in missing_bot) - 14.0),
                        min(pw, max(w[2] for w in missing_bot) + 12.0),
                        min(ph, max(w[3] for w in missing_bot) + 12.0),
                    )
                    # Rattache au dernier bloc non-image de la page
                    target_slot = max((i for i, b in enumerate(page_blocks) if b.get("kind") != "picture"), default=-1)
                    if target_slot >= 0 and target_slot not in claimed_slots:
                        actions.append(
                            RepairAction(
                                page_no=pno,
                                slot_idx=target_slot,
                                action="zoom_reread",
                                bbox=sub_box,
                                reason=f"Déficit bas de page ({len(missing_bot)}/{len(bot_words)} mots d'ancre absents)",
                            )
                        )
                        claimed_slots.add(target_slot)

        # 2b. Rappel normes CND ou rappel numérique très faible (ex: valeurs mAP omises dans un tableau)
        raw_ref_norm = COPYRIGHT_YEAR_ISO_RE.sub(" ", ref_text.replace("\xa0", " "))
        ref_norms = {re.sub(r"\s+", " ", m.group(1).upper()).strip() for m in STRICT_NORM_RE.finditer(raw_ref_norm)}
        ext_norms = {re.sub(r"\s+", " ", m.group(1).upper()).strip() for m in STRICT_NORM_RE.finditer(full_ext)}
        missing_norms = sorted(ref_norms - ext_norms)

        ref_nums = extract_numeric_tokens(ref_text)
        ext_nums = extract_numeric_tokens(full_ext)
        missing_nums = sorted(ref_nums - ext_nums)
        low_num_recall = len(ref_nums) >= 8 and (len(ext_nums & ref_nums) / len(ref_nums)) < 0.55

        if (len(missing_norms) >= 2 or low_num_recall) and page_blocks:
            # Cible prioritairement TOUS les blocs `table` déficitaires sur la page (ex: multi-tables ISO),
            # sinon le plus grand bloc `table` ou `text` non encore réclamé.
            candidates = [
                i for i, b in enumerate(page_blocks)
                if b.get("kind") in ("table", "text") and i not in claimed_slots
            ]
            if candidates:
                tokens_hint = (missing_norms + missing_nums)[:18]
                reason_str = (
                    f"Normes manquantes ({len(missing_norms)})"
                    if len(missing_norms) >= 2
                    else f"Rappel numérique faible ({len(ext_nums & ref_nums)}/{len(ref_nums)})"
                )
                multi_table_targets: list[int] = []
                if len(missing_norms) >= 2 and anchor_words:
                    for i in candidates:
                        if page_blocks[i].get("kind") != "table":
                            continue
                        bb_i = page_blocks[i]["bbox"]
                        blk_ref_txt = " ".join(
                            w[4] for w in anchor_words
                            if w[2] > bb_i[0] - 6.0 and w[0] < bb_i[2] + 6.0 and w[3] > bb_i[1] - 6.0 and w[1] < bb_i[3] + 6.0
                        )
                        blk_ref_norms = {
                            re.sub(r"\s+", " ", m.group(1).upper()).strip()
                            for m in STRICT_NORM_RE.finditer(COPYRIGHT_YEAR_ISO_RE.sub(" ", blk_ref_txt.replace("\xa0", " ")))
                        }
                        if blk_ref_norms & set(missing_norms):
                            multi_table_targets.append(i)

                chosen_slots = multi_table_targets if multi_table_targets else [
                    max(
                        candidates,
                        key=lambda i: (
                            1 if page_blocks[i].get("kind") == "table" else 0,
                            (page_blocks[i]["bbox"][2] - page_blocks[i]["bbox"][0]) * (page_blocks[i]["bbox"][3] - page_blocks[i]["bbox"][1]),
                        ),
                    )
                ]
                for target_slot in chosen_slots:
                    actions.append(
                        RepairAction(
                            page_no=pno,
                            slot_idx=target_slot,
                            action="crosscheck_ocr",
                            bbox=tuple(page_blocks[target_slot]["bbox"]),
                            reason=reason_str,
                            missing_tokens=tokens_hint,
                        )
                    )
                    claimed_slots.add(target_slot)

        # 2c. Déficit de prose bloc-par-bloc sur toute la hauteur de page (couche PyMuPDF native uniquement)
        # Protège contre les omissions silencieuses de paragraphes au-dessus d'une équation (ex: C2 P31 B00, C1 P08 B02)
        if anchor_source == "pymupdf" and anchor_words and page_blocks:
            non_pic_bboxes = [
                (i, tuple(b["bbox"]))
                for i, b in enumerate(page_blocks)
                if b.get("kind") != "picture" and len(b.get("bbox") or ()) == 4
            ]
            for idx, blk in enumerate(page_blocks):
                if blk.get("kind") != "text" or idx in claimed_slots:
                    continue
                bb = blk.get("bbox")
                if not bb or len(bb) != 4:
                    continue
                bx0, by0, bx1, by1 = bb
                # Attribue les mots PyMuPDF dont le centre tombe dans ce bloc (hors chevauchement strict d'un frère)
                own_words: list[tuple[float, float, float, float, str]] = []
                for w in anchor_words:
                    cx = 0.5 * (w[0] + w[2])
                    cy = 0.5 * (w[1] + w[3])
                    if not (bx0 - 4.0 <= cx <= bx1 + 4.0 and by0 - 4.0 <= cy <= by1 + 4.0):
                        continue
                    in_sibling = any(
                        oi != idx and (ob[0] + 2.0 <= cx <= ob[2] - 2.0 and ob[1] + 2.0 <= cy <= ob[3] - 2.0)
                        for oi, ob in non_pic_bboxes
                    )
                    if not in_sibling:
                        own_words.append(w)
                if not own_words:
                    continue
                bwc_all = len(WORD_RE.findall(" ".join(w[4] for w in own_words)))
                if bwc_all < 25:
                    continue
                ext_blk = blk.get("content", "") or ""
                ewc_blk = len(WORD_RE.findall(LATEX_CMD_NOISE_RE.sub(" ", ext_blk)))
                if (ewc_blk / max(1, bwc_all)) >= 0.55:
                    continue
                long_words: list[str] = []
                for w in own_words:
                    alpha = re.sub(r"[^A-Za-zÀ-ÿ]", "", w[4])
                    if len(alpha) >= 4:
                        long_words.append(strip_accents(alpha).lower())
                if len(long_words) < 10:
                    continue
                ext_norm_blk = strip_accents(ext_blk).lower()
                missing_long = [lw for lw in long_words if lw not in ext_norm_blk]
                if len(missing_long) >= 8 and (len(missing_long) / len(long_words)) >= 0.45:
                    actions.append(
                        RepairAction(
                            page_no=pno,
                            slot_idx=idx,
                            action="reread_deficit",
                            bbox=(bx0, by0, bx1, by1),
                            reason=f"Déficit prose bloc natif ({ewc_blk}/{bwc_all} mots, {len(missing_long)}/{len(long_words)} mots longs absents)",
                            missing_tokens=list(dict.fromkeys(missing_long))[:24],
                        )
                    )
                    claimed_slots.add(idx)

        return actions

# Alias rétro-compatibles vers les méthodes de classe
is_short_form_dot_field = LayoutRouter.is_short_form_dot_field
is_toc_block_text = LayoutRouter.is_toc_block_text
split_mixed_toc_and_prose = LayoutRouter.split_mixed_toc_and_prose
visible_toc_spans = LayoutRouter.visible_toc_spans
restore_toc_folios = LayoutRouter.restore_toc_folios
_has_tabular_data_cues = LayoutRouter._has_tabular_data_cues
_is_toc_page = LayoutRouter._is_toc_page
_is_picture_actually_table = LayoutRouter._is_picture_actually_table
_rescue_shattered_vector_grid_table = LayoutRouter._rescue_shattered_vector_grid_table
_should_use_fullpage_fast_path = LayoutRouter._should_use_fullpage_fast_path
_median_rendered_word_height_px = LayoutRouter._median_rendered_word_height_px
_rescue_uncovered_body_text_regions = LayoutRouter._rescue_uncovered_body_text_regions
_rescue_uncovered_raster_figures = LayoutRouter._rescue_uncovered_raster_figures
_filter_recurring_and_margin_pictures = LayoutRouter._filter_recurring_and_margin_pictures
_rescue_scanned_page_uncovered_bands = LayoutRouter._rescue_scanned_page_uncovered_bands
_is_scanned_poster_or_cover_page = LayoutRouter._is_scanned_poster_or_cover_page
_merge_same_line_fragments = LayoutRouter._merge_same_line_fragments
_merge_adjacent_captions = LayoutRouter._merge_adjacent_captions
_try_split_two_col_region = LayoutRouter._try_split_two_col_region
_is_multi_column_page = LayoutRouter._is_multi_column_page
_route_mono_column_page = LayoutRouter._route_mono_column_page
_estimate_col_spans = LayoutRouter._estimate_col_spans
_spans_incompatible = LayoutRouter._spans_incompatible
_split_band_by_ycut = LayoutRouter._split_band_by_ycut
_group_single_band_by_columns = LayoutRouter._group_single_band_by_columns
_group_band_by_columns = LayoutRouter._group_band_by_columns
_extract_embedded_centered_headers = LayoutRouter._extract_embedded_centered_headers
_is_barrier = LayoutRouter._is_barrier
_is_borderless_qcm_list = LayoutRouter._is_borderless_qcm_list
compute_safe_clip_rect = LayoutRouter.compute_safe_clip_rect
build_page_regions = LayoutRouter.build_page_regions
split_region_vertically = LayoutRouter.split_region_vertically
needs_visual_page_triage = LayoutRouter.needs_visual_page_triage
apply_page_triage_plan = LayoutRouter.apply_page_triage_plan
audit_page_extraction_for_repair = LayoutRouter.audit_page_extraction_for_repair

__all__ = [
    "LayoutRouter",
    "is_short_form_dot_field",
    "is_toc_block_text",
    "split_mixed_toc_and_prose",
    "visible_toc_spans",
    "restore_toc_folios",
    "_has_tabular_data_cues",
    "_is_toc_page",
    "_is_picture_actually_table",
    "_rescue_shattered_vector_grid_table",
    "_should_use_fullpage_fast_path",
    "_median_rendered_word_height_px",
    "_rescue_uncovered_body_text_regions",
    "_rescue_uncovered_raster_figures",
    "_filter_recurring_and_margin_pictures",
    "_rescue_scanned_page_uncovered_bands",
    "_is_scanned_poster_or_cover_page",
    "_merge_same_line_fragments",
    "_merge_adjacent_captions",
    "_try_split_two_col_region",
    "_is_multi_column_page",
    "_route_mono_column_page",
    "_estimate_col_spans",
    "_spans_incompatible",
    "_split_band_by_ycut",
    "_group_single_band_by_columns",
    "_group_band_by_columns",
    "_extract_embedded_centered_headers",
    "_is_barrier",
    "_is_borderless_qcm_list",
    "compute_safe_clip_rect",
    "build_page_regions",
    "split_region_vertically",
    "needs_visual_page_triage",
    "apply_page_triage_plan",
    "audit_page_extraction_for_repair",
]
