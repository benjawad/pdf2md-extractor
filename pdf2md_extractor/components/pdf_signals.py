"""Extraction de signaux PDF (PyMuPDF render_mode=3, encre/trim, légendes, bandeaux, Docling)."""

import math
import re
from collections import Counter
from typing import Literal

from .models import Region, _box_overlap_ratio, _containment
from .taxonomy import (
    CND_PROTECTED_MARGIN_LINE_RE,
    DOCLING_CHART_CLASSES,
    DOCLING_FLOWCHART_CLASSES,
    DOCLING_PHOTO_CLASSES,
    DOCLING_SCHEMATIC_CLASSES,
    FORMULA_LABELS,
    NUMERIC_TOKEN_RE,
    PICTURE_LABELS,
    PUBLISHER_FOOTER_LINE_RE,
    ROMAN_MAP,
    SUBSTANTIVE_BOTTOM_CONTENT_RE,
    TABLE_LABELS,
    TOC_LABELS,
    WORD_RE,
    _REF_ID_PAT,
    is_probable_running_footer,
    strip_accents,
)

_FIG_CAPTION_ONLY_RE = re.compile(r"^(?:Figures?|Figs?\.?)\s+", re.I)

_TAB_CAPTION_ONLY_RE = re.compile(r"^(?:Tableaux?|Tables?|Tabellen?|Tabs?\.?)\s+", re.I)

_PANEL_PAREN_RE = re.compile(r"\(([a-l])\)")

_PANEL_UPPER_QCM_RE = re.compile(
    r"\b(?:quelle(?:\(s\)|s)?\s+courbe(?:\(s\)|s)?|quel\s+est\s+le\s+sch[ée]ma|quelle(?:\(s\)|s)?\s+figure(?:\(s\)|s)?)\b",
    re.I,
)

_DEEP_MARGIN_CHAPTER_HDR_RE = re.compile(
    r"^\s*(?:\d{1,4}\s+)?(?:CHAPITRE|CHAPTER|PARTIE|PART|ANNEXE|ANNEX|ANHANG|APPENDIX)\s+"
    r"(?:[IVXLCDM]+\b|\d+\b|[A-Z](?=\s|$|[:–—.]))",
    re.I,
)

class PDFSignalExtractor:
    """Extrait les signaux géométriques, textuels et visuels depuis PyMuPDF et Docling."""

    @staticmethod
    def compute_body_ink_ratio(page, top: float = 0.08, bot: float = 0.90) -> float:
        """Mesure le ratio de pixels sombres dans la zone utile du corps de page (distingue scan vs verso blanc)."""
        import pymupdf
        from PIL import Image

        pw, ph = page.rect.width, page.rect.height
        clip = pymupdf.Rect(0.03 * pw, top * ph, 0.97 * pw, bot * ph) & page.rect
        if clip.is_empty:
            return 0.0
        pix = page.get_pixmap(dpi=72, clip=clip)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples).convert("L")
        raw = img.tobytes()
        if not raw:
            return 0.0
        dark = sum(1 for b in raw if b < 230)
        return dark / len(raw)

    @staticmethod
    def compute_band_ink_and_trim(page, gy0: float, gy1: float, dark_threshold: int = 185) -> tuple[float, float, float]:
        """
        Mesure l'encre sombre (< dark_threshold, évitant les fonds pastel/illustrés) d'une bande horizontale
        [gy0, gy1] sur page scannée et resserre verticalement aux lignes réellement imprimées.
        """
        import pymupdf
        from PIL import Image

        pw = page.rect.width
        clip = pymupdf.Rect(0.03 * pw, gy0, 0.97 * pw, gy1) & page.rect
        if clip.is_empty or clip.height < 4:
            return 0.0, gy0, gy0
        pix = page.get_pixmap(dpi=72, clip=clip)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples).convert("L")
        w_px, h_px = img.size
        if w_px <= 0 or h_px <= 0:
            return 0.0, gy0, gy0
        raw = img.tobytes()
        min_dark_row = 2 if w_px > 40 else 1
        active_rows: list[int] = []
        for r in range(h_px):
            row_slice = raw[r * w_px : (r + 1) * w_px]
            if sum(1 for b in row_slice if b < dark_threshold) >= min_dark_row:
                active_rows.append(r)
        if not active_rows:
            return 0.0, gy0, gy0
        r0, r1 = active_rows[0], active_rows[-1]
        span_y = gy1 - gy0
        ty0 = max(gy0, gy0 + (r0 / h_px) * span_y - 3.0)
        ty1 = min(gy1, gy0 + ((r1 + 1) / h_px) * span_y + 3.0)
        sub_bytes = raw[r0 * w_px : (r1 + 1) * w_px]
        ink = sum(1 for b in sub_bytes if b < dark_threshold) / max(1, len(sub_bytes))
        return ink, ty0, ty1

    @staticmethod
    def compute_region_thumbnail_sig(page, bbox: tuple[float, float, float, float]) -> bytes:
        """Signature visuelle 16x16 niveaux de gris pour distinguer logos récurrents vs figures scientifiques."""
        import pymupdf
        from PIL import Image

        clip = pymupdf.Rect(*bbox) & page.rect
        if clip.is_empty or clip.width < 2 or clip.height < 2:
            return b""
        pix = page.get_pixmap(dpi=72, clip=clip)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples).convert("L").resize((16, 16))
        return img.tobytes()

    @staticmethod
    def extract_vector_figure_text(
        bbox: tuple[float, float, float, float],
        page_words: list[tuple[float, float, float, float, str]],
    ) -> str:
        """Extrait proprement les étiquettes/références textuelles d'une figure vectorielle sans appel VLM."""
        x0, y0, x1, y1 = bbox
        inside: list[tuple[float, float, float, float, str]] = []
        for w in page_words:
            cx = (w[0] + w[2]) / 2.0
            cy = (w[1] + w[3]) / 2.0
            if (x0 - 2.0) <= cx <= (x1 + 2.0) and (y0 - 2.0) <= cy <= (y1 + 2.0):
                inside.append(w)
        if len(inside) < 4:
            return ""

        inside.sort(key=lambda w: (round(w[3] / 4.0), w[0]))
        lines: list[str] = []
        cur: list[tuple[float, float, float, float, str]] = []
        cur_y1 = -1e9
        for w in inside:
            if cur and abs(w[3] - cur_y1) > 5.0:
                s = " ".join(it[4] for it in sorted(cur, key=lambda z: z[0])).strip()
                if s and not re.fullmatch(r"[A-Za-z.,;:+\-–—()]{1,2}", s):
                    lines.append(s)
                cur = []
            cur.append(w)
            cur_y1 = w[3] if len(cur) == 1 else (cur_y1 * 0.7 + w[3] * 0.3)
        if cur:
            s = " ".join(it[4] for it in sorted(cur, key=lambda z: z[0])).strip()
            if s and not re.fullmatch(r"[A-Za-z.,;:+\-–—()]{1,2}", s):
                lines.append(s)

        joined = "\n".join(lines).strip()
        meaningful = [tok for tok in WORD_RE.findall(joined) if len(tok) >= 2]
        return joined if len(meaningful) >= 4 else ""

    @staticmethod
    def extract_pdf_captions_from_words(
        page_words: list[tuple[float, float, float, float, str]],
    ) -> list[tuple[str, tuple[float, float, float, float]]]:
        """
        Extrait les légendes (`Figure X – ...`, `Tableau Y : ...`) depuis les mots PyMuPDF
        en séparant strictement les colonnes sur chaque ligne (écart horizontal > 24 pt).
        """
        if not page_words:
            return []

        sorted_w = sorted(page_words, key=lambda w: (round(w[3] / 4.0), w[0]))
        rows: list[list[tuple[float, float, float, float, str]]] = []
        cur_y1 = -1e9
        for w in sorted_w:
            if rows and abs(w[3] - cur_y1) > 4.0:
                rows.append([])
            if not rows:
                rows.append([])
            rows[-1].append(w)
            cur_y1 = w[3] if len(rows[-1]) == 1 else (cur_y1 * 0.7 + w[3] * 0.3)

        segments: list[tuple[str, tuple[float, float, float, float]]] = []
        for rwords in rows:
            rw = sorted(rwords, key=lambda w: w[0])
            seg_w: list[tuple[float, float, float, float, str]] = [rw[0]]
            for w in rw[1:]:
                if w[0] - seg_w[-1][2] > 24.0:
                    txt = " ".join(it[4] for it in seg_w).strip()
                    bb = (
                        min(it[0] for it in seg_w),
                        min(it[1] for it in seg_w),
                        max(it[2] for it in seg_w),
                        max(it[3] for it in seg_w),
                    )
                    if txt:
                        segments.append((txt, bb))
                    seg_w = [w]
                else:
                    seg_w.append(w)
            txt = " ".join(it[4] for it in seg_w).strip()
            bb = (
                min(it[0] for it in seg_w),
                min(it[1] for it in seg_w),
                max(it[2] for it in seg_w),
                max(it[3] for it in seg_w),
            )
            if txt:
                segments.append((txt, bb))

        cap_start_re = re.compile(
            rf"^((?:Figures?|Figs?\.?|Tableaux?|Tables?|Tabellen?|Tabs?\.?)\s+{_REF_ID_PAT})\s*[:–—-]\s*(.{{4,}})$",
            re.I,
        )
        stop_next_re = re.compile(
            rf"^(?:(?:Figures?|Figs?\.?|Tableaux?|Tables?|Tabellen?|Tabs?\.?)\s+{_REF_ID_PAT}\b|\d+\.\d+|#{{1,6}}\s+|[-*•]\s+)",
            re.I,
        )

        captions: list[tuple[str, tuple[float, float, float, float]]] = []
        used: set[int] = set()
        for i, (txt, bb) in enumerate(segments):
            if i in used or not cap_start_re.match(txt):
                continue
            sx0, sy0, sx1, cy1 = bb
            cx0, cx1 = sx0, sx1
            acc_txt = txt
            line_height = bb[3] - bb[1]
            while True:
                best_j = None
                for j, (ntxt, nbb) in enumerate(segments):
                    if j <= i or j in used:
                        continue
                    nx0, ny0, nx1, _ny1 = nbb
                    gap_y = ny0 - cy1
                    aligned_left = abs(nx0 - sx0) <= 18.0 and nx1 <= max(sx1, sx0 + 250.0) + 25.0
                    centered_cont = (sx1 - sx0) >= 240.0 and (sx0 - 12.0) <= nx0 <= (sx1 + 12.0) and nx1 <= (sx1 + 12.0)
                    same_size = 0.8 * line_height <= _ny1 - ny0 <= 1.25 * line_height
                    if same_size and -2.0 <= gap_y <= 0.6 * line_height and _ny1 > cy1 and (aligned_left or centered_cont):
                        best_j = j
                        break
                if best_j is None:
                    break
                ntxt, nbb = segments[best_j]
                if stop_next_re.match(ntxt) or re.match(r"^\d{1,2}\s+[A-ZÉÈÊÀÂÎÔÛÇ]", ntxt):
                    break
                if acc_txt.rstrip().endswith(".") and re.match(r"^[A-ZÉÈÊÀÂÎÔÛÇ]", ntxt):
                    break
                used.add(best_j)
                acc_txt = acc_txt.rstrip() + " " + ntxt.lstrip()
                cx0 = min(cx0, nbb[0])
                cx1 = max(cx1, nbb[2])
                cy1 = nbb[3]
            captions.append((acc_txt.strip(), (cx0, sy0, cx1, cy1)))
        return captions

    @staticmethod
    def select_figure_caption(
        fig_bbox: tuple[float, float, float, float],
        page_captions: list[tuple[str, tuple[float, float, float, float]]],
        all_fig_bboxes: list[tuple[float, float, float, float]] | None = None,
    ) -> list[str]:
        """
        Associe à une figure sa légende prioritaire en cherchant TOUJOURS en dessous
        (`y_caption >= y_fig_bottom`, même colonne X) avant de regarder dedans ou au-dessus.
        """
        if not page_captions:
            return []
        fx0, fy0, fx1, fy1 = fig_bbox
        fw = max(1.0, fx1 - fx0)
        other_figs = [fb for fb in (all_fig_bboxes or []) if fb != fig_bbox]

        def _same_col(cb: tuple[float, float, float, float]) -> bool:
            ov = min(fx1, cb[2]) - max(fx0, cb[0])
            cw = max(1.0, cb[2] - cb[0])
            return ov >= min(20.0, 0.25 * min(fw, cw))

        fig_caps = [(c, cb) for c, cb in page_captions if not _TAB_CAPTION_ONLY_RE.match(c.strip())]
        pool = fig_caps if fig_caps else page_captions

        # 1. Priorité absolue : légende EN DESSOUS de la figure dans la même colonne X
        below: list[tuple[float, str]] = []
        for cap, cb in pool:
            if not _same_col(cb):
                continue
            gap = cb[1] - fy1
            if -8.0 <= gap <= 75.0:
                # Vérifie qu'aucune autre figure ne s'intercale entre cette figure et la légende
                blocked = any(
                    min(fx1, ob[2]) > max(fx0, ob[0]) and ob[1] >= fy1 - 4.0 and ob[3] <= cb[1] + 4.0
                    for ob in other_figs
                )
                if not blocked:
                    below.append((max(0.0, gap), cap))
        if below:
            below.sort(key=lambda z: z[0])
            return [below[0][1]]

        # 2. Légende incluse à l'intérieur de la bbox figure
        inside = [cap for cap, cb in pool if _containment(cb, fig_bbox) >= 0.70]
        if inside:
            return [inside[0]]

        # 3. Secours uniquement si aucune légende dessous : légende AU-DESSUS non bloquée
        above: list[tuple[float, str]] = []
        for cap, cb in pool:
            if not _same_col(cb):
                continue
            gap = fy0 - cb[3]
            if -8.0 <= gap <= 50.0:
                blocked = any(
                    min(fx1, ob[2]) > max(fx0, ob[0]) and ob[3] <= fy0 + 4.0 and ob[1] >= cb[3] - 4.0
                    for ob in other_figs
                )
                if not blocked:
                    above.append((max(0.0, gap), cap))
        if above:
            above.sort(key=lambda z: z[0])
            return [above[0][1]]

        return []

    @staticmethod
    def detect_figure_panel_markers(
        caption_text: str = "",
        crop_text: str = "",
        surrounding_qcm_text: str = "",
    ) -> list[str]:
        """
        Détecte si une figure est multi-panneaux (>= 2 repères `(a)..(d)` ou `A, B, C, D`)
        depuis sa légende, le texte OCR/vectoriel du crop ou le contexte QCM immédiat.
        """
        # 1. Repères entre parenthèses `(a)`, `(b)`, `(c)`, `(d)` dans la légende ou le crop
        seen_p: list[str] = []
        for src in (caption_text or "", crop_text or ""):
            for m in _PANEL_PAREN_RE.finditer(src):
                tok = f"({m.group(1)})"
                if tok not in seen_p:
                    seen_p.append(tok)
        if len(seen_p) >= 2:
            return seen_p

        # 2. Repères majuscules `A, B, C, D` isolés dans le crop ou la légende
        upper_hits: list[str] = []
        for tok in re.findall(r"(?:^|[\s,(;/])([A-D])(?=$|[\s,.;:)/])", crop_text or ""):
            if tok not in upper_hits:
                upper_hits.append(tok)
        if len(upper_hits) >= 2 and "A" in upper_hits and "B" in upper_hits:
            return sorted(upper_hits)

        cap_upper = re.findall(r"\b([A-D])\s*[,;/]\s*([A-D])\b", caption_text or "")
        if cap_upper:
            flat = sorted({x for pair in cap_upper for x in pair})
            if len(flat) >= 2:
                return flat

        # 3. Contexte QCM entourant une figure bitmap à 4 panneaux (ex: "Quelle(s) courbe(s)... A. B. C. D.")
        if surrounding_qcm_text and _PANEL_UPPER_QCM_RE.search(surrounding_qcm_text):
            return ["A", "B", "C", "D"]

        return []

    @staticmethod
    def extract_clean_pdf_pages(
        pdf,
        *,
        enable_cnd_margin_protection: bool = True,
        enable_monopage_margin_preservation: bool = True,
    ) -> tuple[dict[int, str], dict[int, list[tuple[float, float, float, float, str]]]]:
        """
        Extrait le texte et les mots visibles dédupliqués de chaque page PyMuPDF :
        - Filtre les spans invisibles (render_mode == 3 ou opacité nulle via get_texttrace)
        - Sur documents multi-pages (`total_pages >= 2`), filtre les bandeaux d'en-tête / pied de page
          courants et mentions légales éditeur tout en protégeant les lignes CND / notes / sources
        - Sur documents mono-page (`total_pages == 1`, `enable_monopage_margin_preservation=True`),
          désactive le filtrage géométrique aveugle pour laisser LightOnOCR-3 gérer nativement les marges
        - Déduplique les couches de glyphes superposées (ex: Annales Cofrend p. 18, 26, 28, 34)
        - Regroupe les lignes par ligne de base y1 et ignore les numéros de page isolés tout en bas
        """
        clean_texts: dict[int, str] = {}
        clean_words_by_page: dict[int, list[tuple[float, float, float, float, str]]] = {}
        total_pages = len(pdf)
        preserve_monopage_margins = (total_pages == 1) and bool(enable_monopage_margin_preservation)

        for idx in range(total_pages):
            pno = idx + 1
            page = pdf[idx]
            pw, ph = page.rect.width, page.rect.height

            inv_boxes: list[tuple[float, float, float, float]] = []
            try:
                for tr in page.get_texttrace():
                    if tr.get("type") == 3 or tr.get("opacity", 1.0) <= 0.01:
                        bb = tr.get("bbox")
                        if bb:
                            inv_boxes.append((float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])))
            except Exception:
                pass

            raw_words = page.get_text("words")
            top_cut = 0.0 if preserve_monopage_margins else (0.035 * ph if pno == 1 else 0.072 * ph)
            bot_cut = ph if preserve_monopage_margins else (0.948 * ph)
            outer_top = 0.0 if preserve_monopage_margins else (0.015 * ph if enable_cnd_margin_protection else top_cut)
            outer_bot = ph if preserve_monopage_margins else (0.985 * ph if enable_cnd_margin_protection else bot_cut)

            candidates = sorted(
                raw_words,
                key=lambda w: (round(w[1], 1), -(w[2] - w[0]), w[0]),
            )
            accepted_by_band: dict[int, list[tuple[float, float, float, float]]] = {}
            kept_full: list[tuple[float, float, float, float, str, int, int, int]] = []

            for w in candidates:
                x0, y0, x1, y1, txt, bno, lno, wno = w[:8]
                if x1 <= 0 or y1 <= 0 or x0 >= pw or y0 >= ph:
                    continue
                if y1 <= outer_top or y0 >= outer_bot:
                    continue
                wbox = (float(x0), float(y0), float(x1), float(y1))
                if inv_boxes and any(_box_overlap_ratio(wbox, ib) >= 0.60 for ib in inv_boxes):
                    continue

                band_k = int(y0 // 10.0)
                nearby = (
                    accepted_by_band.get(band_k - 1, [])
                    + accepted_by_band.get(band_k, [])
                    + accepted_by_band.get(band_k + 1, [])
                )
                if any(_box_overlap_ratio(wbox, ab) >= 0.50 for ab in nearby):
                    continue

                accepted_by_band.setdefault(band_k, []).append(wbox)
                kept_full.append((float(x0), float(y0), float(x1), float(y1), str(txt), int(bno), int(lno), int(wno)))

            kept_full.sort(key=lambda item: (round(item[3] / 4.0), item[0]))
            lines_out: list[str] = []
            words_out: list[tuple[float, float, float, float, str]] = []

            def flush_line(lwords: list[tuple[float, float, float, float, str]]):
                if not lwords:
                    return
                ordered_w = sorted(lwords, key=lambda z: z[0])
                line_str = " ".join(it[4] for it in ordered_w).strip()
                if not line_str or (not preserve_monopage_margins and PUBLISHER_FOOTER_LINE_RE.match(line_str)):
                    return
                min_y0 = min(it[1] for it in ordered_w)
                max_y1 = max(it[3] for it in ordered_w)
                if not preserve_monopage_margins:
                    in_extreme_margin = (max_y1 <= top_cut) or (min_y0 >= bot_cut)
                    if in_extreme_margin:
                        if not (enable_cnd_margin_protection and CND_PROTECTED_MARGIN_LINE_RE.match(line_str)):
                            return
                if pno > 1 and min_y0 >= 0.89 * ph and re.fullmatch(r"(?:\d{1,3}|[ivxlcdm]{1,6})", line_str, re.I):
                    return
                lines_out.append(line_str)
                words_out.extend(ordered_w)

            cur_line_words: list[tuple[float, float, float, float, str]] = []
            cur_y1 = -1e9
            for x0, y0, x1, y1, txt, *_ in kept_full:
                if cur_line_words and abs(y1 - cur_y1) > 4.5:
                    flush_line(cur_line_words)
                    cur_line_words = []
                cur_line_words.append((x0, y0, x1, y1, txt))
                cur_y1 = y1 if len(cur_line_words) == 1 else (cur_y1 * 0.7 + y1 * 0.3)

            flush_line(cur_line_words)
            clean_texts[pno] = "\n".join(lines_out)
            clean_words_by_page[pno] = words_out

        return clean_texts, clean_words_by_page

    @staticmethod
    def _collapse_spaced_header_segment(seg: list[tuple[float, float, float, float, str]]) -> str:
        """Reconstruit un en-tête à crénage éclaté (`I S O 2 0 4 8 4 : 2 0 1 7 ( E )` -> `ISO 20484:2017(E)`)."""
        seg_sorted = sorted(seg, key=lambda w: w[0])
        single_cnt = sum(1 for w in seg_sorted if len(w[4]) == 1)
        if len(seg_sorted) >= 6 and (single_cnt / len(seg_sorted)) >= 0.70:
            parts: list[str] = [seg_sorted[0][4]]
            for prev_w, cur_w in zip(seg_sorted, seg_sorted[1:]):
                gap = cur_w[0] - prev_w[2]
                if gap > 4.2:
                    parts.append(" ")
                parts.append(cur_w[4])
            return "".join(parts).strip()
        return " ".join(w[4] for w in seg_sorted).strip()

    @staticmethod
    def extract_running_headers(
        pdf,
        excluded_bboxes_by_page: dict[int, list[tuple[float, float, float, float]]] | None = None,
    ) -> dict[int, str]:
        r"""
        Extrait l'en-tête courant supérieur de chaque page (pour `source_standard` et changements de chapitre) :
        - borné à `y < 60 pt` (et hors de toute bbox de tableau ou figure) ;
        - reconstruit les en-têtes à crénage éclaté (`ISO 20484:2017(E)`) ;
        - tolère un en-tête de chapitre préfixé par un folio (`^\d+\s+CHAPITRE\b`) en marge haute (`60..88 pt`)
          uniquement si la bande `< 60 pt` est vide et strictement hors des tableaux/figures.
        """
        headers: dict[int, str] = {}
        for idx in range(len(pdf)):
            pno = idx + 1
            page = pdf[idx]
            pw, ph = page.rect.width, page.rect.height
            top_cut = min(36.0, 0.045 * ph) if pno == 1 else min(60.0, 0.078 * ph)
            excl = (excluded_bboxes_by_page or {}).get(pno) or []
            raw_words = page.get_text("words")

            def _is_excluded(wbox: tuple[float, float, float, float]) -> bool:
                if not excl:
                    return False
                cx = (wbox[0] + wbox[2]) / 2.0
                cy = (wbox[1] + wbox[3]) / 2.0
                for eb in excl:
                    if eb[0] - 2.0 <= cx <= eb[2] + 2.0 and eb[1] - 2.0 <= cy <= eb[3] + 2.0:
                        return True
                    if _box_overlap_ratio(wbox, eb) >= 0.15:
                        return True
                return False

            def _collect_segments(y_min: float, y_max: float) -> list[str]:
                ws: list[tuple[float, float, float, float, str]] = []
                for w in raw_words:
                    txt = str(w[4]).replace("\ufeff", "").strip()
                    x0, y0, x1, y1 = float(w[0]), float(w[1]), float(w[2]), float(w[3])
                    if (
                        0.0 <= x0 < pw
                        and y_min <= y0
                        and y1 <= y_max
                        and txt
                        and not re.fullmatch(r"_+", txt)
                        and not _is_excluded((x0, y0, x1, y1))
                    ):
                        ws.append((x0, y0, x1, y1, txt))
                if not ws:
                    return []
                ws.sort(key=lambda w: (round(w[1] / 4.0), w[0]))
                segments: list[list[tuple[float, float, float, float, str]]] = []
                for w in ws:
                    if segments and abs(w[1] - segments[-1][0][1]) <= 4.5 and (w[0] - segments[-1][-1][2]) <= 32.0:
                        segments[-1].append(w)
                    else:
                        segments.append([w])
                out_segs: list[str] = []
                for seg in segments:
                    s = _collapse_spaced_header_segment(seg)
                    s = re.sub(r"^\s*P(?=\s|$)", "", s).strip()
                    s = re.sub(r"_+", " ", s)
                    s = re.sub(r"\s+", " ", s).strip()
                    if s:
                        out_segs.append(s)
                return out_segs

            seg_texts = _collect_segments(0.0, top_cut)
            if not seg_texts and pno > 1:
                # Secours ciblé : en-tête de chapitre préfixé d'un folio (`100 CHAPITRE 6...`) en marge haute (y0 < 88 pt)
                deep_segs = _collect_segments(52.0, min(94.0, 0.115 * ph))
                if deep_segs:
                    joined_deep = " ".join(deep_segs).strip()
                    if _DEEP_MARGIN_CHAPTER_HDR_RE.match(joined_deep):
                        seg_texts = [joined_deep]
            headers[pno] = " | ".join(seg_texts)
        return headers

    @staticmethod
    def extract_docling_running_headers(
        conv_entries: list[tuple[object, dict[int, int]]],
        page_sizes: dict[int, tuple[float, float]],
    ) -> dict[int, str]:
        """Récupère les en-têtes courants dans les cellules OCR/items hauts Docling (notamment sur scans)."""
        chunks_by_page: dict[int, list[tuple[float, float, str]]] = {p: [] for p in page_sizes}
        for entry_obj, page_map in conv_entries:
            doc = getattr(entry_obj, "document", entry_obj)
            conv_pages = getattr(entry_obj, "pages", None) or []
            for cp in conv_pages:
                local_pno = int(getattr(cp, "page_no", 0) or 0)
                orig_pno = page_map.get(local_pno, local_pno)
                if orig_pno not in page_sizes:
                    continue
                _, ph = page_sizes[orig_pno]
                top_cut = min(38.0, 0.045 * ph) if orig_pno == 1 else min(60.0, 0.078 * ph)
                parsed_page = getattr(cp, "parsed_page", None)
                cells = (
                    getattr(parsed_page, "word_cells", None)
                    or getattr(parsed_page, "textline_cells", None)
                    or getattr(parsed_page, "cells", None)
                    or getattr(cp, "cells", None)
                    or []
                )
                for cell in cells:
                    ctext = str(getattr(cell, "text", "") or "").replace("\ufeff", "").strip()
                    if not ctext:
                        continue
                    rect = getattr(cell, "rect", None) or getattr(cell, "bbox", None)
                    if rect is None:
                        continue
                    try:
                        bb_obj = rect.to_bounding_box() if hasattr(rect, "to_bounding_box") else rect
                        if hasattr(bb_obj, "to_top_left_origin"):
                            tl = bb_obj.to_top_left_origin(ph)
                            cb = (min(tl.l, tl.r), min(tl.t, tl.b), max(tl.l, tl.r), max(tl.t, tl.b))
                        else:
                            cb = (float(bb_obj.l), float(bb_obj.t), float(bb_obj.r), float(bb_obj.b))
                    except Exception:
                        continue
                    if cb[3] <= top_cut:
                        chunks_by_page[orig_pno].append((cb[1], cb[0], ctext))

            if doc is not None:
                for item, _ in doc.iterate_items():
                    label = str(getattr(item, "label", "")).lower().split(".")[-1]
                    item_txt = str(getattr(item, "text", "") or "").replace("\ufeff", "").strip()
                    if not item_txt or not getattr(item, "prov", None):
                        continue
                    for prov in item.prov:
                        local_pno = int(getattr(prov, "page_no", 0) or 0)
                        orig_pno = page_map.get(local_pno, local_pno)
                        if orig_pno not in page_sizes:
                            continue
                        _, ph = page_sizes[orig_pno]
                        tl = prov.bbox.to_top_left_origin(ph)
                        y0, y1, x0 = min(tl.t, tl.b), max(tl.t, tl.b), min(tl.l, tl.r)
                        top_cut = min(38.0, 0.045 * ph) if orig_pno == 1 else min(60.0, 0.078 * ph)
                        if label not in ("table", "picture", "figure") and ((label == "page_header" and y0 <= 60.0) or y1 <= top_cut):
                            if not chunks_by_page[orig_pno]:
                                chunks_by_page[orig_pno].append((y0, x0, item_txt))

        headers: dict[int, str] = {}
        for pno, items in chunks_by_page.items():
            if not items:
                headers[pno] = ""
                continue
            ordered = sorted(items, key=lambda z: (round(z[0] / 4.0), z[1]))
            hdr = " ".join(t for _, _, t in ordered)
            hdr = re.sub(r"^\s*P(?=\s|$)", "", hdr).strip()
            hdr = re.sub(r"_+", " ", hdr)
            headers[pno] = re.sub(r"\s+", " ", hdr).strip()
        return headers

    @staticmethod
    def classify_docling_picture_label(item) -> tuple[str, float]:
        """
        Extrait le sous-type visuel ('chart' | 'schematic' | 'photo' | 'unknown') et sa confiance
        depuis les métadonnées/annotations d'un PictureItem Docling (compatible Docling v2.x).
        """
        preds: list[tuple[str, float]] = []

        meta = getattr(item, "meta", None)
        if meta is not None:
            cls_obj = getattr(meta, "classification", None)
            if cls_obj is not None:
                for p in getattr(cls_obj, "predictions", None) or []:
                    lbl = str(getattr(p, "class_name", "") or getattr(p, "label", "")).strip().lower().replace("-", "_").replace(" ", "_")
                    conf = float(getattr(p, "confidence", 0.0) or 0.0)
                    if lbl:
                        preds.append((lbl, conf))

        for ann in getattr(item, "annotations", None) or []:
            for p in getattr(ann, "predicted_classes", None) or []:
                lbl = str(getattr(p, "class_name", "") or getattr(p, "label", "")).strip().lower().replace("-", "_").replace(" ", "_")
                conf = float(getattr(p, "confidence", 0.0) or 0.0)
                if lbl:
                    preds.append((lbl, conf))

        if not preds:
            return "unknown", 0.0

        best_lbl, best_conf = max(preds, key=lambda kv: kv[1])
        if best_conf < 0.45:
            return "unknown", best_conf
        if best_lbl in DOCLING_FLOWCHART_CLASSES or "flowchart" in best_lbl or "flow_chart" in best_lbl:
            return "flowchart", best_conf
        if best_lbl in DOCLING_CHART_CLASSES or "chart" in best_lbl or "plot" in best_lbl:
            return "chart", best_conf
        if best_lbl in DOCLING_SCHEMATIC_CLASSES or "diagram" in best_lbl or "schematic" in best_lbl:
            return "schematic", best_conf
        if best_lbl in DOCLING_PHOTO_CLASSES or "photo" in best_lbl or "logo" in best_lbl:
            return "photo", best_conf
        return "unknown", best_conf

    @staticmethod
    def extract_docling_table_hint(item) -> tuple[int, int] | None:
        """
        Retourne (num_rows, num_cols) si TableFormer Docling a produit une grille fiable,
        en rejetant les grilles dégénérées (> 25 % de colonnes vides ou > 8 colonnes non vérifiées)
        qui provoquent des décalages sur formulaires et tableaux compacts.
        """
        data = getattr(item, "data", None)
        if data is None:
            return None

        grid = getattr(data, "grid", None)
        if isinstance(grid, list) and len(grid) >= 2 and isinstance(grid[0], list) and len(grid[0]) >= 2:
            n_rows = len(grid)
            n_cols = max(len(r) for r in grid if isinstance(r, list))
            if n_cols < 2:
                return None
            col_non_empty = [0] * n_cols
            for row in grid:
                if not isinstance(row, list):
                    continue
                for c_idx, cell in enumerate(row):
                    txt = str(getattr(cell, "text", cell) or "").strip()
                    if txt:
                        col_non_empty[c_idx] += 1
            active_cols = sum(1 for cnt in col_non_empty if cnt > 0)
            empty_cols = n_cols - active_cols
            if active_cols < 2 or (empty_cols / n_cols) > 0.25 or active_cols > 8:
                return None
            # Vérifie aussi les colonnes quasi-vides (ex: 1 seule cellule remplie sur un grand tableau >= 6 lignes)
            if n_rows >= 6:
                sparse_cols = sum(1 for cnt in col_non_empty if cnt <= 1)
                if (sparse_cols / n_cols) > 0.35:
                    return None
            return (n_rows, active_cols)

        n_rows = int(getattr(data, "num_rows", 0) or 0)
        n_cols = int(getattr(data, "num_cols", 0) or 0)
        if n_rows >= 2 and 2 <= n_cols <= 8:
            return (n_rows, n_cols)
        return None

    @staticmethod
    def find_table_horizontal_rules(page, tbl_bbox: tuple[float, float, float, float]) -> list[float]:
        """Repère les ordonnées `y` (en points PDF) des filets horizontaux d'un tableau (utile sur scans normatifs)."""
        if page is None:
            return []
        import pymupdf
        from PIL import Image

        clip = pymupdf.Rect(*tbl_bbox) & page.rect
        if clip.is_empty or clip.width < 40 or clip.height < 20:
            return []
        pix = page.get_pixmap(dpi=72, clip=clip)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples).convert("L")
        w_px, h_px = img.size
        if w_px <= 10 or h_px <= 4:
            return []
        raw = img.tobytes()
        span_y = clip.y1 - clip.y0
        rules: list[float] = []
        for row_y in range(h_px):
            sl = raw[row_y * w_px : (row_y + 1) * w_px]
            if sum(1 for px in sl if px < 175) >= 0.50 * w_px:
                pdf_y = clip.y0 + ((row_y + 0.5) / h_px) * span_y
                if not rules or (pdf_y - rules[-1]) >= 4.0:
                    rules.append(pdf_y)
        return rules

    @staticmethod
    def detect_table_illustration_bands(
        page,
        tbl_bbox: tuple[float, float, float, float],
        inside_pic_entries: list[tuple[int, tuple[float, float, float, float], str | None]],
    ) -> list[dict]:
        """
        Regroupe les petits croquis inclus à >= 75 % dans un tableau en bandes horizontales
        calées sur les filets du tableau afin d'inclure leurs repères (ex: 5011, 5012 p. 23).
        """
        if not inside_pic_entries:
            return []
        tx0, ty0, tx1, ty1 = tbl_bbox
        tbl_area = max(1.0, (tx1 - tx0) * (ty1 - ty0))
        valid_pics: list[tuple[int, tuple[float, float, float, float], str | None]] = []
        for slot_idx, pbox, apath in inside_pic_entries:
            pw_b, ph_b = pbox[2] - pbox[0], pbox[3] - pbox[1]
            if pw_b < 32.0 or ph_b < 32.0:
                continue
            if (pw_b * ph_b) >= 0.55 * tbl_area:
                continue
            if _containment(pbox, tbl_bbox) < 0.75:
                continue
            valid_pics.append((slot_idx, pbox, apath))

        if not valid_pics:
            return []

        valid_pics.sort(key=lambda it: (it[1][1], it[1][0]))
        bands: list[list[tuple[int, tuple[float, float, float, float], str | None]]] = []
        for item in valid_pics:
            py0, py1 = item[1][1], item[1][3]
            placed = False
            for b in bands:
                b_y0 = min(x[1][1] for x in b)
                b_y1 = max(x[1][3] for x in b)
                if py0 <= b_y1 + 18.0 and py1 >= b_y0 - 18.0:
                    b.append(item)
                    placed = True
                    break
            if not placed:
                bands.append([item])

        rules = find_table_horizontal_rules(page, tbl_bbox) if page is not None else []
        out_bands: list[dict] = []
        for band in bands:
            band.sort(key=lambda it: it[1][0])
            min_x0 = min(x[1][0] for x in band)
            min_y0 = min(x[1][1] for x in band)
            max_x1 = max(x[1][2] for x in band)
            max_y1 = max(x[1][3] for x in band)

            top_rule = max((ry for ry in rules if 0.0 <= (min_y0 - ry) <= 36.0), default=None)
            bot_rule = min((ry for ry in rules if 0.0 <= (ry - max_y1) <= 28.0), default=None)
            by0 = max(ty0, (top_rule - 2.0) if top_rule is not None else (min_y0 - 22.0))
            by1 = min(ty1, (bot_rule + 2.0) if bot_rule is not None else (max_y1 + 12.0))
            bx0 = max(tx0 + 2.0, min_x0 - 24.0)
            bx1 = min(tx1 - 2.0, max_x1 + 24.0)

            out_bands.append(
                {
                    "band_bbox": (bx0, by0, bx1, by1),
                    "pic_slots": [x[0] for x in band],
                    "asset_paths": [x[2] for x in band if x[2]],
                    "expected_count": len(band),
                }
            )

        return out_bands

    @staticmethod
    def _split_text_to_word_boxes(
        text: str,
        bbox: tuple[float, float, float, float],
    ) -> list[tuple[float, float, float, float, str]]:
        """Approxime des boîtes mots ordonnées à l'intérieur d'une bbox texte Docling/OCR."""
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            return []
        x0, y0, x1, y1 = bbox
        w = max(1.0, x1 - x0)
        h = max(1.0, y1 - y0)
        lh = h / len(lines)
        out: list[tuple[float, float, float, float, str]] = []
        for li, ln in enumerate(lines):
            toks = ln.split()
            if not toks:
                continue
            ly0 = y0 + li * lh
            ly1 = y0 + (li + 1) * lh
            total_chars = max(1, sum(len(t) for t in toks) + max(0, len(toks) - 1))
            cursor = 0
            for tok in toks:
                tx0 = x0 + (cursor / total_chars) * w
                cursor += len(tok)
                tx1 = x0 + (cursor / total_chars) * w
                cursor += 1
                out.append((tx0, ly0, max(tx0 + 1.0, tx1), max(ly0 + 1.0, ly1), tok))
        return out

    @staticmethod
    def extract_docling_page_signals(
        conv_entries: list[tuple[object, dict[int, int]]],
        page_sizes: dict[int, tuple[float, float]],
        *,
        enable_monopage_margin_preservation: bool = True,
    ) -> tuple[
        dict[int, list[Region]],
        dict[int, str],
        dict[int, list[tuple[float, float, float, float, str]]],
        dict[int, bool],
    ]:
        """
        Agrège une ou plusieurs sorties Docling (`(conv_result_or_doc, local_to_orig_page_map)`) en :
        - régions typées conservant `document_index` (-> `toc`), `formula`, `table` (+ `table_hint`),
          `picture` (+ `subtype` & `confidence`), `caption`, `text`
        - texte & mots OCR de secours par page (pour les scans où PyMuPDF est vide)
        """
        raw_by_page: dict[int, list[Region]] = {p: [] for p in page_sizes}
        had_raw_visuals: dict[int, bool] = {p: False for p in page_sizes}
        ocr_lines_by_page: dict[int, list[tuple[float, float, str]]] = {p: [] for p in page_sizes}
        ocr_words_by_page: dict[int, list[tuple[float, float, float, float, str]]] = {p: [] for p in page_sizes}
        preserve_monopage_margins = (len(page_sizes) == 1) and bool(enable_monopage_margin_preservation)

        for entry_obj, page_map in conv_entries:
            doc = getattr(entry_obj, "document", entry_obj)
            if doc is None:
                continue

            # 1. Récupération fine des cellules OCR si disponibles dans ConversionResult.pages
            conv_pages = getattr(entry_obj, "pages", None) or []
            for cp in conv_pages:
                local_pno = int(getattr(cp, "page_no", 0) or 0)
                orig_pno = page_map.get(local_pno, local_pno)
                if orig_pno not in page_sizes:
                    continue
                pw, ph = page_sizes[orig_pno]
                parsed_page = getattr(cp, "parsed_page", None)
                cells = []
                if parsed_page is not None:
                    cells = (
                        getattr(parsed_page, "word_cells", None)
                        or getattr(parsed_page, "textline_cells", None)
                        or getattr(parsed_page, "cells", None)
                        or []
                    )
                elif getattr(cp, "cells", None):
                    cells = cp.cells

                for cell in cells:
                    ctext = str(getattr(cell, "text", "") or "").strip()
                    if not ctext:
                        continue
                    rect = getattr(cell, "rect", None) or getattr(cell, "bbox", None)
                    if rect is None:
                        continue
                    try:
                        if hasattr(rect, "to_bounding_box"):
                            bb_obj = rect.to_bounding_box()
                        else:
                            bb_obj = rect
                        if hasattr(bb_obj, "to_top_left_origin"):
                            tl = bb_obj.to_top_left_origin(ph)
                            cb = (min(tl.l, tl.r), min(tl.t, tl.b), max(tl.l, tl.r), max(tl.t, tl.b))
                        else:
                            cb = (float(bb_obj.l), float(bb_obj.t), float(bb_obj.r), float(bb_obj.b))
                    except Exception:
                        continue
                    if not preserve_monopage_margins and (cb[3] <= 0.055 * ph or cb[1] >= 0.925 * ph):
                        continue
                    wboxes = _split_text_to_word_boxes(ctext, cb)
                    ocr_words_by_page[orig_pno].extend(wboxes)
                    ocr_lines_by_page[orig_pno].append((cb[1], cb[0], ctext))

            # 2. Parcours structuré des éléments Docling (ordre de lecture Docling préservé)
            for item, _ in doc.iterate_items():
                label = str(getattr(item, "label", "")).lower().split(".")[-1]
                if not getattr(item, "prov", None):
                    continue

                if label in TABLE_LABELS:
                    kind: Literal["text", "table", "picture", "toc", "formula"] = "table"
                elif label in PICTURE_LABELS:
                    kind = "picture"
                elif label in TOC_LABELS:
                    kind = "toc"
                elif label in FORMULA_LABELS:
                    kind = "formula"
                else:
                    kind = "text"

                item_text = str(getattr(item, "text", "") or "").strip()
                if not item_text and kind == "table" and hasattr(item, "export_to_markdown"):
                    try:
                        item_text = str(item.export_to_markdown(doc=doc) or "").strip()
                    except Exception:
                        try:
                            item_text = str(item.export_to_markdown() or "").strip()
                        except Exception:
                            item_text = ""

                tbl_hint = extract_docling_table_hint(item) if kind == "table" else None
                pic_subtype, pic_conf = classify_docling_picture_label(item) if kind == "picture" else ("", 1.0)

                for prov in item.prov:
                    local_pno = int(getattr(prov, "page_no", 0) or 0)
                    pno = page_map.get(local_pno, local_pno)
                    if pno not in page_sizes:
                        continue
                    _, page_h = page_sizes[pno]
                    tl = prov.bbox.to_top_left_origin(page_h)
                    bbox = (min(tl.l, tl.r), min(tl.t, tl.b), max(tl.l, tl.r), max(tl.t, tl.b))
                    if (bbox[2] - bbox[0]) < 5 or (bbox[3] - bbox[1]) < 4:
                        continue

                    if kind == "picture":
                        had_raw_visuals[pno] = True

                    if not preserve_monopage_margins:
                        if label == "page_header" and bbox[3] <= 0.095 * page_h:
                            continue
                        if label == "page_footer" and bbox[1] >= 0.895 * page_h:
                            if (
                                bbox[1] >= 0.955 * page_h
                                or is_probable_running_footer(item_text)
                                or (not SUBSTANTIVE_BOTTOM_CONTENT_RE.search(item_text) and len(item_text) <= 55)
                            ):
                                continue
                    if pno > 1 and kind in ("text", "formula"):
                        if bbox[3] <= 0.068 * page_h and (bbox[3] - bbox[1]) <= 18.0:
                            continue
                        if bbox[1] >= 0.948 * page_h:
                            if not SUBSTANTIVE_BOTTOM_CONTENT_RE.search(item_text):
                                continue
                        elif bbox[1] >= 0.898 * page_h:
                            if is_probable_running_footer(item_text):
                                continue
                            if not item_text and (bbox[3] - bbox[1]) <= 16.0 and bbox[1] >= 0.935 * page_h:
                                continue

                    raw_by_page[pno].append(
                        Region(
                            page_no=pno,
                            kind=kind,
                            bbox=bbox,
                            is_caption=(label == "caption"),
                            docling_label=label,
                            subtype=pic_subtype,
                            confidence=pic_conf if kind == "picture" else 1.0,
                            table_hint=tbl_hint,
                            ocr_text=item_text,
                        )
                    )

                    # Fallback OCR words depuis item.text si les cellules fines étaient absentes
                    if item_text and kind != "picture" and not ocr_words_by_page[pno]:
                        ocr_lines_by_page[pno].append((bbox[1], bbox[0], item_text))

        # Complète `ocr_words_by_page` depuis les régions OCR si les cellules bas-niveau n'étaient pas exposées
        for pno in page_sizes:
            if not ocr_words_by_page[pno]:
                for reg in raw_by_page[pno]:
                    if reg.ocr_text and reg.kind != "picture":
                        ocr_words_by_page[pno].extend(_split_text_to_word_boxes(reg.ocr_text, reg.bbox))
            ocr_words_by_page[pno].sort(key=lambda w: (round(w[1] / 5.0), w[0]))

        ocr_texts_by_page: dict[int, str] = {}
        for pno in page_sizes:
            if ocr_lines_by_page[pno]:
                ordered_lines = [t for _, _, t in sorted(ocr_lines_by_page[pno], key=lambda it: (round(it[0] / 5.0), it[1]))]
                ocr_texts_by_page[pno] = "\n".join(ordered_lines).strip()
            elif ocr_words_by_page[pno]:
                ocr_texts_by_page[pno] = " ".join(w[4] for w in ocr_words_by_page[pno]).strip()
            else:
                ocr_texts_by_page[pno] = ""

        return raw_by_page, ocr_texts_by_page, ocr_words_by_page, had_raw_visuals

    @staticmethod
    def merge_pdf_and_ocr_anchors(
        page_sizes: dict[int, tuple[float, float]],
        pdf_texts: dict[int, str],
        pdf_words: dict[int, list[tuple[float, float, float, float, str]]],
        ocr_texts: dict[int, str],
        ocr_words: dict[int, list[tuple[float, float, float, float, str]]],
    ) -> tuple[
        dict[int, str],
        dict[int, list[tuple[float, float, float, float, str]]],
        dict[int, Literal["pymupdf", "docling_ocr", "none"]],
    ]:
        """Unifie l'ancre texte/mots : PyMuPDF sur PDF natifs, Docling OCR en secours sur pages scannées."""
        eff_texts: dict[int, str] = {}
        eff_words: dict[int, list[tuple[float, float, float, float, str]]] = {}
        sources: dict[int, Literal["pymupdf", "docling_ocr", "none"]] = {}

        for pno in sorted(page_sizes):
            pt = (pdf_texts.get(pno) or "").strip()
            pw = pdf_words.get(pno) or []
            if pt or pw:
                eff_texts[pno] = pdf_texts.get(pno, "")
                eff_words[pno] = pw
                sources[pno] = "pymupdf"
            else:
                ot = (ocr_texts.get(pno) or "").strip()
                ow = ocr_words.get(pno) or []
                if ot or ow:
                    eff_texts[pno] = ot
                    eff_words[pno] = ow
                    sources[pno] = "docling_ocr"
                else:
                    eff_texts[pno] = ""
                    eff_words[pno] = []
                    sources[pno] = "none"

        return eff_texts, eff_words, sources

    @staticmethod
    def build_toc_spans_from_words(words: list[tuple[float, float, float, float, str]]) -> list[tuple]:
        """Convertit des boîtes mots OCR `(x0, y0, x1, y1, txt)` en spans compatibles `restore_toc_folios`."""
        spans = []
        for x0, y0, x1, y1, txt in words:
            s = txt.strip()
            if s:
                size = max(6.0, float(y1 - y0))
                spans.append((float(y1), float(x0), float(x1), size, s))
        return spans

    @staticmethod
    def extract_numeric_tokens(text: str) -> set[str]:
        """Extrait les valeurs numériques significatives (hors isolats 0/1) pour contrôle de rappel numérique."""
        clean = re.sub(r"\s+", " ", text or "")
        toks: set[str] = set()
        for m in NUMERIC_TOKEN_RE.finditer(clean):
            val = m.group(0).replace(",", ".")
            if len(val) >= 2 or "." in val:
                toks.add(val)
        return toks

# Alias rétro-compatibles vers les méthodes de classe
compute_body_ink_ratio = PDFSignalExtractor.compute_body_ink_ratio
compute_band_ink_and_trim = PDFSignalExtractor.compute_band_ink_and_trim
compute_region_thumbnail_sig = PDFSignalExtractor.compute_region_thumbnail_sig
extract_vector_figure_text = PDFSignalExtractor.extract_vector_figure_text
extract_pdf_captions_from_words = PDFSignalExtractor.extract_pdf_captions_from_words
select_figure_caption = PDFSignalExtractor.select_figure_caption
detect_figure_panel_markers = PDFSignalExtractor.detect_figure_panel_markers
extract_clean_pdf_pages = PDFSignalExtractor.extract_clean_pdf_pages
_collapse_spaced_header_segment = PDFSignalExtractor._collapse_spaced_header_segment
extract_running_headers = PDFSignalExtractor.extract_running_headers
extract_docling_running_headers = PDFSignalExtractor.extract_docling_running_headers
classify_docling_picture_label = PDFSignalExtractor.classify_docling_picture_label
extract_docling_table_hint = PDFSignalExtractor.extract_docling_table_hint
find_table_horizontal_rules = PDFSignalExtractor.find_table_horizontal_rules
detect_table_illustration_bands = PDFSignalExtractor.detect_table_illustration_bands
_split_text_to_word_boxes = PDFSignalExtractor._split_text_to_word_boxes
extract_docling_page_signals = PDFSignalExtractor.extract_docling_page_signals
merge_pdf_and_ocr_anchors = PDFSignalExtractor.merge_pdf_and_ocr_anchors
build_toc_spans_from_words = PDFSignalExtractor.build_toc_spans_from_words
extract_numeric_tokens = PDFSignalExtractor.extract_numeric_tokens

__all__ = [
    "PDFSignalExtractor",
    "_FIG_CAPTION_ONLY_RE",
    "_TAB_CAPTION_ONLY_RE",
    "_PANEL_PAREN_RE",
    "_PANEL_UPPER_QCM_RE",
    "_DEEP_MARGIN_CHAPTER_HDR_RE",
    "compute_body_ink_ratio",
    "compute_band_ink_and_trim",
    "compute_region_thumbnail_sig",
    "extract_vector_figure_text",
    "extract_pdf_captions_from_words",
    "select_figure_caption",
    "detect_figure_panel_markers",
    "extract_clean_pdf_pages",
    "_collapse_spaced_header_segment",
    "extract_running_headers",
    "extract_docling_running_headers",
    "classify_docling_picture_label",
    "extract_docling_table_hint",
    "find_table_horizontal_rules",
    "detect_table_illustration_bands",
    "_split_text_to_word_boxes",
    "extract_docling_page_signals",
    "merge_pdf_and_ocr_anchors",
    "build_toc_spans_from_words",
    "extract_numeric_tokens",
]
