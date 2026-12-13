"""Étape CPU du pipeline : conversion Docling double-régime et découpage des crops PyMuPDF."""

import io
import os
import re
import threading
import time
from collections import Counter
from pathlib import Path

from .cleaning import _KEEP_HYPHEN_PREFIXES, clean_md, ensure_caption_callout, has_french_accent_drift, is_blank_image
from .config import DEFAULT_CONFIG, is_lighton_model
from .document_builder import extract_source_standard_from_header
from .layout_router import (
    build_page_regions,
    compute_safe_clip_rect,
    needs_visual_page_triage,
    split_region_vertically,
    visible_toc_spans,
)
from .models import Region, _containment
from .pdf_signals import (
    build_toc_spans_from_words,
    compute_band_ink_and_trim,
    compute_body_ink_ratio,
    detect_figure_panel_markers,
    detect_table_illustration_bands,
    extract_clean_pdf_pages,
    extract_docling_page_signals,
    extract_docling_running_headers,
    extract_pdf_captions_from_words,
    extract_running_headers,
    extract_vector_figure_text,
    merge_pdf_and_ocr_anchors,
    select_figure_caption,
)
from .prompts import (
    CHART_CAPTION_RE,
    FLOWCHART_CAPTION_RE,
    SCHEMATIC_CAPTION_RE,
    TABLE_REGION_PROMPT,
)
from .tables import native_table_grid_from_page
from .taxonomy import WORD_RE, slugify_doc_id


def _native_words_to_text(words: list[tuple]) -> str:
    """
    texte d'une zone native PyMuPDF avec recollage des césures de fin de ligne
    (« bil- » + « lettes » -> « billettes », « pré- » + « entraînement » -> « pré-entraînement »).
    """
    out: list[str] = []
    prev = None
    for w in words:
        t = str(w[4])
        if (
            out
            and prev is not None
            and out[-1].endswith("-")
            and len(out[-1]) > 2
            and abs(((w[1] + w[3]) / 2) - ((prev[1] + prev[3]) / 2)) > 0.5 * max(1.0, prev[3] - prev[1])
            and t[:1].islower()
        ):
            head = out[-1][:-1]
            out[-1] = f"{head}-{t}" if head.lower() in _KEEP_HYPHEN_PREFIXES else head + t
        else:
            out.append(t)
        prev = w
    return " ".join(out)


class CropBuilderMixin:
    """Mixin d'orchestration CPU : Docling bi-régime, analyse de mise en page et préparation des crops."""

    def _build_docling_converter(self, *, is_scan: bool):
        from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
        from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption

        max_docling_threads = 6 if is_scan else 8
        num_threads = max(4, min(max_docling_threads, os.cpu_count() or max_docling_threads))
        accel = AcceleratorOptions(num_threads=num_threads, device=AcceleratorDevice.CPU)
        opts_kwargs: dict = {
            "do_ocr": is_scan,
            "do_table_structure": True,
            "generate_page_images": False,
            "generate_picture_images": False,
            "generate_table_images": False,
            "accelerator_options": accel,
        }

        if is_scan:
            opts_kwargs["images_scale"] = 2.0
            try:
                from docling.datamodel.pipeline_options import RapidOcrOptions
                opts_kwargs["ocr_options"] = RapidOcrOptions(force_full_page_ocr=True)
            except Exception as exc:
                print(f"[INIT][WARN] RapidOcrOptions indisponible ({exc}), fallback OCR Docling par défaut.")

        try:
            from docling.datamodel.pipeline_options import TableFormerMode, TableStructureOptions
            opts_kwargs["table_structure_options"] = TableStructureOptions(
                mode=TableFormerMode.ACCURATE if is_scan else TableFormerMode.FAST,
                do_cell_matching=True,
            )
        except Exception:
            pass

        pdf_opts = PdfPipelineOptions(**opts_kwargs)

        # Active le classifieur d'images Docling si supporté par la version installée
        if hasattr(pdf_opts, "do_picture_classification"):
            try:
                pdf_opts.do_picture_classification = True
                pdf_opts.generate_picture_images = True
            except Exception:
                pass

        return DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_opts, backend=PyPdfiumDocumentBackend)
            }
        )

    def _get_pymupdf_lock(self) -> threading.Lock:
        lock = getattr(self, "_pymupdf_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._pymupdf_lock = lock
        return lock

    def _run_dual_regime_docling(
        self,
        tmp_pdf: Path,
        doc_id: str,
        total_pages: int,
        initial_scanned_pages: set[int],
    ) -> list[tuple[object, dict[int, int]]]:
        """Exécute Docling en régime Natif sur pages vectorielles et en régime Scan (OCR+TableFormer) sur scans."""
        import pymupdf

        all_pages = list(range(1, total_pages + 1))
        if not initial_scanned_pages:
            conv = self.docling_native_converter.convert(str(tmp_pdf))
            return [(conv, {p: p for p in all_pages})]

        if len(initial_scanned_pages) == total_pages:
            conv = self.docling_scan_converter.convert(str(tmp_pdf))
            return [(conv, {p: p for p in all_pages})]

        # Document mixte : sépare en deux sous-PDF (sous verrou PyMuPDF, puis ferme avant Docling)
        native_pages = [p for p in all_pages if p not in initial_scanned_pages]
        scan_pages = sorted(initial_scanned_pages)
        tmp_stem = tmp_pdf.stem
        tmp_native = tmp_pdf.parent / f"{tmp_stem}__native.pdf"
        tmp_scan = tmp_pdf.parent / f"{tmp_stem}__scan.pdf"
        entries: list[tuple[object, dict[int, int]]] = []

        try:
            with self._get_pymupdf_lock():
                with pymupdf.open(tmp_pdf) as src_pdf:
                    if native_pages:
                        sub_nat = pymupdf.open()
                        for orig_p in native_pages:
                            sub_nat.insert_pdf(src_pdf, from_page=orig_p - 1, to_page=orig_p - 1)
                        sub_nat.save(str(tmp_native))
                        sub_nat.close()
                    if scan_pages:
                        sub_sc = pymupdf.open()
                        for orig_p in scan_pages:
                            sub_sc.insert_pdf(src_pdf, from_page=orig_p - 1, to_page=orig_p - 1)
                        sub_sc.save(str(tmp_scan))
                        sub_sc.close()

            if native_pages:
                conv_nat = self.docling_native_converter.convert(str(tmp_native))
                entries.append((conv_nat, {i + 1: orig_p for i, orig_p in enumerate(native_pages)}))
            if scan_pages:
                conv_sc = self.docling_scan_converter.convert(str(tmp_scan))
                entries.append((conv_sc, {i + 1: orig_p for i, orig_p in enumerate(scan_pages)}))
        finally:
            tmp_native.unlink(missing_ok=True)
            tmp_scan.unlink(missing_ok=True)

        return entries

    def _build_header_ocr_job(
        self,
        page,
        pno: int,
        pw: float,
        ph: float,
        *,
        dpi_mat,
        max_dim: int,
        dl=None,
    ) -> dict | None:
        """Construit un job VLM `header_ocr` ciblé sur la bande d'en-tête d'une page scannée."""
        import pymupdf
        from PIL import Image

        ink_h, hy0, hy1 = compute_band_ink_and_trim(page, 0.012 * ph, 0.088 * ph)
        if ink_h < 0.004 or (hy1 - hy0) < 7.0:
            return None
        h_clip = pymupdf.Rect(0.0, max(0.0, hy0 - 4.0), pw, min(0.105 * ph, hy1 + 4.0)) & page.rect
        if h_clip.is_empty or h_clip.width < 20 or h_clip.height < 6:
            return None
        renderer = dl if dl is not None else page
        h_pix = renderer.get_pixmap(matrix=dpi_mat, clip=h_clip, alpha=False)
        h_img = Image.frombytes("RGB", [h_pix.width, h_pix.height], h_pix.samples)
        if is_blank_image(h_img):
            return None
        h_img.thumbnail((max_dim, max_dim))
        return {
            "pno": pno,
            "slot_idx": -1,
            "kind": "header_ocr",
            "img": h_img,
            "prompt": self.prompts["header_ocr"],
            "max_tokens": 96,
            "reg_pdf_txt": "",
            "crop_words": [],
            "pw": pw,
            "bbox": (0.0, hy0, pw, hy1),
            "json_schema": None,
        }

    def _build_crops_for_pages(
        self,
        pdf,
        page_nos: list[int],
        *,
        doc_id: str,
        assets_vol_dir: Path,
        page_sizes: dict[int, tuple[float, float]],
        routed_regions: dict[int, list[Region]],
        effective_words: dict[int, list[tuple[float, float, float, float, str]]],
        anchor_sources: dict[int, str],
        page_drawings: dict[int, list[dict]],
        scanned_pages_set: set[int],
        running_headers: dict[int, str],
        dpi: int,
        max_dim: int,
        enable_native_fast_path: bool,
        page_non_blank_out: dict[int, bool] | None = None,
    ) -> tuple[dict[int, list[dict]], dict[int, list[dict]], dict[str, bytes], dict[int, dict]]:
        """Découpe les crops haute résolution d'un ensemble de pages via une seule DisplayList par page."""
        import pymupdf
        from PIL import Image

        raw_pages_blocks_part: dict[int, list[dict]] = {}
        vlm_jobs_by_page: dict[int, list[dict]] = {}
        assets_bytes_part: dict[str, bytes] = {}
        page_dicts_part: dict[int, dict] = {}
        fig_counter: dict[int, int] = Counter()
        math_sym_re = re.compile(r"[=∑∫√αβγδεθλμπσφωΔΩ≤≥±×÷∞∂]")
        dpi_mat = pymupdf.Matrix(dpi / 72.0, dpi / 72.0)

        for pno in page_nos:
            page = pdf[pno - 1]
            pw, ph = page_sizes[pno]
            p_regs = routed_regions.get(pno, [])
            p_words = effective_words.get(pno, [])
            p_source = anchor_sources.get(pno, "none")
            p_draws = page_drawings.get(pno, [])

            raw_pages_blocks_part[pno] = []
            vlm_jobs_by_page[pno] = []

            if any(r.kind == "table" for r in p_regs):
                page_dicts_part[pno] = page.get_text("dict")

            # Une seule DisplayList vectorielle par page (pixels strictement identiques à page.get_pixmap)
            dl = page.get_displaylist()
            page_captions = extract_pdf_captions_from_words(p_words) if any(r.kind == "picture" for r in p_regs) else []
            page_fig_bboxes = [tuple(r.bbox) for r in p_regs if r.kind == "picture"]

            for reg in p_regs:
                cx0, cy0, cx1, cy1 = compute_safe_clip_rect(reg, p_regs, pw, ph)
                clip = pymupdf.Rect(cx0, cy0, cx1, cy1) & page.rect
                if clip.is_empty or clip.width < 6 or clip.height < 5:
                    continue

                pix = dl.get_pixmap(matrix=dpi_mat, clip=clip, alpha=False)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                if is_blank_image(img):
                    continue

                slot_idx = len(raw_pages_blocks_part[pno])
                if reg.kind == "picture":
                    fig_counter[pno] += 1
                    fname = f"{doc_id}_p{pno:03d}_fig{fig_counter[pno]}.png"
                    rel_asset = f"assets/{fname}"
                    buf = io.BytesIO()
                    img.save(buf, format="PNG", compress_level=1)
                    png_data = buf.getvalue()
                    (assets_vol_dir / fname).write_bytes(png_data)
                    assets_bytes_part[rel_asset] = png_data

                    vec_txt = ""
                    if p_source == "pymupdf":
                        internal_captions = [
                            cb for _, cb in page_captions if _containment(cb, reg.bbox) >= 0.8
                        ]
                        label_words = [
                            w for w in p_words
                            if not any(_containment(w[:4], cb) >= 0.8 for cb in internal_captions)
                        ] if internal_captions else p_words
                        vec_txt = extract_vector_figure_text(reg.bbox, label_words)

                    raw_pages_blocks_part[pno].append(
                        {
                            "kind": "picture",
                            "bbox": reg.bbox,
                            "content": vec_txt,
                            "asset_path": rel_asset,
                            "structured_data": None,
                            "extraction_meta": {
                                "region_id": reg.region_id,
                                "docling_label": reg.docling_label or "picture",
                                "subtype": reg.subtype or "unknown",
                            },
                        }
                    )

                    x0, y0, x1, y1 = reg.bbox
                    bw, bh = (x1 - x0), (y1 - y0)
                    nearby_caps = select_figure_caption(reg.bbox, page_captions, all_fig_bboxes=page_fig_bboxes)
                    has_chart_cap = any(CHART_CAPTION_RE.search(c) for c in nearby_caps)
                    has_flow_cap = any(FLOWCHART_CAPTION_RE.search(c) for c in nearby_caps) or bool(
                        FLOWCHART_CAPTION_RE.search(vec_txt)
                    )
                    has_schem_cap = any(SCHEMATIC_CAPTION_RE.search(c) for c in nearby_caps)
                    confident_photo = (
                        reg.subtype == "photo"
                        and reg.confidence >= 0.72
                        and not has_chart_cap
                        and not has_flow_cap
                        and not has_schem_cap
                    )
                    is_scan_p = pno in scanned_pages_set
                    min_ok = (
                        (bw >= 90.0 and bh >= 60.0 and (reg.subtype in ("chart", "flowchart", "schematic") or has_chart_cap or has_flow_cap or has_schem_cap))
                        or (is_scan_p and bw >= 110.0 and bh >= 75.0)
                        or ((not is_scan_p) and bw >= 140.0 and bh >= 95.0)
                    )
                    already_rich_vec = (
                        bool(vec_txt)
                        and len(vec_txt) >= 80
                        and reg.subtype not in ("chart", "flowchart")
                        and not has_chart_cap
                        and not has_flow_cap
                    )
                    inside_table = any(
                        other.kind == "table" and _containment(reg.bbox, other.bbox) >= 0.75
                        for other in p_regs
                    )
                    if inside_table:
                        raw_pages_blocks_part[pno][slot_idx]["content"] = ""

                    if min_ok and not inside_table and not confident_photo and not already_rich_vec:
                        if reg.subtype == "flowchart" or has_flow_cap:
                            vis_tool = "flowchart"
                        elif reg.subtype == "chart" or has_chart_cap:
                            vis_tool = "chart"
                        elif reg.subtype == "schematic" or has_schem_cap:
                            vis_tool = "schematic"
                        else:
                            vis_tool = "figure_auto"

                        cap_ctx = nearby_caps[0][:260] if nearby_caps else ""
                        qcm_above_words = [
                            w[4] for w in p_words
                            if y0 - 55.0 <= w[3] <= y0 + 4.0 and min(x1 + 80.0, w[2]) > max(x0 - 40.0, w[0])
                        ]
                        panel_markers = detect_figure_panel_markers(
                            caption_text=cap_ctx,
                            crop_text=vec_txt,
                            surrounding_qcm_text=" ".join(qcm_above_words),
                        )
                        panel_hint = ""
                        if len(panel_markers) >= 2:
                            fmt_items = ", ".join(f"{m}..." for m in panel_markers[:4])
                            panel_hint = (
                                f"Figure multi-panneaux ({', '.join(panel_markers[:8])}) : "
                                f"décrire chaque panneau séparément sur une ligne distincte : {fmt_items} "
                                f"(dans `key_values` et `summary`, sans omettre aucun panneau)."
                            )

                        prompt_parts = [self.vis_raw_prompts[vis_tool]]
                        if cap_ctx:
                            prompt_parts.append(f"Contexte — légende imprimée associée à cette figure : « {cap_ctx} ».")
                        if panel_hint:
                            prompt_parts.append(panel_hint)
                        vis_prompt = (
                            self._format_prompt("\n".join(prompt_parts))
                            if len(prompt_parts) > 1
                            else self.prompts[vis_tool]
                        )

                        raw_pages_blocks_part[pno][slot_idx]["figure_ocr"] = True
                        fig_img = img.copy()
                        fig_img.thumbnail((min(max_dim, 1800), min(max_dim, 1800)))
                        fig_max_tok = 1280 if vis_tool == "flowchart" else (960 if panel_hint else 768)
                        vlm_jobs_by_page[pno].append(
                            {
                                "pno": pno,
                                "slot_idx": slot_idx,
                                "kind": vis_tool,
                                "img": fig_img,
                                "prompt": vis_prompt,
                                "caption_ctx": cap_ctx,
                                "panel_hint": panel_hint,
                                "max_tokens": fig_max_tok,
                                "reg_pdf_txt": vec_txt,
                                "crop_words": p_words if p_source == "pymupdf" else [],
                                "page_draws": p_draws if p_source == "pymupdf" else [],
                                "pw": pw,
                                "bbox": reg.bbox,
                                "json_schema": self.json_schemas[vis_tool],
                            }
                        )
                else:
                    x0, y0, x1, y1 = reg.bbox
                    crop_words = [
                        w for w in p_words
                        if w[3] > y0 - 28.0 and w[1] < y1 + 8.0 and w[2] > x0 - 8.0 and w[0] < x1 + 8.0
                    ]
                    region_pdf_txt = " ".join(w[4] for w in crop_words)

                    # Fast-path natif opt-in (désactivé par défaut pour 100 % fidélité VLM)
                    if (
                        enable_native_fast_path
                        and reg.kind == "text"
                        and not reg.is_caption
                        and p_source == "pymupdf"
                        and reg.docling_label in ("text", "paragraph", "list_item")
                        and len(crop_words) >= 12
                        and not math_sym_re.search(region_pdf_txt)
                        and not has_french_accent_drift(region_pdf_txt)
                        and not any(
                            dr.get("rect")
                            and dr["rect"].x1 > x0 and dr["rect"].x0 < x1
                            and dr["rect"].y1 > y0 and dr["rect"].y0 < y1
                            for dr in p_draws
                        )
                    ):
                        raw_pages_blocks_part[pno].append(
                            {
                                "kind": "text",
                                "bbox": reg.bbox,
                                "content": clean_md(_native_words_to_text(crop_words), source_text=region_pdf_txt),
                                "asset_path": None,
                                "extraction_meta": {"region_id": reg.region_id, "fast_path": True},
                            }
                        )
                        continue

                    img.thumbnail((max_dim, max_dim))
                    crop_area = (x1 - x0) * (y1 - y0)
                    if reg.kind == "table":
                        dyn_max = int(min(4096, max(640, crop_area * 0.08 + 384)))
                        if reg.table_hint:
                            r_cnt, c_cnt = reg.table_hint
                            tbl_prompt = self._format_prompt(
                                TABLE_REGION_PROMPT
                                + f"\n- Indice indicatif de grille : environ {r_cnt} lignes et {c_cnt} colonnes (fais toujours primer l'image réelle ; ne crée jamais de colonnes vides artificielles)."
                            )
                        else:
                            tbl_prompt = self.prompts["table"]
                        chosen_prompt = tbl_prompt
                    elif reg.kind == "formula":
                        dyn_max = int(min(2048, max(384, crop_area * 0.05 + 256)))
                        chosen_prompt = self.prompts["formula"]
                    elif reg.docling_label == "fullpage_fast_path":
                        dyn_max = 4096
                        cfg_cb = getattr(self, "extractor_config", DEFAULT_CONFIG)
                        is_lo_cb = is_lighton_model(str(getattr(self, "model_id", None) or getattr(cfg_cb, "model_id", None) or ""))
                        if is_lo_cb:
                            fp_mode = "grounding" if len(page_sizes) >= 2 else str(getattr(cfg_cb, "lighton_fullpage_mode", "transcription"))
                            chosen_prompt = self._format_prompt(fp_mode)
                        else:
                            chosen_prompt = self.prompts["text"]
                    else:
                        dyn_max = int(min(3072, max(256, crop_area * 0.05 + 180)))
                        chosen_prompt = self.prompts[reg.kind]

                    blk_entry: dict = {
                        "kind": reg.kind,
                        "bbox": reg.bbox,
                        "content": "",
                        "asset_path": None,
                        "extraction_meta": {
                            "region_id": reg.region_id,
                            "docling_label": reg.docling_label or reg.kind,
                        },
                    }
                    if reg.kind == "toc":
                        blk_entry["toc_spans"] = (
                            visible_toc_spans(page)
                            if p_source == "pymupdf"
                            else build_toc_spans_from_words(p_words)
                        )
                    raw_pages_blocks_part[pno].append(blk_entry)
                    vlm_jobs_by_page[pno].append(
                        {
                            "pno": pno,
                            "slot_idx": slot_idx,
                            "kind": reg.kind,
                            "img": img,
                            "prompt": chosen_prompt,
                            "max_tokens": dyn_max,
                            "reg_pdf_txt": region_pdf_txt,
                            "crop_words": crop_words,
                            "pw": pw,
                            "ph": ph,
                            "bbox": reg.bbox,
                            "json_schema": None,
                            # couche native PyMuPDF comme vérité terrain (tableaux, lignes omises)
                            "native": p_source == "pymupdf",
                            "native_table_grid": (
                                native_table_grid_from_page(page, reg.bbox)
                                if (reg.kind == "table" and p_source == "pymupdf")
                                else None
                            ),
                        }
                    )

            # Priorité 3 : bandes de petits croquis à l'intérieur des tableaux normatifs
            table_slots_p = [
                (idx_b, blk) for idx_b, blk in enumerate(raw_pages_blocks_part[pno]) if blk.get("kind") == "table"
            ]
            pic_slots_p = [
                (idx_b, tuple(blk["bbox"]), blk.get("asset_path"))
                for idx_b, blk in enumerate(raw_pages_blocks_part[pno])
                if blk.get("kind") == "picture"
            ]
            if table_slots_p and pic_slots_p:
                for tbl_slot, tbl_blk in table_slots_p:
                    for band in detect_table_illustration_bands(page, tuple(tbl_blk["bbox"]), pic_slots_p):
                        bx0, by0, bx1, by1 = band["band_bbox"]
                        b_clip = pymupdf.Rect(bx0, by0, bx1, by1) & page.rect
                        if b_clip.is_empty or b_clip.width < 16 or b_clip.height < 16:
                            continue
                        b_pix = dl.get_pixmap(matrix=dpi_mat, clip=b_clip, alpha=False)
                        b_img = Image.frombytes("RGB", [b_pix.width, b_pix.height], b_pix.samples)
                        if is_blank_image(b_img):
                            continue
                        b_img.thumbnail((min(max_dim, 1800), min(max_dim, 1800)))
                        b_prompt = self._format_prompt(
                            self.vis_raw_prompts["table_band"]
                            + f"\nContexte : cette bande contient {band['expected_count']} croquis côte à côte de gauche à droite."
                        )
                        vlm_jobs_by_page[pno].append(
                            {
                                "pno": pno,
                                "slot_idx": tbl_slot,
                                "kind": "table_band_vis",
                                "img": b_img,
                                "prompt": b_prompt,
                                "max_tokens": 512,
                                "reg_pdf_txt": "",
                                "crop_words": [],
                                "pw": pw,
                                "bbox": band["band_bbox"],
                                "band_meta": band,
                                "json_schema": self.json_schemas["table_band"],
                            }
                        )

            # Priorité 1 (Scans) : lecture VLM ciblée de la bande d'en-tête si norme source absente
            if (
                pno > 1
                and (pno in scanned_pages_set or p_source != "pymupdf")
                and extract_source_standard_from_header(running_headers.get(pno, "")) is None
            ):
                ink_h, hy0, hy1 = compute_band_ink_and_trim(page, 0.012 * ph, 0.088 * ph)
                if ink_h >= 0.004 and (hy1 - hy0) >= 7.0:
                    h_clip = pymupdf.Rect(0.0, max(0.0, hy0 - 4.0), pw, min(0.105 * ph, hy1 + 4.0)) & page.rect
                    if not h_clip.is_empty and h_clip.width >= 20 and h_clip.height >= 6:
                        h_pix = dl.get_pixmap(matrix=dpi_mat, clip=h_clip, alpha=False)
                        h_img = Image.frombytes("RGB", [h_pix.width, h_pix.height], h_pix.samples)
                        if not is_blank_image(h_img):
                            h_img.thumbnail((max_dim, max_dim))
                            vlm_jobs_by_page[pno].append(
                                {
                                    "pno": pno,
                                    "slot_idx": -1,
                                    "kind": "header_ocr",
                                    "img": h_img,
                                    "prompt": self.prompts["header_ocr"],
                                    "max_tokens": 96,
                                    "reg_pdf_txt": "",
                                    "crop_words": [],
                                    "pw": pw,
                                    "bbox": (0.0, hy0, pw, hy1),
                                    "json_schema": None,
                                }
                            )

            # Filet de sécurité anti-page-vide (ex: texte vectoriel sur fond coloré sans couche PyMuPDF ni détection Docling)
            if not raw_pages_blocks_part[pno] and not vlm_jobs_by_page[pno]:
                probe_mat = pymupdf.Matrix(150.0 / 72.0, 150.0 / 72.0)
                probe_pix = dl.get_pixmap(matrix=probe_mat, clip=page.rect, alpha=False)
                probe_img = Image.frombytes("RGB", [probe_pix.width, probe_pix.height], probe_pix.samples)
                if not is_blank_image(probe_img):
                    if page_non_blank_out is not None:
                        page_non_blank_out[pno] = True
                    full_pix = dl.get_pixmap(matrix=dpi_mat, clip=page.rect, alpha=False)
                    full_img = Image.frombytes("RGB", [full_pix.width, full_pix.height], full_pix.samples)
                    full_img.thumbnail((max_dim, max_dim))
                    full_bbox = (0.0, 0.0, pw, ph)
                    raw_pages_blocks_part[pno].append(
                        {
                            "kind": "text",
                            "bbox": full_bbox,
                            "content": "",
                            "asset_path": None,
                            "extraction_meta": {
                                "region_id": 1,
                                "docling_label": "empty_page_fallback",
                            },
                        }
                    )
                    vlm_jobs_by_page[pno].append(
                        {
                            "pno": pno,
                            "slot_idx": 0,
                            "kind": "text",
                            "img": full_img,
                            "prompt": self.prompts["text"],
                            "max_tokens": 3072,
                            "reg_pdf_txt": " ".join(w[4] for w in p_words),
                            "crop_words": p_words,
                            "pw": pw,
                            "bbox": full_bbox,
                            "json_schema": None,
                        }
                    )
                elif page_non_blank_out is not None:
                    page_non_blank_out[pno] = False
            elif page_non_blank_out is not None:
                page_non_blank_out[pno] = True

        return raw_pages_blocks_part, vlm_jobs_by_page, assets_bytes_part, page_dicts_part

    def _prepare_pdf_cpu(
        self,
        pdf_bytes: bytes,
        doc_name: str,
        *,
        dpi: int = 300,
        max_dim: int = 2400,
        enable_native_fast_path: bool = False,
        tmp_tag: str = "0",
    ) -> dict:
        """
        Phase 100 % CPU (recouvrable avec l'inférence GPU du PDF précédent) :
        PyMuPDF pré-analyse + Docling double-régime + routage régions + crops des pages non triagées.
        """
        import pymupdf
        from PIL import Image

        t_start = time.perf_counter()
        t_layout = t_start
        cfg = getattr(self, "extractor_config", DEFAULT_CONFIG)
        active_mid = str(getattr(self, "model_id", None) or getattr(cfg, "model_id", None) or "")
        is_lighton_cpu = is_lighton_model(active_mid) if active_mid else is_lighton_model()
        if is_lighton_cpu and getattr(cfg, "lighton_max_dim_override", None):
            max_dim = int(cfg.lighton_max_dim_override)
        doc_id = slugify_doc_id(doc_name)
        tmp_pdf = Path(f"/tmp/{doc_id}_{tmp_tag}.pdf")
        tmp_pdf.write_bytes(pdf_bytes)

        out_vol_dir = Path(f"/results/v8_7/{doc_id}")
        assets_vol_dir = out_vol_dir / "assets"
        assets_vol_dir.mkdir(parents=True, exist_ok=True)

        try:
            # 1a. Pré-analyse PyMuPDF sous verrou (rapide, libère le verrou avant Docling)
            with self._get_pymupdf_lock():
                with pymupdf.open(tmp_pdf) as pdf:
                    total_pages = len(pdf)
                    page_sizes = {i + 1: (pdf[i].rect.width, pdf[i].rect.height) for i in range(total_pages)}
                    pdf_texts_clean, pdf_words_clean = extract_clean_pdf_pages(
                        pdf,
                        enable_cnd_margin_protection=cfg.enable_cnd_margin_protection,
                        enable_monopage_margin_preservation=cfg.enable_monopage_margin_preservation,
                    )
                    page_drawings = {i + 1: pdf[i].get_drawings() for i in range(total_pages)}
                    page_pdf_wc = {p: len(WORD_RE.findall(pdf_texts_clean.get(p, ""))) for p in range(1, total_pages + 1)}

                    page_image_boxes: dict[int, list[tuple[float, float, float, float, int, int]]] = {}
                    page_body_ink: dict[int, float] = {}
                    for i in range(total_pages):
                        pno = i + 1
                        ibs = []
                        try:
                            for im in pdf[i].get_image_info():
                                bb = im.get("bbox")
                                if bb:
                                    ibs.append(
                                        (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]), int(im.get("width", 0)), int(im.get("height", 0)))
                                    )
                        except Exception:
                            pass
                        page_image_boxes[pno] = ibs

                        if not pdf_texts_clean.get(pno, "").strip():
                            pw, ph = page_sizes[pno]
                            if any(((b[2] - b[0]) * (b[3] - b[1])) >= 0.65 * pw * ph for b in ibs):
                                page_body_ink[pno] = compute_body_ink_ratio(pdf[i])

                    scanned_pages_set = {pno for pno, ink in page_body_ink.items() if ink >= 0.004}

            # 1b. Docling Double-Régime (sans verrou PyMuPDF -> recouvre 100 % le GPU vLLM en mode batch)
            conv_entries = self._run_dual_regime_docling(
                tmp_pdf=tmp_pdf,
                doc_id=doc_id,
                total_pages=total_pages,
                initial_scanned_pages=scanned_pages_set,
            )
            raw_by_page, ocr_texts_by_page, ocr_words_by_page, had_raw_visuals = extract_docling_page_signals(
                conv_entries,
                page_sizes,
                enable_monopage_margin_preservation=cfg.enable_monopage_margin_preservation,
            )
            effective_texts, effective_words, anchor_sources = merge_pdf_and_ocr_anchors(
                page_sizes, pdf_texts_clean, pdf_words_clean, ocr_texts_by_page, ocr_words_by_page
            )
            docling_headers = extract_docling_running_headers(conv_entries, page_sizes)

            # 1c. Routage, en-têtes, vignettes triage et crops des pages non triagées (sous verrou PyMuPDF)
            triage_targets: list[tuple[int, Image.Image]] = []
            with self._get_pymupdf_lock():
                with pymupdf.open(tmp_pdf) as pdf:
                    pdf_pages_map = {i + 1: pdf[i] for i in range(total_pages)}
                    routed_regions = build_page_regions(
                        None,
                        page_sizes,
                        effective_texts,
                        effective_words,
                        page_drawings,
                        page_image_boxes=page_image_boxes,
                        page_body_ink=page_body_ink,
                        pdf_pages=pdf_pages_map,
                        pre_extracted_raw_by_page=raw_by_page,
                        pre_had_raw_visuals=had_raw_visuals,
                        scanned_pages_override=scanned_pages_set,
                        enable_picture_table_recovery=cfg.enable_picture_table_recovery,
                        enable_vector_grid_table_recovery=cfg.enable_vector_grid_table_recovery,
                        enable_body_coverage_audit=cfg.enable_body_coverage_audit,
                        enable_cnd_margin_protection=cfg.enable_cnd_margin_protection,
                        enable_monopage_margin_preservation=cfg.enable_monopage_margin_preservation,
                        enable_fullpage_fast_path=cfg.enable_fullpage_fast_path,
                        fullpage_render_dpi=dpi,
                        fullpage_render_max_dim=max_dim,
                        fullpage_min_glyph_px=float(getattr(cfg, "fullpage_min_glyph_px", 0.0) or 0.0),
                        fullpage_glyph_guard_min_words=int(getattr(cfg, "fullpage_glyph_guard_min_words", 600) or 600),
                    )

                    excluded_hdr_bboxes = {
                        pno_e: [tuple(r.bbox) for r in routed_regions.get(pno_e, []) if r.kind in ("table", "picture")]
                        for pno_e in range(1, total_pages + 1)
                    }
                    running_headers = extract_running_headers(pdf, excluded_bboxes_by_page=excluded_hdr_bboxes)
                    for pno_h in range(1, total_pages + 1):
                        if not (running_headers.get(pno_h) or "").strip() and docling_headers.get(pno_h):
                            running_headers[pno_h] = docling_headers[pno_h]

                    for pno in range(1, total_pages + 1):
                        pw, ph = page_sizes[pno]
                        if needs_visual_page_triage(
                            routed_regions.get(pno, []),
                            pno,
                            pw,
                            ph,
                            is_scanned=(pno in scanned_pages_set),
                            page_ink=page_body_ink.get(pno, 0.0),
                        ):
                            # Sous LightOnOCR-3, rend la page à résolution utile (<=220 DPI / max_dim)
                            # pour pouvoir réutiliser directement la sortie `"grounding"` sur pages simples
                            # sans relancer un second appel Passe 1 redondant.
                            tri_dpi = min(dpi, 220) if is_lighton_cpu else 120
                            tri_max = max_dim if is_lighton_cpu else 1024
                            pix_low = pdf[pno - 1].get_pixmap(dpi=tri_dpi)
                            t_img = Image.frombytes("RGB", [pix_low.width, pix_low.height], pix_low.samples)
                            t_img.thumbnail((tri_max, tri_max))
                            triage_targets.append((pno, t_img))

                    triage_pno_set = {pno for pno, _ in triage_targets}
                    ready_pages = [p for p in range(1, total_pages + 1) if p not in triage_pno_set]
                    page_non_blank: dict[int, bool] = {}
                    raw_pages_blocks, vlm_jobs_by_page, assets_bytes, page_dicts = self._build_crops_for_pages(
                        pdf,
                        ready_pages,
                        doc_id=doc_id,
                        assets_vol_dir=assets_vol_dir,
                        page_sizes=page_sizes,
                        routed_regions=routed_regions,
                        effective_words=effective_words,
                        anchor_sources=anchor_sources,
                        page_drawings=page_drawings,
                        scanned_pages_set=scanned_pages_set,
                        running_headers=running_headers,
                        dpi=dpi,
                        max_dim=max_dim,
                        enable_native_fast_path=enable_native_fast_path,
                        page_non_blank_out=page_non_blank,
                    )

            layout_time = time.perf_counter() - t_layout
            return {
                "t_start": t_start,
                "layout_time": layout_time,
                "doc_id": doc_id,
                "doc_name": doc_name,
                "tmp_pdf": tmp_pdf,
                "out_vol_dir": out_vol_dir,
                "assets_vol_dir": assets_vol_dir,
                "dpi": dpi,
                "max_dim": max_dim,
                "enable_native_fast_path": enable_native_fast_path,
                "total_pages": total_pages,
                "page_sizes": page_sizes,
                "page_drawings": page_drawings,
                "page_pdf_wc": page_pdf_wc,
                "page_non_blank": page_non_blank,
                "scanned_pages_set": scanned_pages_set,
                "effective_texts": effective_texts,
                "effective_words": effective_words,
                "anchor_sources": anchor_sources,
                "routed_regions": routed_regions,
                "running_headers": running_headers,
                "triage_targets": triage_targets,
                "raw_pages_blocks": raw_pages_blocks,
                "vlm_jobs_by_page": vlm_jobs_by_page,
                "assets_bytes": assets_bytes,
                "page_dicts": page_dicts,
            }
        except Exception:
            tmp_pdf.unlink(missing_ok=True)
            raise

__all__ = ["CropBuilderMixin"]
