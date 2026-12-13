"""Planification CPU : signaux de page (PyMuPDF), plan de lecture, sommaires natifs, contrôle des tableaux.

Importable sans Modal ni GPU (CLI `python -m pdf2md_extractor plan`, tests).
"""
from __future__ import annotations

import re
from collections import Counter

from pdf2md_extractor.routing import PagePlan, PageRouter, PageSignals


def _merge_boxes(boxes: list[tuple[float, float, float, float]], *, pad: float = 6.0) -> list[tuple[float, float, float, float]]:
    """Fusionne les boîtes qui se touchent ou se chevauchent (tracés d'une même figure découpés)."""
    out = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                a, b = out[i], out[j]
                if a[0] - pad <= b[2] and b[0] - pad <= a[2] and a[1] - pad <= b[3] and b[1] - pad <= a[3]:
                    out[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del out[j]
                    changed = True
                    break
            if changed:
                break
    return [tuple(b) for b in out]


def _figure_candidates(page, page_area: float, *, max_figures: int = 6) -> list[tuple[float, float, float, float]]:
    """
    Images raster (3 à 70 % de la page) et groupes de tracés vectoriels (>= 4 % de la page), fusionnés
    s'ils se touchent, plafonnés aux `max_figures` plus grands (p.33 du lot CND : 12 groupes sinon).
    """
    boxes: list[tuple[float, float, float, float]] = []
    try:
        for info in page.get_image_info():
            x0, y0, x1, y1 = info["bbox"]
            a = max(0.0, (x1 - x0) * (y1 - y0)) / page_area
            if 0.03 <= a <= 0.70:
                boxes.append((x0, y0, x1, y1))
    except Exception:
        pass
    try:
        for r in page.cluster_drawings():
            a = (r.x1 - r.x0) * (r.y1 - r.y0) / page_area
            if 0.04 <= a <= 0.85:
                boxes.append((r.x0, r.y0, r.x1, r.y1))
    except Exception:
        pass
    merged = [b for b in _merge_boxes(boxes) if (b[2] - b[0]) * (b[3] - b[1]) / page_area <= 0.90]
    merged.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    return merged[:max_figures]


_SECTION_LINE = re.compile(r"^\s*(?:[-*]\s+)?#{0,6}\s*(?:\d+(?:\.\d+)*|[IVXLC]+\.|Annexe\s+[A-Z]|Chapitre\s+\d+)\s+\S")
# Folio en fin de ligne : nombre arabe, ou romain en minuscules (pages liminaires « iv », « vi ») —
# pas de re.I, sinon « Annexe C » ou « civil » passeraient pour des folios.
_FOLIO_END = re.compile(r"(?:\.{2,}|…|\s)\s*(?:\d{1,4}|[ivxlcdm]{1,6})\s*\|?\s*$")


def looks_like_toc_without_folios(md: str, *, min_lines: int = 8) -> bool:
    """
    Sortie pleine page qui ressemble à un sommaire (lignes numérotées en série) sans numéros de page :
    LightOn en mode transcription supprime les folios (iso p7 : 53/1000) -> relecture en mode grounding.
    """
    lines = [ln for ln in (md or "").splitlines() if ln.strip()]
    numbered = [ln for ln in lines if _SECTION_LINE.match(ln)]
    if len(numbered) < min_lines or len(numbered) < 0.6 * len(lines):
        return False
    with_folio = sum(1 for ln in numbered if _FOLIO_END.search(ln))
    return with_folio < 0.2 * len(numbered)


def page_signals(page, page_no: int, *, domain: str = "cnd") -> PageSignals:
    from pdf2md_extractor.components.layout_router import LayoutRouter

    from pdf2md_extractor.text_layer import NativeTextLayer

    words = page.get_text("words") or []
    layer = NativeTextLayer.from_page(page)
    area = max(1.0, page.rect.width * page.rect.height)
    tables: list[tuple[float, float, float, float]] = []
    if layer.is_born_digital and len(words) >= 20:
        try:
            # Vrais tableaux seulement (>= 3 lignes, >= 2 colonnes) : find_tables voit aussi des encadrés et
            # des grilles de mise en page, qui ne doivent ni bloquer le tuilage ni déclencher le contrôle tableaux.
            tables = [tuple(t.bbox) for t in page.find_tables().tables
                      if getattr(t, "row_count", 0) >= 3 and getattr(t, "col_count", 0) >= 2]
        except Exception:
            tables = []
    figs = [] if not layer.is_born_digital and layer.image_coverage > 0.5 else _figure_candidates(page, area)
    is_toc = bool(words) and LayoutRouter._is_toc_page(page.get_text(), page_no)
    kinds = Counter({"table": len(tables), "picture": len(figs)})
    return PageSignals(
        page_no=page_no,
        width_pt=float(page.rect.width),
        height_pt=float(page.rect.height),
        words=[tuple(w[:5]) for w in words],
        born_digital=layer.is_born_digital,
        image_coverage=layer.image_coverage,
        region_kinds=kinds,
        # Sous-type inconnu sans Docling : le modèle à consignes classe lui-même (photo/logo écartés).
        picture_subtypes=Counter({"schematic": len(figs)}) if figs else Counter(),
        table_bboxes=tables,
        picture_bboxes=figs,
        is_toc=is_toc,
        domain=domain,
    )


def plan_document(pdf_bytes: bytes, router: PageRouter, *, domain: str = "cnd") -> list[PagePlan]:
    import pymupdf

    plans: list[PagePlan] = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        for i, page in enumerate(doc):
            plans.append(router.plan(page_signals(page, i + 1, domain=domain)))
    return plans


def native_toc_markdown(page) -> str:
    """Sommaire reconstruit depuis la couche native : « Titre .......... 12 » -> « - Titre — 12 »."""
    out = []
    for ln in (page.get_text() or "").splitlines():
        s = re.sub(r"\s*(?:\.\s*){3,}|\s*…+\s*", " … ", ln.strip())
        if not s:
            continue
        m = re.match(r"^(.*?)\s*…\s*([0-9ivxlcdmIVXLCDM]+)$", s)
        out.append(f"- {m.group(1).strip()} — {m.group(2)}" if m else s)
    return "\n".join(out)



_HTML_TABLE_RE = re.compile(r"<table\b.*?</table>", re.S | re.I)


def verify_tables_html(md: str, page, table_regions: list, verifier) -> tuple[str, list[dict]]:
    """
    Contrôle C2 sur les tableaux HTML de la pleine page : chaque grille native (PyMuPDF) est
    appariée au tableau HTML qui partage le plus de valeurs, puis `tables_policy.arbitrate` décide.
    Remplacement en HTML canonique à spans (jamais de Markdown déplié).
    """
    from pdf2md_extractor.tables_policy import arbitrate, expand_grid, grid_to_cells, parse_html_table, to_canonical_html

    html_tables = list(_HTML_TABLE_RE.finditer(md))
    if not html_tables or not table_regions:
        return md, []
    parsed = [parse_html_table(m.group(0)) for m in html_tables]
    decisions: list[dict] = []
    replacements: dict[int, str] = {}
    used: set[int] = set()
    for bbox in table_regions:
        grid = verifier.native_table_grid_from_page(page, bbox)
        if not grid:
            continue
        native_vals = {v for row in grid for v in row if v}
        best_i, best_overlap = None, 0.0
        for i, rows in enumerate(parsed):
            if i in used:
                continue
            vals = {v for row in expand_grid(rows) for v in row if v}
            ov = len(vals & native_vals) / max(1, len(vals | native_vals))
            if ov > best_overlap:
                best_i, best_overlap = i, ov
        if best_i is None or best_overlap < 0.3:
            continue
        used.add(best_i)
        dec = arbitrate(parsed[best_i], grid)
        decisions.append({"table_index": best_i, "use": dec.use, "reason": dec.reason, "agreement": round(dec.agreement, 3)})
        if dec.use == "native":
            replacements[best_i] = to_canonical_html(grid_to_cells(grid))
    if not replacements:
        return md, decisions
    out, last = [], 0
    for i, m in enumerate(html_tables):
        out.append(md[last:m.start()])
        out.append(replacements.get(i, m.group(0)))
        last = m.end()
    out.append(md[last:])
    return "".join(out), decisions




def render_plan_images(page, plan: dict) -> list:
    """
    Images PIL à envoyer au VLM pour une page, selon son plan (dict issu de `asdict(PagePlan)`) :
    - `render == "lanczos400"` : réglage LightOn de référence, identique à `run_lighton_brut.py`
      (rendu à 400 DPI puis réduction LANCZOS sous `max_pixels`, 5 MP par défaut) ;
    - sinon : une image par tuile du plan, rendue directement à l'échelle calculée par `tiling.plan_tiles`.
    """
    import math

    import pymupdf
    from PIL import Image

    if plan.get("render") == "lanczos400":
        dpi = int(plan.get("render_dpi") or 400)
        max_pixels = int(plan.get("max_pixels") or 5_000_000)
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        if img.width * img.height > max_pixels:
            s = math.sqrt(max_pixels / (img.width * img.height))
            img = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), Image.LANCZOS)
        return [img]
    w, h = page.rect.width, page.rect.height
    default_s = min(400 / 72, math.sqrt(5_000_000 / max(1.0, w * h)))
    tp = plan.get("tiles") or {"scale_px_per_pt": default_s, "tiles": [{"x0": 0, "y0": 0, "x1": w, "y1": h}]}
    s = float(tp["scale_px_per_pt"])
    images = []
    if plan.get("render") == "table":
        # Crop tableau : rendu 300 DPI puis `thumbnail` (grand côté ≤ 2 048 px).
        # Une image par tuile, sans en écarter aucune : la i-ème sortie GPU doit correspondre à la i-ème région.
        for t in tp["tiles"]:
            clip = pymupdf.Rect(t["x0"], t["y0"], t["x1"], t["y1"]) & page.rect
            if clip.is_empty:
                clip = pymupdf.Rect(t["x0"], t["y0"], t["x0"] + 8, t["y0"] + 8)
            pix = page.get_pixmap(matrix=pymupdf.Matrix(300 / 72, 300 / 72), clip=clip, alpha=False)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            img.thumbnail((2048, 2048))
            images.append(img)
        return images
    for t in tp["tiles"]:
        clip = pymupdf.Rect(t["x0"], t["y0"], t["x1"], t["y1"]) & page.rect
        if plan.get("render") == "figure" and not clip.is_empty:
            # figure recadrée : 300 DPI, grand côté plafonné à 2 048 px (réglage des crops)
            s = min(300 / 72, 2048 / max(1.0, clip.width, clip.height))
        if clip.is_empty or clip.width * s < 8 or clip.height * s < 8:
            continue  # tuile dégénérée (hors page, inversée) : ignorée plutôt que de faire échouer le lot
        pix = page.get_pixmap(matrix=pymupdf.Matrix(s, s), clip=clip, alpha=False)
        if pix.width and pix.height:
            images.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
    if not images:  # aucun morceau exploitable : la page entière au plafond de pixels
        pix = page.get_pixmap(matrix=pymupdf.Matrix(default_s, default_s), alpha=False)
        images.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
    return images

__all__ = ["page_signals", "plan_document", "native_toc_markdown", "verify_tables_html", "looks_like_toc_without_folios", "render_plan_images"]
