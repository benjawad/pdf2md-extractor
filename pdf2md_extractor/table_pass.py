"""Passe tableaux : la voie tableaux sur crop, branchée sur la lecture pleine page.

Pour chaque région `table` détectée par Docling (régime natif ou scan RapidOCR + TableFormer) :
1. crop avec un padding sûr (`compute_safe_clip_rect`), rendu à 300 DPI, grand côté ≤ 2 048 px
   (`DEFAULT_MAX_DIM`) ;
2. lecture LightOn en mode `grounding` (`resolve_lighton_mode` : un tableau = grounding) ;
3. post-traitement, dans le même ordre que la lecture sur crop d'origine : retrait des balises
   grounding, `clean_md`, `html_tables_to_markdown`, `normalize_markdown_pipe_tables`,
   `recover_flat_normative_table`, `fill_markdown_table_rowspans`, `reconcile_table_top_caption`,
   `reconcile_native_table_row_alignment`, `restore_table_scientific_exponents`,
   `apply_pymupdf_orthographic_anchor`, `repair_equation_crop`, confrontation à la grille native PyMuPDF,
   puis `record_table_structure` (IR canonique -> HTML avec th / rowspan / colspan).
Le résultat (HTML canonique + bbox) part ensuite dans `table_merge.merge_page_tables`, qui arbitre avec la
lecture pleine page.

Rejeu CPU sur fr-bench avec les tableaux lus sur crop (mêmes régions, même chaîne) : long_table 73,9 -> 80,6,
long_table2 73,7 -> 79,6, total 75,19 -> 76,9 % (+75 / −36 tests, p = 0,0003), aucune autre catégorie en recul.
"""
from __future__ import annotations

TABLE_DPI = 300
TABLE_MAX_DIM = 2048
TABLE_MAX_TOKENS_CAP = 6144  # budget étendu des tableaux tronqués


def table_max_tokens(bbox) -> int:
    """Budget (`dyn_max` des régions table), relevé au plafond de relance des tableaux tronqués."""
    x0, y0, x1, y1 = bbox
    area = max(0.0, (x1 - x0) * (y1 - y0))
    return int(min(TABLE_MAX_TOKENS_CAP, max(1024, area * 0.08 + 384)))


def _region(d: dict, page_no: int):
    from pdf2md_extractor.components.models import Region

    return Region(page_no=page_no, kind=d.get("kind", "text"), bbox=tuple(d["bbox"]), region_id=int(d.get("region_id", 0)),
                  docling_label=d.get("docling_label", ""), subtype=d.get("subtype", ""),
                  confidence=float(d.get("confidence", 1.0)), table_hint=tuple(d["table_hint"]) if d.get("table_hint") else None)


def select_table_regions(page, regions: list[dict], *, page_no: int) -> list[dict]:
    """Régions `table` Docling d'une page, sans les fausses listes QCM (filtre `_is_borderless_qcm_list`)."""
    from pdf2md_extractor.components import _is_borderless_qcm_list

    tables = [r for r in regions if r.get("kind") == "table"]
    if not tables:
        return []
    words = page.get_text("words") or []
    draws = []
    if words:
        try:
            draws = page.get_drawings()
        except Exception:
            draws = []
    out = []
    for r in tables:
        if words and _is_borderless_qcm_list(tuple(r["bbox"]), words, draws):
            continue
        out.append(r)
    return sorted(out, key=lambda r: (r["bbox"][1], r["bbox"][0]))


def table_read_plan(page, regions: list[dict], tables: list[dict], *, page_no: int) -> dict:
    """Plan GPU `table_read` : une requête grounding par tableau, crop (padding sûr, 300 DPI, ≤ 2 048 px)."""
    from pdf2md_extractor.components import compute_safe_clip_rect

    pw, ph = page.rect.width, page.rect.height
    neigh = [_region(r, page_no) for r in regions]
    tiles = []
    for t in tables:
        cx0, cy0, cx1, cy1 = compute_safe_clip_rect(_region(t, page_no), neigh, pw, ph)
        cx0, cy0, cx1, cy1 = max(0.0, cx0), max(0.0, cy0), min(pw, cx1), min(ph, cy1)
        if cx1 - cx0 < 6 or cy1 - cy0 < 5:
            continue  # même seuil que la lecture sur crop ; écarté ici pour que chaque image rendue corresponde à sa tuile
        tiles.append({"x0": cx0, "y0": cy0, "x1": cx1, "y1": cy1, "max_tokens": table_max_tokens(t["bbox"]), "bbox": list(t["bbox"])})
    return {
        "page_no": page_no, "strategy": "table_read", "prompt_mode": "grounding", "split_tiles": True,
        "render": "table", "born_digital": False, "max_tokens": max((t["max_tokens"] for t in tiles), default=2048),
        "tiles": {"mode": "tables", "scale_px_per_pt": TABLE_DPI / 72, "tiles": tiles},
    }


NATIVE_GRID_OVERRIDE = False  # mesuré sur le run GPU fr-bench (11/12) : voir la note dans `postprocess_table_crop`


def postprocess_table_crop(raw: str, page, bbox, *, finish_reason: str | None = None, born_digital: bool = True,
                           native_grid: bool | None = None) -> dict:
    """Chaîne de post-traitement d'un tableau lu sur crop -> {"html", "markdown", "native_override"}."""
    import re

    from pdf2md_extractor.components import (
        apply_pymupdf_orthographic_anchor,
        clean_md,
        fill_markdown_table_rowspans,
        html_tables_to_markdown,
        native_table_grid_from_page,
        normalize_markdown_pipe_tables,
        reconcile_native_table_row_alignment,
        reconcile_table_top_caption,
        reconcile_table_with_native_grid,
        record_table_structure,
        recover_flat_normative_table,
        repair_equation_crop,
        restore_table_scientific_exponents,
        strip_lighton_grounding_tags,
    )

    x0, y0, x1, y1 = bbox
    words = (page.get_text("words") or []) if born_digital else []
    crop_words = [w[:5] for w in words if w[3] > y0 - 28.0 and w[1] < y1 + 8.0 and w[2] > x0 - 8.0 and w[0] < x1 + 8.0]
    reg_pdf_txt = " ".join(w[4] for w in crop_words)
    anchor = "pymupdf" if born_digital and words else "none"

    adapted = strip_lighton_grounding_tags(raw or "")
    # Run GPU fr-bench (11/12) : le crop d'une région table contient parfois aussi le titre au-dessus
    # (« # INVENTAIRE DU CHALET… » puis <table>). La chaîne crop l'injecte alors comme 1re ligne du tableau et le
    # vrai en-tête descend en 3e ligne (tests « Top heading » perdus). Le texte autour est déjà dans la lecture
    # pleine page : on ne garde que le ou les tableaux du crop.
    frags = re.findall(r"<table\b.*?</table\s*>", adapted, re.I | re.S)
    if frags:
        adapted = "\n\n".join(frags)
    txt = clean_md(adapted, source_text=reg_pdf_txt)
    txt = html_tables_to_markdown(txt)
    txt = clean_md(txt, source_text=reg_pdf_txt)
    txt = normalize_markdown_pipe_tables(txt)
    if "| ---" not in txt:
        txt = recover_flat_normative_table(txt, strict=False)
    if "| ---" in txt:
        txt = fill_markdown_table_rowspans(txt)
    txt = reconcile_table_top_caption(txt, crop_words, tuple(bbox))
    txt = reconcile_native_table_row_alignment(txt, crop_words, tuple(bbox))
    txt = restore_table_scientific_exponents(txt, page_dict=page.get_text("dict") if born_digital else None, reg_bbox=tuple(bbox))
    strict = [w for w in crop_words if w[3] > y0 - 4.0 and w[1] < y1 + 4.0 and w[2] > x0 - 6.0 and w[0] < x1 + 6.0]
    txt = apply_pymupdf_orthographic_anchor(txt, strict or crop_words, anchor_source=anchor, page_pdf_word_count=len(words),
                                            page_words=[w[:5] for w in words])
    txt, _trunc = repair_equation_crop(txt, stopped_on_spacing=False, truncated=(finish_reason == "length"),
                                       crop_pdf_words=strict, page_w=page.rect.width, reg_bbox=tuple(bbox))
    src_html = adapted
    native_override = False
    # Remplacement par la grille native PyMuPDF (`reconcile_table_with_native_grid`) : désactivé par défaut.
    # Sur fr-bench, il remplace une lecture juste par une grille vectorielle qui contient la ligne de titre
    # fusionnée et une ligne vide (frbench_2ddcd0…, 5 tests « Top heading » perdus) ; même constat sur la pleine page
    # (0 test gagné sur 10). Réactivable pour l'ablation : `native_grid=True` ou NATIVE_GRID_OVERRIDE.
    use_grid = NATIVE_GRID_OVERRIDE if native_grid is None else native_grid
    if use_grid and born_digital and "| ---" in txt:
        grid = native_table_grid_from_page(page, tuple(bbox))
        if grid:
            txt_n, replaced = reconcile_table_with_native_grid(txt, grid)
            if replaced:
                txt, src_html, native_override = txt_n, "", True
    blk = {"content": txt, "extraction_meta": {}}
    if "<table" in src_html.lower() or "| ---" in txt or native_override:
        record_table_structure(blk, src_html, enable_canonical_table_ir=True)
    html = ((blk["extraction_meta"].get("benchmark_table") or {}).get("html") or "").strip()
    return {"html": html or txt, "markdown": txt, "native_override": native_override, "bbox": list(bbox)}


__all__ = ["TABLE_DPI", "TABLE_MAX_DIM", "table_max_tokens", "select_table_regions", "table_read_plan", "postprocess_table_crop"]
