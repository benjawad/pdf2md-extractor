"""Rattrapage des références normatives manquantes, piloté par la gate `normative_recall_per_page` du builder.

Constat (CND, 10/12/2026) : sur les sorties pleine page, le builder bloque sur « normes manquantes par page »
(difficile p3 : NF EN 583-1 ; bench p26 : NF EN 1712 / 1713 / 1714). Ces codes sont dans la couche native
mais la lecture pleine page les a sautés, et le rattrapage de couverture les rejette : une ligne
« NF EN 583-1 (A 09-340-1) … Partie 1 » compte plus de 30 % de nombres et passe pour une ligne de tableau.

Sur PDF d'origine numérique seulement : chaque code cité dans la couche native et absent de la sortie fait
insérer, à sa place de lecture, la ou les lignes natives qui le portent (jusqu'au code suivant).
"""
from __future__ import annotations


def rescue_missing_norms(md: str, page, *, layer=None, max_blocks: int = 8) -> tuple[str, list[str]]:
    from pdf2md_extractor.components import extract_standards_cited

    from pdf2md_extractor.coverage import NativeCoverageRescue
    from pdf2md_extractor.text_layer import NativeTextLayer

    layer = layer or NativeTextLayer.from_page(page)
    if not layer.is_born_digital:
        return md, []
    native_codes = list(dict.fromkeys(extract_standards_cited(page.get_text() or "")))
    have = set(extract_standards_cited(md or ""))
    missing = [c for c in native_codes if c not in have]
    if not missing:
        return md, []
    miss = set(missing)

    def select(block, _cov) -> bool:
        return bool(miss & set(extract_standards_cited(block.text)))

    def text_for(block) -> str:
        lines = [ln.strip() for ln in block.text.splitlines() if ln.strip()]
        keep, on = [], False
        for ln in lines:
            codes = set(extract_standards_cited(ln))
            if codes:
                on = bool(codes & miss)
            if on:
                keep.append(ln)
        return " ".join(keep)

    res = NativeCoverageRescue(max_blocks=max_blocks).insert_selected(md, layer, select, text_for)
    if not res.applied:
        return md, []
    now = set(extract_standards_cited(res.text))
    return res.text, [c for c in missing if c in now]


__all__ = ["rescue_missing_norms"]
