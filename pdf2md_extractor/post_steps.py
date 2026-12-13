"""Étapes CPU appliquées à une page déjà lue, partagées par le pipeline GPU et par le rejeu des traces.

Ordre fixe (chaque étape est une option, pour l'ablation) :
  hygiene   -> fiches figure hors des cellules, pictogrammes retirés, titre courant  (`figure_policy`, `running_headers`)
  tables    -> arbitrage lecture crop / lecture pleine page                          (`table_merge`)
  figures   -> imprimé dans le texte, généré balisé `<description>`                  (`figure_policy`)
  mdtables  -> tableaux pipe mal formés convertis en HTML                            (`markdown_tables`)
  norms     -> codes normatifs de la couche native absents de la sortie : réinsérés  (`norms`)
  equations -> `\\tag{n}` restaurés depuis la couche native (PDF numériques)          (`equations`)
"""
from __future__ import annotations

STEP_ORDER = ("hygiene", "tables", "figures", "mdtables", "norms", "equations")


def page_postprocess(md: str, page, crops: list[dict], steps=STEP_ORDER, *, policy: str = "verified",
                     figure_mode: str = "tagged", born_digital: bool | None = None) -> tuple[str, list[dict], list[dict]]:
    """
    `crops` : tableaux lus sur crop pour cette page ([{"html", "bbox"}], ordre de lecture).
    Renvoie (Markdown, trace, fiches figure structurées à ranger dans `structured_data`).
    """
    from pdf2md_extractor.equations import restore_equation_numbers
    from pdf2md_extractor.figure_policy import apply_figure_policy, hygiene
    from pdf2md_extractor.markdown_tables import repair_pipe_tables
    from pdf2md_extractor.table_merge import merge_page_tables, tokens
    from pdf2md_extractor.text_layer import NativeTextLayer

    tr: list[dict] = []
    structured: list[dict] = []
    if born_digital is None:
        born_digital = NativeTextLayer.from_page(page).is_born_digital
    if "hygiene" in steps:
        from pdf2md_extractor.running_headers import drop_running_header_heading

        md = hygiene(md)
        md, dropped = drop_running_header_heading(md)
        if dropped:
            tr.append({"step": "hygiene", "running_header_dropped": True})
    if "tables" in steps and crops:
        refs: list = [None] * len(crops)
        if born_digital:
            words = page.get_text("words")
            refs = []
            for c in crops:
                x0, y0, x1, y1 = c["bbox"]
                txt = " ".join(w[4] for w in words if w[0] >= x0 - 4 and w[2] <= x1 + 4 and w[1] >= y0 - 4 and w[3] <= y1 + 4)
                refs.append(tokens(txt) if txt.strip() else None)
        md, dec = merge_page_tables(md, crops, ref_words_by_table=refs, policy=policy)
        tr += [{"step": "tables", "use": d.use, "reason": d.reason, "crop": d.crop_shape, "full": d.full_shape} for d in dec]
    if "figures" in steps:
        md, structured = apply_figure_policy(md, figure_mode, native_text=page.get_text() if born_digital else "")
        if structured:
            tr.append({"step": "figures", "mode": figure_mode, "fiches": len(structured)})
    if "mdtables" in steps:
        md, n = repair_pipe_tables(md)
        if n:
            tr.append({"step": "mdtables", "repaired": n})
    if "norms" in steps and born_digital:
        from pdf2md_extractor.norms import rescue_missing_norms

        md, codes = rescue_missing_norms(md, page)
        if codes:
            tr.append({"step": "norms", "inserted": codes})
    if "equations" in steps:
        from pdf2md_extractor.equations import normalize_spacing_runs

        md, n_sp = normalize_spacing_runs(md)
        n = 0
        if born_digital:
            md, n = restore_equation_numbers(md, page)
        if n or n_sp:
            tr.append({"step": "equations", "restored": n, "spacing_runs": n_sp})
    return md, tr, structured


__all__ = ["STEP_ORDER", "page_postprocess"]
