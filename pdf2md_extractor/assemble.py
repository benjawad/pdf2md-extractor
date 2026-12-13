"""Assemblage CPU d'une page après la lecture GPU.

Une seule implémentation, partagée par le pipeline CND (`modal_app.main`) et le banc fr-bench
(`eval/frbench_gpu.py`) : ce qui est mesuré sur fr-bench est exactement ce qui tourne sur le CND.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Any, Callable

from pdf2md_extractor.planning import native_toc_markdown, verify_tables_html
from pdf2md_extractor.qa import QACollector
from pdf2md_extractor.routing import PagePlan


def finalize_page(
    page,
    plan: PagePlan,
    raw: dict | None,
    *,
    qa: QACollector,
    post: Any = None,
    verifier: Any = None,
    adapt_toc: Callable[[str], str] | None = None,
) -> tuple[str, dict]:
    """
    Transforme la sortie GPU d'une page (`raw` = {"text", "finish_reasons", "n_tiles", "toc_reread"?}) en
    Markdown final :
    - sommaire natif ou texte natif sans appel GPU (selon le plan) ;
    - adaptation de la sortie `grounding` des sommaires scannés ;
    - post-traitement guidé par la couche native (pages d'origine numérique) ;
    - contrôle des tableaux HTML par la grille native PyMuPDF ;
    - alertes QA typées (troncature, page vide, réparations).
    `post` : TextLayerPostprocessor | None ; `verifier` : pdf2md_extractor.components.tables.NativeLayerVerifier | None ;
    `adapt_toc` : pdf2md_extractor.components.cleaning.TextCleaner.adapt_lighton_toc_output | None.
    """
    pno = plan.page_no
    if plan.strategy == "native_text" or (plan.strategy == "toc_path" and plan.postprocess):
        md = native_toc_markdown(page) if plan.strategy == "toc_path" else (page.get_text() or "")
        trace: dict = {"source": "native_text_layer"}
    else:
        r = raw or {"text": "", "finish_reasons": []}
        md = r.get("text") or ""
        if plan.strategy == "toc_path" and not r.get("toc_reread") and adapt_toc is not None:
            md = adapt_toc(md)  # sortie grounding -> liste Markdown
        if "length" in (r.get("finish_reasons") or []):
            qa.add("truncation", f"sortie tronquée p.{pno}", page=pno)
        trace = {"n_tiles": r.get("n_tiles", 0), "toc_reread": bool(r.get("toc_reread"))}
        if plan.postprocess and post is not None:
            md, rep = post.process_page(md, page)
            trace["postprocess"] = asdict(rep)
            for st in rep.steps:
                if st.get("applied"):
                    qa.add(st["action"], f"{st['action']} p.{pno}", page=pno)
        if verifier is not None and plan.table_check == "native_grid" and "<table" in md:
            md, decisions = verify_tables_html(md, page, plan.table_regions, verifier)
            trace["tables"] = decisions
            n = sum(1 for d in decisions if d["use"] == "native")
            if n:
                qa.add("table_native_realign", f"{n} tableau(x) réaligné(s) sur la grille native p.{pno}", page=pno)
    if not md.strip() and len(page.get_text("words") or []) > 30:
        qa.add("blank_page_output", f"page vide en sortie p.{pno}", page=pno)
    return md, trace


__all__ = ["finalize_page"]
