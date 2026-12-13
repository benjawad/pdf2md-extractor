"""CPU orchestration of the pipeline, shared by the document pipeline (`modal_app.main`) and the fr-bench
runner (`eval/frbench_gpu.py --mode pipeline`): what is measured is exactly what runs in production.

Full chain for one page:
  full-page read (5 MP, tiles when glyphs are small)                             [GPU]
  -> band re-read when the page is truncated or loops                            [GPU, `repair`]
  -> scanned table of contents re-read in grounding mode                         [GPU]
  -> figure pass (locate and read figures in grounding mode)                     [GPU]
  -> Docling dual-regime regions                                                 [CPU on Modal]
  -> tables re-read on crops (300 DPI, grounding) + `components.tables` chain    [GPU + CPU]
  -> assembly (native text layer alignment, coverage rescue) then the steps      [CPU]
     hygiene -> tables (arbitration) -> figures (printed / <description>) -> mdtables -> norms -> equations
  -> DocumentRecord (typed blocks + bbox, sections, metadata, QA gates)          [CPU]

`call(payloads)`: {key: (PDF bytes, [plans])} -> {key: [results per plan]} (LightOnReader.read_many, in batches).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from pdf2md_extractor.post_steps import STEP_ORDER


@dataclass
class PipelineSettings:
    tables: bool = True          # voie tableaux (Docling + crop + arbitrage)
    repair: bool = True          # relecture des pages tronquées / en boucle
    figure_mode: str = "tagged"  # imprimé dans le texte, généré dans <description>
    table_policy: str = "verified"
    steps: tuple = STEP_ORDER
    structure: bool = True       # DocumentRecord + hard gates

    def as_dict(self) -> dict:
        return {"tables": self.tables, "repair": self.repair, "figure_mode": self.figure_mode,
                "table_policy": self.table_policy, "steps": list(self.steps), "structure": self.structure}


@dataclass
class DocState:
    raw: bytes
    page_plans: list                       # PagePlan (routing.py)
    plan_dicts: list[dict]
    out: dict = field(default_factory=dict)       # page -> résultat GPU pleine page
    regions: dict = field(default_factory=dict)   # page -> régions Docling
    docling_error: str | None = None
    crops: dict = field(default_factory=dict)     # page -> [{"html", "bbox", ...}]
    repairs: dict = field(default_factory=dict)   # page -> raison
    figs: dict = field(default_factory=dict)      # page -> [Markdown figure] (passe figures)


def stage_repair(docs: dict[str, DocState], call, *, log=print) -> int:
    """Relit en 2 bandes les pages tronquées ou en boucle ; garde la meilleure lecture. Renvoie le nombre relu."""
    import pymupdf

    from pdf2md_extractor.repair import band_plan, choose, reread_reason

    payloads, why = {}, {}
    for k, st in docs.items():
        plans = []
        with pymupdf.open(stream=st.raw, filetype="pdf") as d:
            for pn, rec in st.out.items():
                reason = reread_reason(rec)
                pd = st.plan_dicts[pn - 1]
                if reason and pd.get("strategy") in ("fullpage", "tiled"):
                    page = d[pn - 1]
                    plans.append(band_plan(pd, page.rect.width, page.rect.height))
                    why[(k, pn)] = reason
        if plans:
            payloads[k] = (st.raw, plans)
    if not payloads:
        return 0
    log(f"[repair] relecture en bandes : {len(why)} page(s) ({sum(1 for r in why.values() if r == 'loop')} boucle(s), "
        f"{sum(1 for r in why.values() if r == 'truncation')} troncature(s))")
    n = 0
    for k, res in call(payloads).items():
        for r in res:
            pn = r["page_no"]
            best, reason = choose(docs[k].out[pn], r)
            docs[k].out[pn] = best
            docs[k].repairs[pn] = {"trigger": why.get((k, pn)), "decision": reason}
            n += bool(best.get("reread"))
    return n


def stage_tables(docs: dict[str, DocState], call, *, log=print) -> int:
    """Tableaux Docling relus sur crop ; résultat dans `DocState.crops`. Renvoie le nombre de tableaux."""
    import pymupdf

    from pdf2md_extractor.table_pass import postprocess_table_crop, select_table_regions, table_read_plan
    from pdf2md_extractor.text_layer import NativeTextLayer

    payloads, plan_tiles = {}, {}
    for k, st in docs.items():
        if not st.regions:
            continue
        plans = []
        with pymupdf.open(stream=st.raw, filetype="pdf") as d:
            for pn, regs in st.regions.items():
                page = d[int(pn) - 1]
                tabs = select_table_regions(page, regs, page_no=int(pn))
                if not tabs:
                    continue
                plan = table_read_plan(page, regs, tabs, page_no=int(pn))
                if plan["tiles"]["tiles"]:
                    plans.append(plan)
                    plan_tiles[(k, int(pn))] = plan["tiles"]["tiles"]
        if plans:
            payloads[k] = (st.raw, plans)
    if not payloads:
        return 0
    log(f"[tables] tableaux relus sur crop : {sum(len(t) for t in plan_tiles.values())} tableau(x) sur {len(plan_tiles)} page(s)")
    n = 0
    for k, res in call(payloads).items():
        st = docs[k]
        with pymupdf.open(stream=st.raw, filetype="pdf") as d:
            for r in res:
                pn = r["page_no"]
                tiles = plan_tiles.get((k, pn)) or []
                texts = r.get("tile_texts") or []
                if r.get("error") or len(texts) != len(tiles):
                    continue  # lecture perdue : la page garde ses tableaux pleine page
                page = d[pn - 1]
                bd = NativeTextLayer.from_page(page).is_born_digital
                fins = r.get("finish_reasons") or [None] * len(texts)
                st.crops[pn] = [{**postprocess_table_crop(t, page, tile["bbox"], finish_reason=f, born_digital=bd), "raw": t, "finish_reason": f}
                                for t, tile, f in zip(texts, tiles, fins)]
                n += len(texts)
    return n


def assemble_page(page, plan, rec: dict | None, *, settings: PipelineSettings, qa, post=None, verifier=None,
                  adapt_toc=None, figure_mds: list[str] | None = None, crops: list[dict] | None = None) -> tuple[str, dict, list[dict]]:
    """Assemblage (`finalize_page` + passe figures) puis étapes CPU. -> (Markdown, trace, fiches figure)."""
    from pdf2md_extractor.assemble import finalize_page
    from pdf2md_extractor.figure_pass import has_placeholders, insert_figures
    from pdf2md_extractor.text_layer import NativeTextLayer
    from pdf2md_extractor.post_steps import page_postprocess

    md, trace = finalize_page(page, plan, rec, qa=qa, post=post, verifier=verifier, adapt_toc=adapt_toc)
    if figure_mds is not None and has_placeholders(md):
        md, used = insert_figures(md, figure_mds)
        trace["figure_pass"] = {"figures": len(figure_mds), "inserted": used}
    steps = tuple(s for s in settings.steps if s != "tables" or settings.tables)
    bd = NativeTextLayer.from_page(page).is_born_digital
    md, tr, figs = page_postprocess(md, page, crops or [], steps, policy=settings.table_policy,
                                    figure_mode=settings.figure_mode, born_digital=bd)
    trace["steps"] = tr
    trace["born_digital"] = bd
    for t in tr:
        if t["step"] == "tables" and t["use"] in ("crop", "inserted"):
            qa.add("table_crop_reread", f"tableau relu sur crop retenu p.{plan.page_no} ({t['use']})", page=plan.page_no)
        elif t["step"] == "norms":
            qa.add("norms_rescued", f"normes réinsérées depuis la couche native p.{plan.page_no} : {', '.join(t['inserted'])}", page=plan.page_no)
    if rec and rec.get("reread"):
        qa.add("page_reread", f"page relue en bandes p.{plan.page_no}", page=plan.page_no)
    return md, trace, figs


__all__ = ["PipelineSettings", "DocState", "stage_repair", "stage_tables", "assemble_page"]
