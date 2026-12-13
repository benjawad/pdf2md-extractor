"""Rejeu CPU d'un run GPU fr-bench du pipeline à partir de SES PROPRES traces (aucun appel GPU).

Chaque document du run conserve les sorties GPU brutes : texte pleine page (après relecture éventuelle),
lectures grounding des figures (boîte + texte) et lectures des tableaux recadrés (bbox + texte + fin).
On réapplique l'assemblage CPU actuel (`pipeline.assemble_page`, `table_pass.postprocess_table_crop`)
puis l'évaluateur officiel — pour corriger l'assemblage et mesurer sans relancer le GPU.

  python -X utf8 -m pdf2md_extractor.eval.trace_replay --run pipeline --tag trace_replay
Sans modification du code, le rejeu doit reproduire les prédictions du run (contrôle `--check`).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from collections import Counter, defaultdict
from math import erf, sqrt

from pdf2md_extractor.eval.frbench_eval import CATEGORIES, FRB, evaluate_run, page_key, select_pages


def rebuild(run: str = "pipeline") -> tuple[dict[str, str], Counter]:
    import pymupdf

    from pdf2md_extractor.components.cleaning import TextCleaner
    from pdf2md_extractor.components.tables import NativeLayerVerifier

    from pdf2md_extractor.figure_pass import figure_markdown, native_text_in_box
    from pdf2md_extractor.postprocess import TextLayerPostprocessor
    from pdf2md_extractor.qa import QACollector
    from pdf2md_extractor.routing import PagePlan
    from pdf2md_extractor.table_pass import postprocess_table_crop
    from pdf2md_extractor.text_layer import NativeTextLayer
    from pdf2md_extractor.pipeline import PipelineSettings, assemble_page

    pymupdf.TOOLS.mupdf_display_errors(False)
    fields = {f.name for f in dataclasses.fields(PagePlan)}
    post, settings = TextLayerPostprocessor(), PipelineSettings(structure=False)
    pages_meta, _ = select_pages()
    pdf_of = {page_key(pm): str(pm["pdf_path"]) for pm in pages_meta}
    preds: dict[str, str] = {}
    stats = Counter()
    for dj in sorted((FRB / "runs" / run / "documents").glob("*.json")):
        d = json.loads(dj.read_text(encoding="utf-8"))
        tr = d.get("trace") or {}
        plans = [PagePlan(**{k: v for k, v in p.items() if k in fields}) for p in tr.get("plans") or []]
        raw = tr.get("raw") or {}
        page_tr = tr.get("pages") or tr.get("v11") or {}  # "v11" : clé des traces GPU écrites avant le renommage
        parts = []
        with pymupdf.open(pdf_of[dj.stem]) as doc:
            for p in plans:
                page = doc[p.page_no - 1]
                txt = (raw.get("pages") or {}).get(str(p.page_no))
                rec = None if txt is None else {"text": txt, "finish_reasons": []}
                figs_raw = (raw.get("figures") or {}).get(str(p.page_no))
                fig_mds = [figure_markdown(f["raw"], vec_txt=native_text_in_box(page, tuple(f["box"]))) for f in figs_raw] if figs_raw is not None else None
                bd = NativeTextLayer.from_page(page).is_born_digital
                crops = [{**postprocess_table_crop(c.get("raw") or "", page, tuple(c["bbox"]), finish_reason=c.get("finish_reason"), born_digital=bd), "raw": c.get("raw")}
                         for c in (page_tr.get(str(p.page_no)) or {}).get("table_crops") or [] if c.get("raw") is not None]
                stats["crops"] += len(crops)
                md, _trace, _figs = assemble_page(page, p, rec, settings=settings, qa=QACollector(), post=post,
                                                      verifier=NativeLayerVerifier, adapt_toc=TextCleaner.adapt_lighton_toc_output,
                                                      figure_mds=fig_mds, crops=crops)
                parts.append(md)
        preds[dj.stem] = "\n\n".join(parts)
        stats["documents"] += 1
    return preds, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="pipeline")
    ap.add_argument("--tag", default="trace_replay")
    ap.add_argument("--check", action="store_true", help="compare seulement aux prédictions du run (reproductibilité)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    preds, stats = rebuild(args.run)
    run_preds = FRB / "runs" / args.run / "predictions"
    changed = {k: md for k, md in preds.items() if (run_preds / f"{k}.md").read_text(encoding="utf-8") != md}
    print(f"{stats['documents']} documents reconstruits ({stats['crops']} tableaux crop) · {len(changed)} prédiction(s) différente(s) du run {args.run}")
    if args.check:
        for k in list(changed)[:5]:
            print("  diff :", k)
        return 0 if not changed else 1

    pages_meta, test_rows = select_pages()
    out = FRB / "runs" / args.tag
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    for f in (out / "predictions").glob("*.md"):
        f.unlink()
    for k, md in changed.items():
        (out / "predictions" / f"{k}.md").write_text(md, encoding="utf-8", newline="\n")
    sel = [pm for pm in pages_meta if page_key(pm) in changed]
    paths = {str(pm["pdf_path"]) for pm in sel}
    res = evaluate_run(args.tag, sel, [r for r in test_rows if str(r["pdf_path"]) in paths], tag="changed", workers=args.workers) if sel else {"records": []}
    new = {r["test_id"]: r for r in res["records"]}
    base = {json.loads(ln)["test_id"]: json.loads(ln) for ln in (FRB / "runs" / args.run / "eval/full/test_results.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()}
    merged = {t: new.get(t, r) for t, r in base.items()}
    acc = defaultdict(lambda: [0, 0, 0])
    g = l = 0
    for t, r in merged.items():
        if r["type"] == "baseline":
            continue
        a, b = bool(base[t]["result"]), bool(r["result"])
        g += b and not a
        l += a and not b
        for c in (r["category"], "ALL"):
            acc[c][0] += a
            acc[c][1] += b
            acc[c][2] += 1
    n = g + l
    p = 1.0 if n == 0 else max(1e-16, 2 * (1 - 0.5 * (1 + erf(((abs(g - l) - 1) / sqrt(n)) / sqrt(2)))))
    lines = [f"# Rejeu des traces GPU {args.run} avec l'assemblage CPU actuel", "",
             f"{len(changed)} page(s) modifiée(s) · contre le run {args.run} : +{g} / −{l} (net {g - l:+d}, McNemar p = {p:.2g})", "",
             f"| Catégorie | {args.run} (GPU) | rejeu |", "|---|---:|---:|"]
    for c in [*CATEGORIES, "ALL"]:
        if c in acc:
            a, b, k = acc[c]
            lines.append(f"| {c} | {100 * a / k:.1f} | **{100 * b / k:.1f}** |")
    report = "\n".join(lines)
    (out / "rapport.md").write_text(report + "\n", encoding="utf-8")
    with (out / "test_results_merged.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for r in merged.values():
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
