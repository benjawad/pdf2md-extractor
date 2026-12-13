"""CLI locale (CPU) de pdf2md_extractor.

  python -X utf8 -m pdf2md_extractor plan <pdf> [--json out.json]
      Plan de lecture page par page (pleine page / tuiles / sommaire, DPI effectifs, figures, tableaux), sans GPU.

  python -X utf8 -m pdf2md_extractor postprocess <pdf> --pages-json <sortie format pages> --out <nouveau.json>
      Applique le post-traitement guidé par la couche native à une extraction existante (format « pages » :
      {"pages": [{"page": 1, "text": "..."}]}, ex. rag_extracted_lighton_brut/*.json).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path


def _cmd_plan(args) -> int:
    from pdf2md_extractor.planning import plan_document
    from pdf2md_extractor.routing import PageRouter

    router = PageRouter(target_glyph_px=args.target_glyph_px, max_pixels=args.max_pixels)
    plans = plan_document(Path(args.pdf).read_bytes(), router, domain=args.domain)
    counts: dict[str, int] = {}
    for p in plans:
        counts[p.strategy] = counts.get(p.strategy, 0) + 1
        tiles = p.tiles
        dpi = f"{tiles.effective_dpi:.0f} DPI, {len(tiles.tiles)} tuile(s) {tiles.mode}" if tiles else "-"
        fig = f", {len(p.figure_regions)} fig. -> modèle à consignes" if p.figure_model else ""
        tab = f", {len(p.table_regions)} tableau(x) contrôlé(s)" if p.table_check == "native_grid" else ""
        print(f"p.{p.page_no:>3} {p.strategy:<10} {dpi}{fig}{tab}")
    print("Répartition :", counts)
    if args.json:
        Path(args.json).write_text(json.dumps([asdict(p) for p in plans], ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


def _cmd_postprocess(args) -> int:
    import pymupdf

    from pdf2md_extractor.postprocess import TextLayerPostprocessor

    data = json.loads(Path(args.pages_json).read_text(encoding="utf-8"))
    post = TextLayerPostprocessor()
    changed = 0
    with pymupdf.open(args.pdf) as doc:
        for pg in data.get("pages", []):
            md, rep = post.process_page(pg.get("text", ""), doc[int(pg["page"]) - 1])
            if md != pg.get("text"):
                changed += 1
            pg["text"] = md
            pg.setdefault("postprocess", asdict(rep))
    data["postprocess"] = "pdf2md_extractor.postprocess (couche texte native)"
    Path(args.out).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{changed}/{len(data.get('pages', []))} page(s) modifiée(s) -> {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pdf2md_extractor", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("pdf")
    p.add_argument("--json")
    p.add_argument("--target-glyph-px", type=float, default=22.0)
    p.add_argument("--max-pixels", type=int, default=5_000_000)
    p.add_argument("--domain", default="cnd")
    p.set_defaults(func=_cmd_plan)
    q = sub.add_parser("postprocess")
    q.add_argument("pdf")
    q.add_argument("--pages-json", required=True)
    q.add_argument("--out", required=True)
    q.set_defaults(func=_cmd_postprocess)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
