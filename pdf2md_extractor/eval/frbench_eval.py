"""Évaluation officielle complète d'un run fr-bench, en multi-processus, avec comparaison aux références.

  python -X utf8 -m pdf2md_extractor.eval.frbench_eval --run lighton_brut_5mp
Options : --pages-file F | --limit N | --category C (même sélection que le run), --workers 10,
          --compare <run> (run de référence à comparer), --label "nom lisible".

Lit `benchmark_fr_bench_pdf2md/runs/<run>/predictions/frbench_<clé>.md` et écrit
`runs/<run>/eval/<tag>/{metrics.json, test_results.jsonl, rapport.md}` au même format que
`evaluate_fr_bench.evaluate_predictions`.
Les tests sont ceux de l'évaluateur officiel (`official_eval.py`), exécutés dans des processus séparés
(l'évaluateur en threads est limité par le GIL : > 10 min pour 721 pages).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
FRB = PROJECT / "benchmark_fr_bench_pdf2md"

# LightOnOCR-3-4B pleine page brut, chiffres publiés par LightOn (mesurés par l'éditeur, pondérés par tests)
OFFICIAL_LIGHTON = {
    "forms": 0.496, "graphics": 0.705, "handwritten": 0.461, "long_table": 0.836,
    "long_table2": 0.717, "multicolumn": 0.836, "tiny_text": 0.883, "ALL": 0.7411,
}
CATEGORIES = ("forms", "graphics", "handwritten", "long_table", "long_table2", "multicolumn", "tiny_text")


def _bench():
    if str(FRB) not in sys.path:
        sys.path.insert(0, str(FRB))
    from evaluate_fr_bench import _bootstrap_ci, load_fr_bench_dataset  # noqa: E402
    from dataset import page_key as _page_key, stratified_sample as _stratified_sample  # noqa: E402

    return _bootstrap_ci, load_fr_bench_dataset, _page_key, _stratified_sample


def _init_eval_worker(frb_dir: str) -> None:
    if frb_dir not in sys.path:
        sys.path.insert(0, frb_dir)


def _eval_page_worker(item: tuple[list[dict], str]) -> list[dict]:
    """Exécuté dans un processus séparé : l'évaluateur officiel est lié au CPU (GIL en threads)."""
    from official_eval import BaselineTest, load_single_test  # noqa: E402

    rows, md_text = item
    return _run_tests_for_page(rows, md_text, BaselineTest, load_single_test)


def _run_tests_for_page(rows: list[dict], md_text: str, BaselineTest, load_single_test) -> list[dict]:
    out: list[dict] = []
    seen_baseline = False
    for row in rows:
        tests = [load_single_test(row)]
        if not seen_baseline:
            stem = Path(row["pdf_path"]).stem
            tests.append(BaselineTest(pdf=row["pdf_path"], page=row["page"], id=f"{stem}-baseline", type="baseline", category="baseline"))
            seen_baseline = True
        for t in tests:
            if t is None:
                continue
            passed, expl, score = t.run(md_text)
            out.append({
                "test_id": t.id, "pdf_path": row["pdf_path"], "folder_group": row.get("folder_group", ""),
                "type": t.type, "category": t.category or "", "result": bool(passed),
                "explanation": str(expl or ""), "best_match_score": float(score or 0.0), "document_processed": True,
            })
    return out


def select_pages(*, limit: int = 0, pages_file: str = "", category: str = "") -> tuple[list[dict], list[dict]]:
    """Sélection des pages (--category, --pages-file, --limit stratifié)."""
    _, load_ds, _, strat = _bench()
    pages_meta, test_rows = load_ds(FRB / "data", filter_category=category or None)
    if pages_file:
        wanted = {
            ln.strip().removesuffix(".pdf")
            for ln in Path(pages_file).read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        }
        pages_meta = [p for p in pages_meta if p["pdf_stem"] in wanted or str(p["pdf_name"]).removesuffix(".pdf") in wanted]
        if not pages_meta:
            raise SystemExit(f"--pages-file : aucune page reconnue parmi {len(wanted)} entrée(s).")
    if limit and limit < len(pages_meta):
        pages_meta = strat(pages_meta, limit)
    keep = {str(p["pdf_path"]) for p in pages_meta}
    test_rows = [r for r in test_rows if str(r["pdf_path"]) in keep]
    return pages_meta, test_rows


def eval_tag_for(*, n_pages: int, total: int, limit: int = 0, pages_file: str = "", category: str = "") -> str:
    if pages_file:
        return f"pages-{Path(pages_file).stem}-{n_pages}"
    if limit and n_pages < total:
        return f"sample-{n_pages}"
    if category:
        return f"cat-{category}"
    return "full"


def page_key(pm: dict) -> str:
    return _bench()[2](pm["rel_dir"], pm["pdf_name"])


def evaluate_run(
    run: str,
    pages_meta: list[dict],
    test_rows: list[dict],
    *,
    tag: str,
    workers: int = 8,
    label: str = "",
    total_time_s: float | None = None,
) -> dict:
    _bootstrap_ci, _, _page_key, _ = _bench()
    run_dir = FRB / "runs" / run
    preds_dir = run_dir / "predictions"
    out_dir = run_dir / "eval" / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    rows_by_pdf: dict[str, list[dict]] = defaultdict(list)
    for r in test_rows:
        rows_by_pdf[str(r["pdf_path"])].append(r)

    items, missing_records = [], []
    for pm in pages_meta:
        rows = rows_by_pdf.get(str(pm["pdf_path"]), [])
        md_path = preds_dir / f"{_page_key(pm['rel_dir'], pm['pdf_name'])}.md"
        if md_path.is_file():
            items.append((rows, md_path.read_text(encoding="utf-8")))
            continue
        for row in rows:  # même convention que l'évaluateur officiel : prédiction absente = échec
            missing_records.append({
                "test_id": row["id"], "pdf_path": row["pdf_path"], "folder_group": row.get("folder_group", ""),
                "type": row.get("type", ""), "category": row.get("category", ""), "result": False,
                "explanation": "Prédiction Markdown absente", "best_match_score": 0.0, "document_processed": False,
            })
        if rows:
            stem = Path(rows[0]["pdf_path"]).stem
            missing_records.append({
                "test_id": f"{stem}-baseline", "pdf_path": rows[0]["pdf_path"], "folder_group": rows[0].get("folder_group", ""),
                "type": "baseline", "category": "baseline", "result": False,
                "explanation": "Prédiction Markdown absente", "best_match_score": 0.0, "document_processed": False,
            })

    records: list[dict] = []
    with ProcessPoolExecutor(max_workers=max(1, workers), initializer=_init_eval_worker, initargs=(str(FRB),)) as pool:
        for recs in pool.map(_eval_page_worker, items, chunksize=4):
            records.extend(recs)
    records.extend(missing_records)

    by_cat: dict[str, list[float]] = defaultdict(list)
    by_type: dict[str, list[float]] = defaultdict(list)
    non_base: list[float] = []
    for r in records:
        v = 1.0 if r["result"] else 0.0
        by_cat[r["category"]].append(v)
        by_type[r["type"]].append(v)
        if r["type"] != "baseline":
            non_base.append(v)
    mean, margin = _bootstrap_ci(non_base) if non_base else (0.0, 0.0)
    n_pred = len(items)
    metrics = {
        "model": label or run,
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "num_pages": len(pages_meta),
        "num_doc_processed": n_pred,
        "num_tests_non_baseline": len(non_base),
        "num_tests_total": len(records),
        "avg_result": mean,
        "avg_margin_2std": margin,
        "total_time_s": total_time_s,
        "avg_time_per_page_s": (total_time_s / n_pred) if (total_time_s and n_pred) else None,
        "by_category": {k: {"mean": sum(v) / len(v), "n": len(v)} for k, v in sorted(by_cat.items())},
        "by_type": {k: {"mean": sum(v) / len(v), "n": len(v)} for k, v in sorted(by_type.items())},
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / "test_results.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"metrics": metrics, "records": records, "out_dir": out_dir}


def _load_results(run_or_path: str) -> dict[str, dict]:
    if not run_or_path:
        return {}
    p = Path(run_or_path)
    if not p.is_file():
        p = FRB / "runs" / run_or_path / "eval" / "full" / "test_results.jsonl"
    if not p.is_file():
        return {}
    return {json.loads(ln)["test_id"]: json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()}


def comparison_table(records: list[dict], *, ref: str = "", ref_label: str = "référence", full_set: bool = True) -> str:
    """Tableau par catégorie : run évalué, référence (mêmes tests), LightOn officiel (si jeu complet)."""
    ref_res = _load_results(ref)
    cats = defaultdict(lambda: [0, 0, 0, 0])  # [ok_new, n_new, ok_ref, n_ref] sur les mêmes tests
    for r in records:
        if r["type"] == "baseline":
            continue
        for c in (r["category"], "ALL"):
            cats[c][0] += 1 if r["result"] else 0
            cats[c][1] += 1
            rr = ref_res.get(r["test_id"])
            if rr is not None:
                cats[c][2] += 1 if rr["result"] else 0
                cats[c][3] += 1
    head = f"| Catégorie | Tests | Ce run | {ref_label} (mêmes tests) | Écart (tests) |" + (" LightOn officiel |" if full_set else "")
    sep = "|---|---:|---:|---:|---:|" + ("---:|" if full_set else "")
    lines = [head, sep]
    for c in list(CATEGORIES) + ["ALL"]:
        if c not in cats:
            continue
        ok, n, okr, nr = cats[c]
        new = 100.0 * ok / max(1, n)
        refs = f"{100.0 * okr / nr:.1f}" if nr else "—"
        delta = f"{ok - okr:+d}" if nr == n else "—"
        off = f" {100 * OFFICIAL_LIGHTON[c]:.1f} |" if (full_set and c in OFFICIAL_LIGHTON) else (" — |" if full_set else "")
        name = f"**{c}**" if c == "ALL" else c
        lines.append(f"| {name} | {n} | {new:.1f} | {refs} | {delta} |{off}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="nom du dossier dans benchmark_fr_bench_pdf2md/runs")
    ap.add_argument("--pages-file", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--category", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--label", default="")
    ap.add_argument("--time-s", type=float, default=None, help="temps GPU total (pour s/page)")
    ap.add_argument("--compare", default="", help="run (ou test_results.jsonl) de référence, facultatif")
    ap.add_argument("--compare-label", default="référence")
    args = ap.parse_args(argv)

    pages_meta, test_rows = select_pages(limit=args.limit, pages_file=args.pages_file, category=args.category)
    total = len(select_pages()[0]) if (args.limit or args.pages_file or args.category) else len(pages_meta)
    tag = eval_tag_for(n_pages=len(pages_meta), total=total, limit=args.limit, pages_file=args.pages_file, category=args.category)
    res = evaluate_run(args.run, pages_meta, test_rows, tag=tag, workers=args.workers, label=args.label, total_time_s=args.time_s)
    m = res["metrics"]
    full = tag == "full"
    table = comparison_table(res["records"], ref=args.compare, ref_label=args.compare_label, full_set=full)
    report = [
        f"# fr-bench-pdf2md — `{m['model']}`",
        "",
        f"- Pages prédites : {m['num_doc_processed']}/{m['num_pages']} · tests : {m['num_tests_non_baseline']}",
        f"- **Score : {100 * m['avg_result']:.2f} %** (± {100 * m['avg_margin_2std']:.2f})"
        + (f" · {m['avg_time_per_page_s']:.2f} s/page GPU" if m.get("avg_time_per_page_s") else ""),
        f"- Baseline (sortie non vide, sans boucle) : {100 * m['by_category'].get('baseline', {}).get('mean', 0):.1f} %",
        "",
        table,
        "",
        "LightOn officiel : chiffres de l'éditeur, avec sa propre normalisation ; la comparaison n'a de sens que sur le jeu complet.",
    ]
    (res["out_dir"] / "rapport.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"\nRésultats : {res['out_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
