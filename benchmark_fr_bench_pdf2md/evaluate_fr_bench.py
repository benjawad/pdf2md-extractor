"""Évaluateur officiel local `fr-bench-pdf2md` (zéro Docker, scoring 100 % conforme à `ld-lab-pulsia/benchpdf2md`)."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np

from official_eval import BaselineTest, load_single_test

# Leaderboard de référence issu du README officiel de `ld-lab-pulsia/benchpdf2md`
OFFICIAL_LEADERBOARD: list[dict[str, Any]] = [
    {"model": "gemini-3-pro-preview", "baseline": 0.965, "forms": 0.725, "graphics": 0.773, "handwritten": 0.600, "long_table": 0.813, "multicolumn": 0.867, "tiny_text": 0.831, "all": 0.786, "s_per_page": None},
    {"model": "gemini-3-flash-preview", "baseline": 0.964, "forms": 0.684, "graphics": 0.734, "handwritten": 0.582, "long_table": 0.828, "multicolumn": 0.867, "tiny_text": 0.804, "all": 0.755, "s_per_page": None},
    {"model": "datalab-to/chandra", "baseline": 0.996, "forms": 0.375, "graphics": 0.748, "handwritten": 0.212, "long_table": 0.722, "multicolumn": 0.794, "tiny_text": 0.765, "all": 0.664, "s_per_page": 4.290},
    {"model": "gpt-5.2", "baseline": 0.998, "forms": 0.481, "graphics": 0.802, "handwritten": 0.206, "long_table": 0.732, "multicolumn": 0.739, "tiny_text": 0.535, "all": 0.602, "s_per_page": None},
    {"model": "gpt-5-mini", "baseline": 1.000, "forms": 0.416, "graphics": 0.816, "handwritten": 0.182, "long_table": 0.660, "multicolumn": 0.770, "tiny_text": 0.506, "all": 0.574, "s_per_page": None},
    {"model": "rednote-hilab/dots.ocr", "baseline": 0.988, "forms": 0.351, "graphics": 0.269, "handwritten": 0.079, "long_table": 0.628, "multicolumn": 0.782, "tiny_text": 0.765, "all": 0.547, "s_per_page": 2.432},
    {"model": "lightonai/LightOnOCR-2-1B", "baseline": 0.990, "forms": 0.357, "graphics": 0.326, "handwritten": 0.127, "long_table": 0.640, "multicolumn": 0.806, "tiny_text": 0.671, "all": 0.542, "s_per_page": 1.207},
    {"model": "allenai/olmOCR-2-7B-1025-FP8", "baseline": 0.999, "forms": 0.392, "graphics": 0.357, "handwritten": 0.127, "long_table": 0.614, "multicolumn": 0.764, "tiny_text": 0.438, "all": 0.461, "s_per_page": 1.107},
    {"model": "mistral-ocr-latest", "baseline": 0.993, "forms": 0.388, "graphics": 0.286, "handwritten": 0.170, "long_table": 0.444, "multicolumn": 0.733, "tiny_text": 0.600, "all": 0.459, "s_per_page": None},
    {"model": "tencent/HunyuanOCR", "baseline": 0.978, "forms": 0.251, "graphics": 0.278, "handwritten": 0.036, "long_table": 0.372, "multicolumn": 0.727, "tiny_text": 0.671, "all": 0.419, "s_per_page": 4.467},
    {"model": "PaddleOCR-VL-1.5", "baseline": 0.961, "forms": 0.206, "graphics": 0.278, "handwritten": 0.012, "long_table": 0.125, "multicolumn": 0.673, "tiny_text": 0.714, "all": 0.381, "s_per_page": 4.056},
    {"model": "deepseek-ai/DeepSeek-OCR", "baseline": 1.000, "forms": 0.124, "graphics": 0.368, "handwritten": 0.012, "long_table": 0.382, "multicolumn": 0.630, "tiny_text": 0.506, "all": 0.377, "s_per_page": 0.893},
    {"model": "opendatalab/MinerU2.5-2509-1.2B", "baseline": 0.795, "forms": 0.100, "graphics": 0.246, "handwritten": 0.000, "long_table": 0.093, "multicolumn": 0.236, "tiny_text": 0.405, "all": 0.222, "s_per_page": 0.898},
    {"model": "docling", "baseline": 0.999, "forms": 0.031, "graphics": 0.119, "handwritten": 0.000, "long_table": 0.195, "multicolumn": 0.055, "tiny_text": 0.138, "all": 0.119, "s_per_page": 3.359},
]


def load_fr_bench_dataset(
    base_folder: Path,
    *,
    filter_category: str | None = None,
    filter_type: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Charge les pages et tests de `pulsia/fr-bench-pdf2md` (logique exacte de `create_dataset.py`).
    Retourne `(pages_meta, test_rows)`.
    """
    base = Path(base_folder)
    pages_meta: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []

    for subdir in sorted(base.rglob("*")):
        if not subdir.is_dir():
            continue
        jsonl_files = sorted(subdir.glob("*.jsonl"))
        if not jsonl_files:
            continue
        metadata_path = subdir / "metadata.json"
        pdf_files = sorted(subdir.glob("*.pdf"))
        if not metadata_path.is_file() or len(pdf_files) != 1:
            continue

        pdf_path = pdf_files[0]
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        rel_dir = subdir.relative_to(base).as_posix()
        folder_group = subdir.parent.name

        page_tests: list[dict[str, Any]] = []
        for jf in jsonl_files:
            for line in jf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                t = json.loads(line)
                if filter_category and t.get("category") != filter_category:
                    continue
                if filter_type and t.get("type") != filter_type:
                    continue
                row = {
                    "pdf_name": metadata["pdf"],
                    "page": metadata["page"],
                    "doc_type": metadata.get("doc_type"),
                    "original_doc_path": metadata.get("original_doc_path"),
                    "pdf_path": str(pdf_path),
                    "rel_dir": rel_dir,
                    "folder_group": folder_group,
                    **t,
                }
                page_tests.append(row)

        if not page_tests:
            continue

        cats = sorted({str(r.get("category") or folder_group) for r in page_tests})
        pages_meta.append(
            {
                "pdf_path": pdf_path,
                "pdf_stem": pdf_path.stem,
                "pdf_name": metadata["pdf"],
                "page": metadata["page"],
                "rel_dir": rel_dir,
                "folder_group": folder_group,
                "categories": cats,
                "primary_category": cats[0],
                "num_tests": len(page_tests),
            }
        )
        test_rows.extend(page_tests)

    return pages_meta, test_rows


def _bootstrap_ci(values: list[float], n_bootstrap: int = 1000, seed: int = 42) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0
    mean = float(np.mean(arr))
    rng = np.random.default_rng(seed)
    samples = rng.choice(arr, size=(n_bootstrap, arr.size), replace=True)
    std = float(np.std(np.mean(samples, axis=1)))
    return mean, 2.0 * std


def evaluate_predictions(
    test_rows: list[dict[str, Any]],
    predictions_by_pdf: dict[str, Path],
    output_dir: Path,
    *,
    model_label: str = "pdf2md-extractor",
    report_filename: str = "resultats_fr_bench.md",
    total_time_s: float | None = None,
    num_workers: int = 8,
) -> tuple[Path, dict[str, Any]]:
    """
    Exécute l'évaluateur officiel `fr-bench-pdf2md` sur les prédictions Markdown générées
    et écrit `metrics.json`, `test_results.jsonl` et `resultats_fr_bench.md`.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    md_cache: dict[str, str | None] = {}
    for pdf_path_str, md_path in predictions_by_pdf.items():
        md_cache[pdf_path_str] = md_path.read_text(encoding="utf-8") if md_path.is_file() else None

    def _eval_row(row: dict[str, Any]) -> list[dict[str, Any]]:
        pdf_key = row["pdf_path"]
        md_text = md_cache.get(pdf_key)
        pdf_stem = Path(pdf_key).stem
        if md_text is None:
            return [
                {
                    "test_id": row["id"],
                    "pdf_path": pdf_key,
                    "folder_group": row.get("folder_group", ""),
                    "type": row.get("type", ""),
                    "category": row.get("category", ""),
                    "result": False,
                    "explanation": f"Prédiction Markdown absente pour {pdf_stem}",
                    "best_match_score": 0.0,
                    "document_processed": False,
                },
                {
                    "test_id": f"{pdf_stem}-baseline",
                    "pdf_path": pdf_key,
                    "folder_group": row.get("folder_group", ""),
                    "type": "baseline",
                    "category": "baseline",
                    "result": False,
                    "explanation": f"Prédiction Markdown absente pour {pdf_stem}",
                    "best_match_score": 0.0,
                    "document_processed": False,
                },
            ]

        test_obj = load_single_test(row)
        baseline_obj = BaselineTest(
            pdf=row["pdf_path"],
            page=row["page"],
            id=f"{pdf_stem}-baseline",
            type="baseline",
            category="baseline",
        )
        out_items: list[dict[str, Any]] = []
        for t in (test_obj, baseline_obj):
            if t is None:
                continue
            passed, explanation, best_match_score = t.run(md_text)
            out_items.append(
                {
                    "test_id": t.id,
                    "pdf_path": pdf_key,
                    "folder_group": row.get("folder_group", ""),
                    "type": t.type,
                    "category": t.category or "",
                    "result": bool(passed),
                    "explanation": str(explanation or ""),
                    "best_match_score": float(best_match_score) if best_match_score is not None else 0.0,
                    "document_processed": True,
                }
            )
        return out_items

    all_records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, num_workers)) as pool:
        for pair in pool.map(_eval_row, test_rows):
            all_records.extend(pair)

    by_category: dict[str, list[float]] = defaultdict(list)
    by_type: dict[str, list[float]] = defaultdict(list)
    non_baseline: list[float] = []
    failures_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in all_records:
        val = 1.0 if rec["result"] else 0.0
        by_category[rec["category"]].append(val)
        by_type[rec["type"]].append(val)
        if rec["type"] != "baseline":
            non_baseline.append(val)
            if not rec["result"]:
                failures_by_cat[rec["category"]].append(rec)

    cat_stats = {cat: _bootstrap_ci(vals) for cat, vals in sorted(by_category.items())}
    type_stats = {typ: _bootstrap_ci(vals) for typ, vals in sorted(by_type.items())}
    overall_mean, overall_margin = _bootstrap_ci(non_baseline)

    unique_pdfs = sorted({r["pdf_path"] for r in test_rows})
    processed_pdfs = sum(1 for p in unique_pdfs if md_cache.get(p) is not None)
    s_per_page = (total_time_s / processed_pdfs) if (total_time_s is not None and processed_pdfs > 0) else None

    metrics: dict[str, Any] = {
        "model": model_label,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "num_pages": len(unique_pdfs),
        "num_doc_processed": processed_pdfs,
        "num_tests_non_baseline": len(non_baseline),
        "num_tests_total": len(all_records),
        "avg_result": overall_mean,
        "avg_margin_2std": overall_margin,
        "total_time_s": total_time_s,
        "avg_time_per_page_s": s_per_page,
        "by_category": {
            k: {"mean": m, "margin_2std": ci, "n": len(by_category[k])}
            for k, (m, ci) in cat_stats.items()
        },
        "by_type": {
            k: {"mean": m, "margin_2std": ci, "n": len(by_type[k])}
            for k, (m, ci) in type_stats.items()
        },
    }

    (output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output_dir / "test_results.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for rec in all_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Rapport Markdown lisible avec comparaison directe au leaderboard officiel
    md_lines = [
        f"# Résultats `fr-bench-pdf2md` — `{model_label}`",
        "",
        f"- **Pages évaluées** : {processed_pdfs}/{len(unique_pdfs)}",
        f"- **Tests unitaires (hors baseline)** : {len(non_baseline)}",
        f"- **Score global (`All categories`)** : **{overall_mean * 100:.2f} %** (± {overall_margin * 100:.2f} %)",
    ]
    if total_time_s is not None and s_per_page is not None:
        md_lines.append(f"- **Temps Modal total** : {total_time_s:.1f} s (**{s_per_page:.2f} s/page**)")

    md_lines += [
        "",
        "## Scores par catégorie officielle",
        "",
        "| Catégorie | Score | IC 95 % (±2σ) | Tests |",
        "|---|---:|---:|---:|",
    ]
    for cat in ("baseline", "forms", "graphics", "handwritten", "long_table", "multicolumn", "tiny_text"):
        if cat in cat_stats:
            m, ci = cat_stats[cat]
            md_lines.append(f"| `{cat}` | **{m * 100:.1f} %** (`{m:.3f}`) | ± {ci * 100:.1f} % | {len(by_category[cat])} |")
    for cat, (m, ci) in cat_stats.items():
        if cat not in {"baseline", "forms", "graphics", "handwritten", "long_table", "multicolumn", "tiny_text"}:
            md_lines.append(f"| `{cat}` | **{m * 100:.1f} %** (`{m:.3f}`) | ± {ci * 100:.1f} % | {len(by_category[cat])} |")

    md_lines += [
        "",
        "## Scores par type de test unitaire",
        "",
        "| Type | Score | IC 95 % (±2σ) | Tests |",
        "|---|---:|---:|---:|",
    ]
    for typ, (m, ci) in type_stats.items():
        md_lines.append(f"| `{typ}` | **{m * 100:.1f} %** (`{m:.3f}`) | ± {ci * 100:.1f} % | {len(by_type[typ])} |")

    # Tableau comparatif vs leaderboard officiel
    n_eval_tests = sum(len(v) for k, v in by_category.items() if k != "baseline")
    md_lines += [
        "",
        "## Positionnement face au leaderboard officiel (`pulsia/fr-bench-pdf2md`)",
        "",
    ]
    if n_eval_tests < 2318:
        md_lines += [
            f"> ⚠️ **Sous-échantillon ({n_eval_tests}/2318 tests)** : la répartition par catégorie diffère du benchmark "
            "complet. Ce tableau n'est **pas** un classement valide ; comparer uniquement à d'autres runs évalués "
            "sur exactement les mêmes tests.",
            "",
        ]
    md_lines += [
        "| Modèle | baseline | forms | graphics | handwritten | long_table | multicolumn | tiny_text | **All** | s/page |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    long_table_combined_vals = by_category.get("long_table", []) + by_category.get("long_table2", [])
    long_table_combined_mean = _bootstrap_ci(long_table_combined_vals)[0] if long_table_combined_vals else 0.0
    our_row = {
        "model": f"**{model_label}**",
        "baseline": cat_stats.get("baseline", (0.0, 0.0))[0],
        "forms": cat_stats.get("forms", (0.0, 0.0))[0],
        "graphics": cat_stats.get("graphics", (0.0, 0.0))[0],
        "handwritten": cat_stats.get("handwritten", (0.0, 0.0))[0],
        "long_table": long_table_combined_mean,
        "multicolumn": cat_stats.get("multicolumn", (0.0, 0.0))[0],
        "tiny_text": cat_stats.get("tiny_text", (0.0, 0.0))[0],
        "all": overall_mean,
        "s_per_page": s_per_page,
    }
    combined = sorted([*OFFICIAL_LEADERBOARD, our_row], key=lambda r: r["all"], reverse=True)
    for r in combined:
        sp = f"{r['s_per_page']:.2f}" if r["s_per_page"] is not None else "—"
        md_lines.append(
            f"| {r['model']} | {r['baseline']:.3f} | {r['forms']:.3f} | {r['graphics']:.3f} | "
            f"{r['handwritten']:.3f} | {r['long_table']:.3f} | {r['multicolumn']:.3f} | "
            f"{r['tiny_text']:.3f} | **{r['all']:.3f}** | {sp} |"
        )

    # Top échecs par catégorie (pour diagnostic chirurgical)
    md_lines += ["", "## Aperçu des échecs par catégorie (5 premiers par catégorie)", ""]
    for cat in sorted(failures_by_cat):
        fails = failures_by_cat[cat]
        md_lines.append(f"### `{cat}` ({len(fails)} échec(s))")
        for f in fails[:5]:
            expl = f["explanation"].replace("\n", " ")[:180]
            md_lines.append(f"- `{Path(f['pdf_path']).name}` (`{f['type']}`, id=`{f['test_id']}`) : {expl}")
        md_lines.append("")

    report_path = output_dir / report_filename
    report_path.write_text("\n".join(md_lines).rstrip() + "\n", encoding="utf-8", newline="\n")
    return report_path, metrics
