"""fr-bench-pdf2md on Modal: LightOnOCR-3-4B alone (reference setting) or the full pipeline.

Step 1, check without a GPU what will be sent:
  python -X utf8 -m pdf2md_extractor.eval.frbench_gpu --mode pipeline --dry-run
Step 2, run on GPU (L40S), then the official evaluation runs locally:
  modal run pdf2md_extractor/eval/frbench_gpu.py::frbench --mode lighton
  modal run pdf2md_extractor/eval/frbench_gpu.py::frbench --mode pipeline

Modes:
- `lighton`  : LightOnOCR-3-4B alone, full page, rendered at 400 DPI then capped at 5 MP, transcription mode,
               temperature 0, 8,192 tokens, no post-processing. Reference to compare with LightOn's published 74.1 %.
- `pipeline` : the full pipeline (`pipeline.py`): page plan (full page / tiles / table of contents), band re-read of
               truncated or looping pages, Docling dual regime (CPU) with tables re-read on crops, then the
               post-processing steps (table arbitration, figures, pipe tables, standards, equations).

Options: --run-tag, --limit N (stratified sample), --pages-file F, --category C, --batch-size 32 (pages per GPU
call), --parallel 4 (concurrent calls = L40S containers), --no-evaluate, --force, --workers 8.
Outputs: benchmark_fr_bench_pdf2md/runs/<run_tag>/{predictions, documents, eval/<tag>}. Pages already predicted
are skipped when the command is run again.
"""
import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from pdf2md_extractor import __version__  # noqa: E402
from pdf2md_extractor.eval.frbench_eval import FRB, eval_tag_for, page_key, select_pages  # noqa: E402
from pdf2md_extractor.figure_pass import has_placeholders, run_figure_pass  # noqa: E402

LIGHTON_ID = "lightonai/LightOnOCR-3-4B"
DEFAULT_TAGS = {"lighton": "lighton_5mp", "pipeline": "pipeline"}


def lighton_plan(page_w: float, page_h: float, *, dpi: int = 400, max_pixels: int = 5_000_000) -> dict:
    """Plan « LightOn seul » : une image pleine page au réglage de référence de l'éditeur."""
    return {
        "page_no": 1, "strategy": "fullpage", "render": "lanczos400", "render_dpi": dpi, "max_pixels": max_pixels,
        "born_digital": False, "tiles": {"mode": "single", "scale_px_per_pt": dpi / 72, "tiles": [{"x0": 0, "y0": 0, "x1": page_w, "y1": page_h}]},
    }


def prepare(mode: str, *, limit: int = 0, pages_file: str = "", category: str = "", run_tag: str = "",
            force: bool = False, target_glyph_px: float = 22.0, max_pixels: int = 5_000_000,
            native_table_check: bool = False) -> dict:
    """Sélection des pages, plans et lots (CPU, sans Modal)."""
    import pymupdf

    from pdf2md_extractor.planning import plan_document
    from pdf2md_extractor.routing import PageRouter

    if mode not in DEFAULT_TAGS:
        raise SystemExit(f"--mode doit valoir {sorted(DEFAULT_TAGS)}")
    pages_meta, test_rows = select_pages(limit=limit, pages_file=pages_file, category=category)
    total = len(select_pages()[0]) if (limit or pages_file or category) else len(pages_meta)
    tag = run_tag or DEFAULT_TAGS[mode]
    run_dir = FRB / "runs" / tag
    preds_dir = run_dir / "predictions"
    router = PageRouter(target_glyph_px=target_glyph_px, max_pixels=max_pixels, native_table_check=native_table_check)

    todo, plans, strategies, tiles_hist = [], {}, Counter(), Counter()
    stale = 0
    for pm in pages_meta:
        key = page_key(pm)
        done = not force and (preds_dir / f"{key}.md").is_file()
        if done and mode == "lighton":
            continue  # plan fixe : une page déjà lue n'a jamais à être refaite
        raw = Path(pm["pdf_path"]).read_bytes()
        if mode == "lighton":
            with pymupdf.open(stream=raw, filetype="pdf") as d:
                plan_dicts = [lighton_plan(d[0].rect.width, d[0].rect.height, max_pixels=max_pixels)]
            page_plans = None
        else:
            page_plans = plan_document(raw, router, domain="generic")
            plan_dicts = []
            for p in page_plans:
                dct = asdict(p)
                dct["born_digital"] = p.postprocess
                plan_dicts.append(dct)
            if done:
                doc_json = run_dir / "documents" / f"{key}.json"
                if not _plan_changed(doc_json, plan_dicts):
                    continue
                stale += 1  # plan modifié (tuilage) ou tableau remplacé par la grille native : à relire
        for dct in plan_dicts:
            strategies[dct["strategy"]] += 1
            tiles_hist[len((dct.get("tiles") or {}).get("tiles") or [])] += 1
        plans[key] = {"pm": pm, "raw": raw, "plan_dicts": plan_dicts, "page_plans": page_plans}
        todo.append(key)
    return {
        "mode": mode, "tag": tag, "run_dir": run_dir, "pages_meta": pages_meta, "test_rows": test_rows,
        "eval_tag": eval_tag_for(n_pages=len(pages_meta), total=total, limit=limit, pages_file=pages_file, category=category),
        "todo": todo, "plans": plans, "strategies": strategies, "tiles_hist": tiles_hist, "stale": stale,
        "settings": {"mode": mode, "target_glyph_px": target_glyph_px, "max_pixels": max_pixels, "render": "lanczos400" if mode == "lighton" else "plan",
                     "native_table_check": native_table_check, **({"pipeline": _pipeline_settings().as_dict()} if mode == "pipeline" else {})},
        "pipeline_settings": _pipeline_settings() if mode == "pipeline" else None,
    }


def _pipeline_settings():
    """Réglages mesurés par rejeu ; la structure (DocumentRecord) n'entre pas dans le score fr-bench."""
    from pdf2md_extractor.pipeline import PipelineSettings

    return PipelineSettings(structure=False)


def _plan_signature(plan_dicts: list[dict]) -> list:
    """Ce qui détermine les images envoyées au GPU : stratégie et tuiles (arrondies au 1/100 de point)."""
    sig = []
    for p in plan_dicts:
        tiles = (p.get("tiles") or {}).get("tiles") or []
        sig.append([p.get("strategy"), [[round(float(t[c]), 2) for c in ("x0", "y0", "x1", "y1")] for t in tiles]])
    return sig


def _plan_changed(doc_json: Path, plan_dicts: list[dict]) -> bool:
    """
    True si la page doit être relue : lue avec un autre plan que celui calculé aujourd'hui (ou sans trace du
    plan), ou dont un tableau a été remplacé par la grille native alors que ce contrôle est désormais coupé
    (seule une relecture restitue alors la sortie GPU d'origine).
    """
    try:
        tr = json.loads(doc_json.read_text(encoding="utf-8")).get("trace", {})
    except Exception:
        return True
    old = tr.get("plans")
    if not old:
        return True
    if _plan_signature(old) != _plan_signature(plan_dicts):
        return True
    replaced = any(t.get("use") == "native" for t in ((tr.get("last_page_trace") or {}).get("tables") or []))
    return replaced and all(p.get("table_check") != "native_grid" for p in plan_dicts)


def _needs_gpu(plan: dict) -> bool:
    return plan["strategy"] in ("fullpage", "tiled") or (plan["strategy"] == "toc_path" and not plan.get("born_digital", True))


def _run_batches(reader, payloads: dict[str, tuple[bytes, list[dict]]], *, batch_size: int, parallel: int, log=print) -> dict[str, list[dict]]:
    """Appels `read_many` par lots, au plus `parallel` en vol (= nombre de conteneurs GPU simultanés)."""
    keys = list(payloads)
    batches = [keys[i:i + batch_size] for i in range(0, len(keys), batch_size)]
    results: dict[str, list[dict]] = {}
    inflight: list[tuple[list[str], object]] = []
    done = 0

    def _collect(bkeys, fut):
        nonlocal done
        try:
            outs = fut.get()
        except Exception as exc:  # lot perdu : ses pages seront reprises au prochain lancement
            log(f"[GPU][ERREUR] lot de {len(bkeys)} page(s) : {type(exc).__name__}: {exc}")
            return
        for k, out in zip(bkeys, outs):
            results[k] = out
        done += len(bkeys)
        log(f"[GPU] {done}/{len(keys)} pages lues")

    for b in batches:
        inflight.append((b, reader.read_many.spawn([payloads[k] for k in b])))
        if len(inflight) >= max(1, parallel):
            _collect(*inflight.pop(0))
    for b, fut in inflight:
        _collect(b, fut)
    return results


def run(prep: dict, reader, *, batch_size: int = 32, parallel: int = 4, log=print, docling=None) -> tuple[float, int]:
    """Lecture GPU puis assemblage et écriture des prédictions. Retourne (temps mur GPU en s, pages à reprendre)."""
    import pymupdf

    from pdf2md_extractor.planning import looks_like_toc_without_folios
    from pdf2md_extractor.postprocess import TextLayerPostprocessor
    from pdf2md_extractor.qa import QACollector

    preds_dir = prep["run_dir"] / "predictions"
    docs_dir = prep["run_dir"] / "documents"
    preds_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)
    plans = prep["plans"]

    payloads = {}
    for k, item in plans.items():
        gpu_plans = [p for p in item["plan_dicts"] if _needs_gpu(p)]
        if gpu_plans:
            payloads[k] = (item["raw"], gpu_plans)
    t0 = time.perf_counter()
    outs = _run_batches(reader, payloads, batch_size=batch_size, parallel=parallel, log=log)

    # Sommaires scannés lus sans folios -> relecture en mode grounding
    if prep["mode"] == "pipeline":
        redo = {}
        for k, pages in outs.items():
            for r in pages:
                pd = plans[k]["plan_dicts"][r["page_no"] - 1]
                if not pd.get("born_digital", True) and looks_like_toc_without_folios(r["text"]):
                    redo[k] = (plans[k]["raw"], [{**pd, "strategy": "toc_path", "born_digital": False}])
        if redo:
            log(f"[GPU] relecture grounding de {len(redo)} sommaire(s) sans folios")
            from pdf2md_extractor.components.cleaning import TextCleaner

            for k, pages in _run_batches(reader, redo, batch_size=batch_size, parallel=parallel, log=log).items():
                for r in pages:
                    r["text"] = TextCleaner.adapt_lighton_toc_output(r["text"])
                    r["toc_reread"] = True
                by_no = {r["page_no"]: r for r in outs.get(k, [])}
                by_no.update({r["page_no"]: r for r in pages})
                outs[k] = list(by_no.values())

    # Relecture en 2 bandes des pages tronquées ou en boucle, avant la passe figures
    docs: dict = {}
    if prep["mode"] == "pipeline":
        from pdf2md_extractor.pipeline import DocState, stage_repair

        for k, pages in outs.items():
            st = DocState(raw=plans[k]["raw"], page_plans=plans[k]["page_plans"], plan_dicts=plans[k]["plan_dicts"])
            st.out = {r["page_no"]: r for r in pages}
            docs[k] = st
        stage_repair(docs, lambda pl: _run_batches(reader, pl, batch_size=batch_size, parallel=parallel, log=log), log=log)
        for k, st in docs.items():
            outs[k] = list(st.out.values())

    # Passe figures sur les pages dont la transcription contient `![image](…)`
    fig_out: dict = {}
    fig_raw: dict = {}
    if prep["mode"] == "pipeline":
        fig_jobs = {}
        for k, pages in outs.items():
            pns = [r["page_no"] for r in pages if not r.get("error") and has_placeholders(r.get("text") or "")]
            if pns:
                fig_jobs[k] = {"raw": plans[k]["raw"], "pages": pns}
        if fig_jobs:
            fig_out = run_figure_pass(
                lambda pl: _run_batches(reader, pl, batch_size=batch_size, parallel=parallel, log=log), fig_jobs, log=log,
                raw_sink=fig_raw,
            )
    # Docling double régime (conteneurs CPU, en parallèle) -> tableaux relus sur crop
    if prep["mode"] == "pipeline" and docling is not None and docs:
        from pdf2md_extractor.pipeline import stage_tables

        keys = list(docs)
        log(f"[Docling] Docling sur {len(keys)} PDF (CPU)…")
        n_err = 0
        for k, res in zip(keys, docling.analyze.starmap([(docs[k].raw, k) for k in keys], return_exceptions=True)):
            if isinstance(res, BaseException) or not isinstance(res, dict):
                n_err += 1
                continue
            docs[k].regions = {int(pn): regs for pn, regs in (res.get("regions") or {}).items()}
            docs[k].docling_error = res.get("error")
            n_err += bool(res.get("error"))
        if n_err:
            log(f"[Docling][WARN] Docling en échec sur {n_err} PDF : leurs tableaux pleine page sont conservés")
        stage_tables(docs, lambda pl: _run_batches(reader, pl, batch_size=batch_size, parallel=parallel, log=log), log=log)
    gpu_wall = time.perf_counter() - t0

    post = verifier = adapt_toc = None
    if prep["mode"] == "pipeline":
        from pdf2md_extractor.components.cleaning import TextCleaner
        from pdf2md_extractor.components.tables import NativeLayerVerifier

        post, verifier, adapt_toc = TextLayerPostprocessor(), NativeLayerVerifier, TextCleaner.adapt_lighton_toc_output

    written = skipped = 0
    for k, item in plans.items():
        if k in payloads and k not in outs:
            skipped += 1
            continue  # lot GPU perdu : reprise au prochain lancement
        errors = [r["error"] for r in outs.get(k, []) if r.get("error")]
        if errors:
            log(f"[ERREUR] {k} ({item['pm']['pdf_name']}) : {errors[0]} — non écrite, reprise au prochain lancement")
            skipped += 1
            continue
        by_no = {r["page_no"]: r for r in outs.get(k, [])}
        qa = QACollector()
        if prep["mode"] == "lighton":
            r = by_no.get(1, {"text": "", "finish_reasons": []})
            md, trace = r["text"], {"finish_reasons": r.get("finish_reasons"), "n_tiles": r.get("n_tiles")}
            if "length" in (r.get("finish_reasons") or []):
                qa.add("truncation", "sortie tronquée p.1", page=1)
        else:
            parts, trace_p, fig_trace = [], {}, {}
            page_trace: dict = {}
            from pdf2md_extractor.pipeline import PipelineSettings, assemble_page

            with pymupdf.open(stream=item["raw"], filetype="pdf") as doc:
                for p in item["page_plans"]:
                    st = docs.get(k)
                    crops_p = (st.crops.get(p.page_no) if st else None) or []
                    md_p, trace_p, figs_struct = assemble_page(
                        doc[p.page_no - 1], p, by_no.get(p.page_no), settings=prep.get("pipeline_settings") or PipelineSettings(structure=False),
                        qa=qa, post=post, verifier=verifier, adapt_toc=adapt_toc, figure_mds=fig_out.get((k, p.page_no)), crops=crops_p)
                    if "figure_pass" in trace_p:
                        fig_trace[p.page_no] = trace_p["figure_pass"]
                    page_trace[str(p.page_no)] = {
                        "steps": trace_p.get("steps"), "repair": (st.repairs.get(p.page_no) if st else None),
                        "docling_error": st.docling_error if st else None,
                        "docling_tables": [r["bbox"] for r in (st.regions.get(p.page_no, []) if st else []) if r.get("kind") == "table"],
                        "table_crops": [{"bbox": c["bbox"], "html": c["html"], "raw": c.get("raw"), "finish_reason": c.get("finish_reason")} for c in crops_p],
                        "figures_structured": figs_struct,
                    }
                    parts.append(md_p)
            md, trace = "\n\n".join(parts), {"plans": item["plan_dicts"], "last_page_trace": trace_p}
            if fig_trace:
                trace["figure_pass"] = fig_trace
            if page_trace:
                trace["pages"] = page_trace
        # Sorties GPU brutes conservées : toute modification de l'assemblage se rejoue ensuite sans GPU
        trace["raw"] = {
            "pages": {str(r["page_no"]): r.get("text", "") for r in outs.get(k, [])},
            "figures": {str(pn): v for (kk, pn), v in fig_raw.items() if kk == k},
        }
        (preds_dir / f"{k}.md").write_text(md, encoding="utf-8", newline="\n")
        doc_json = {"key": k, "pdf": str(item["pm"]["pdf_name"]), "category": item["pm"]["primary_category"],
                    "mode": prep["mode"], "extractor": prep.get("label", ""), "trace": trace, "qa": asdict(qa.report())}
        (docs_dir / f"{k}.json").write_text(json.dumps(doc_json, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        written += 1

    log(f"Prédictions écrites : {written}"
        + f" · temps mur GPU {gpu_wall:.0f} s"
        + (f" · {skipped} page(s) à reprendre : relance la même commande (seules les pages manquantes partent sur GPU)" if skipped else ""))
    return gpu_wall, skipped


def summarize(prep: dict, *, batch_size: int, parallel: int) -> str:
    n_todo = len(prep["todo"])
    n_gpu = sum(1 for k in prep["todo"] if any(_needs_gpu(p) for p in prep["plans"][k]["plan_dicts"]))
    lines = [
        f"Mode {prep['mode']} · run « {prep['tag']} » · {len(prep['pages_meta'])} pages sélectionnées ({len(prep['test_rows'])} tests)",
        f"À traiter : {n_todo} page(s) ({len(prep['pages_meta']) - n_todo} déjà prédite(s) et à jour"
        + (f", dont {prep.get('stale', 0)} à relire car leur plan a changé" if prep.get("stale") else "")
        + f") ; {n_gpu} avec appel GPU",
        f"Lots : {-(-n_gpu // max(1, batch_size))} appel(s) de {batch_size} pages, {parallel} conteneur(s) L40S en parallèle au plus",
        f"Stratégies : {dict(prep['strategies'])} · tuiles par page : {dict(sorted(prep['tiles_hist'].items()))}",
        f"Sortie : {prep['run_dir']}",
    ]
    return "\n".join(lines)


def _evaluate_cmd(prep: dict, *, workers: int, limit: int, pages_file: str, category: str, label: str, time_s: float | None) -> list[str]:
    cmd = [sys.executable, "-X", "utf8", "-m", "pdf2md_extractor.eval.frbench_eval", "--run", prep["tag"], "--workers", str(workers), "--label", label]
    if limit:
        cmd += ["--limit", str(limit)]
    if pages_file:
        cmd += ["--pages-file", pages_file]
    if category:
        cmd += ["--category", category]
    if time_s:
        cmd += ["--time-s", f"{time_s:.1f}"]
    return cmd


# ====================================================================== entrée Modal
try:
    import modal  # noqa: F401
    from pdf2md_extractor.modal_app import DoclingLayout, LightOnReader, app
except ImportError:  # pragma: no cover
    app = None

if app is not None:

    @app.local_entrypoint()
    def frbench(
        mode: str = "pipeline",
        run_tag: str = "",
        limit: int = 0,
        pages_file: str = "",
        category: str = "",
        batch_size: int = 32,
        parallel: int = 4,
        evaluate: bool = True,
        force: bool = False,
        workers: int = 8,
        target_glyph_px: float = 22.0,
        max_pixels: int = 5_000_000,
        native_table_check: bool = False,
    ):
        from pdf2md_extractor.manifest import RunManifest

        prep = prepare(mode, limit=limit, pages_file=pages_file, category=category, run_tag=run_tag, force=force,
                       target_glyph_px=target_glyph_px, max_pixels=max_pixels, native_table_check=native_table_check)
        manifest = RunManifest.build(pipeline_version=__version__, text_model=LIGHTON_ID, figure_model=None,
                                     settings=prep["settings"], package_dirs=[PROJECT / "pdf2md_extractor"])
        prep["label"] = manifest.label
        (prep["run_dir"]).mkdir(parents=True, exist_ok=True)
        (prep["run_dir"] / "manifest.json").write_text(manifest.to_json(), encoding="utf-8")
        print(summarize(prep, batch_size=batch_size, parallel=parallel), flush=True)
        print(f"Manifeste : {manifest.label}", flush=True)
        # Cache GPU indexé par modèle + image + prompt + échantillonnage (clé SafeVLMEngine), PAS par version du code :
        # une image inchangée n'est plus recalculée après une modification de l'assemblage. Le manifeste (code
        # compris) reste écrit dans chaque document pour la traçabilité.
        reader = LightOnReader(identity=f"{LIGHTON_ID}|lighton-cache")
        docling = DoclingLayout() if mode == "pipeline" else None
        gpu_wall, skipped = run(prep, reader, batch_size=batch_size, parallel=parallel, docling=docling) if prep["todo"] else (0.0, 0)
        label = f"{ {'lighton': 'LightOnOCR-3-4B alone, 5 MP', 'pipeline': 'pdf2md-extractor'}[mode] } ({manifest.label})"
        cmd = _evaluate_cmd(prep, workers=workers, limit=limit, pages_file=pages_file, category=category, label=label, time_s=gpu_wall or None)
        if skipped:
            print(
                f"\n{skipped} page(s) sans prédiction : évaluation non lancée (elles compteraient comme échecs).\n"
                "Relance exactement la même commande : seules ces pages repartent sur GPU, puis l'évaluation se lance.",
                flush=True,
            )
        elif evaluate:
            print("\nÉvaluation officielle (CPU, multi-processus)…", flush=True)
            subprocess.run(cmd, cwd=str(PROJECT), check=False)
        else:
            print("\nPour évaluer :\n  " + " ".join(cmd))


def main(argv: list[str] | None = None) -> int:
    """Exécution locale : uniquement --dry-run (le GPU passe par `modal run …::frbench`)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="pipeline", choices=sorted(DEFAULT_TAGS))
    ap.add_argument("--run-tag", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pages-file", default="")
    ap.add_argument("--category", default="")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--native-table-check", action="store_true", help="réactiver le remplacement par la grille native")
    ap.add_argument("--dry-run", action="store_true", help="planifier sans appeler Modal")
    args = ap.parse_args(argv)
    if not args.dry_run:
        print("Le GPU se lance avec : modal run pdf2md_extractor/eval/frbench_gpu.py::frbench --mode " + args.mode)
        return 2
    prep = prepare(args.mode, limit=args.limit, pages_file=args.pages_file, category=args.category, run_tag=args.run_tag, force=args.force,
                   native_table_check=args.native_table_check)
    print(summarize(prep, batch_size=args.batch_size, parallel=args.parallel))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
