"""Baseline pure `Docling` (SANS Qwen / SANS VLM / SANS post-traitement) sur `fr-bench-pdf2md`.

Objectif : mesurer la performance brute de Docling seul (RapidOCR + TableFormer -> `export_to_markdown()`)
sur les 721 pages françaises de `pulsia/fr-bench-pdf2md` pour comparer directement :
  Docling seul  vs  Qwen3.5-9B seul  vs  le pipeline.

Exécution rapide sur conteneurs CPU Modal (0 coût GPU, réutilise l'image Modal déjà en cache),
ou en local via `--local` si `docling` est installé dans le `.venv`.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import threading
import time

import modal

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

APP_NAME = "fr-bench-baseline-docling"

# Même image CUDA que le pipeline -> réutilisation du cache Modal (0 rebuild)
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .apt_install("libgl1", "libglib2.0-0")
    .uv_pip_install(
        "vllm>=0.17.0",
        "transformers>=5.5.4",
        "pydantic>=2.7",
        "docling",
        "rapidocr-onnxruntime",
        "pypdfium2",
        "pymupdf",
        "pillow",
        "beautifulsoup4",
        "qwen-vl-utils",
        "huggingface-hub",
        "tqdm",
    )
    .env(
        {
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HOME": "/root/.cache/huggingface",
            "VLLM_CACHE_ROOT": "/root/.cache/vllm",
            "TORCHINDUCTOR_CACHE_DIR": "/root/.cache/vllm/inductor",
        }
    )
)

hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)

app = modal.App(APP_NAME)


def build_docling_converter(*, ocr_mode: str = "auto", table_mode: str = "accurate", num_threads: int | None = None):
    """Instancie un `DocumentConverter` Docling standard (RapidOCR + TableFormer)."""
    from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    threads = num_threads or max(2, min(8, os.cpu_count() or 4))
    opts_kwargs: dict = {
        "do_ocr": ocr_mode != "off",
        "do_table_structure": True,
        "generate_page_images": False,
        "generate_picture_images": False,
        "generate_table_images": False,
        "accelerator_options": AcceleratorOptions(num_threads=threads, device=AcceleratorDevice.CPU),
    }

    if ocr_mode != "off":
        opts_kwargs["images_scale"] = 2.0
        try:
            from docling.datamodel.pipeline_options import RapidOcrOptions

            opts_kwargs["ocr_options"] = RapidOcrOptions(force_full_page_ocr=(ocr_mode == "force"))
        except Exception as exc:
            print(f"[DOCLING][WARN] RapidOcrOptions indisponible ({exc}), OCR par défaut utilisé.", flush=True)

    try:
        from docling.datamodel.pipeline_options import TableFormerMode, TableStructureOptions

        tf_mode = TableFormerMode.ACCURATE if table_mode == "accurate" else TableFormerMode.FAST
        opts_kwargs["table_structure_options"] = TableStructureOptions(
            mode=tf_mode,
            do_cell_matching=True,
        )
    except Exception:
        pass

    pdf_opts = PdfPipelineOptions(**opts_kwargs)
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pdf_opts,
                backend=PyPdfiumDocumentBackend,
            )
        }
    )


def convert_single_pdf_bytes_with_docling(converter, pdf_bytes: bytes, doc_name: str) -> str:
    """Convertit un PDF en Markdown brut via Docling seul (`export_to_markdown()`)."""
    tmp_path = Path(f"/tmp/{doc_name}.pdf") if os.name != "nt" else Path(NamedTemporaryFile(suffix=".pdf", delete=False).name)
    try:
        tmp_path.write_bytes(pdf_bytes)
        res = converter.convert(str(tmp_path))
        return (res.document.export_to_markdown() or "").strip()
    finally:
        tmp_path.unlink(missing_ok=True)


@app.cls(
    image=image,
    cpu=4.0,
    memory=8192,
    timeout=3600,
    scaledown_window=180,
    volumes={"/root/.cache/huggingface": hf_cache},
)
class DoclingBaselineWorker:
    """Worker CPU Modal exécutant uniquement Docling (zéro GPU, zéro VLM)."""

    ocr_mode: str = modal.parameter(default="auto")
    table_mode: str = modal.parameter(default="accurate")

    @modal.enter()
    def load_docling(self):
        t0 = time.perf_counter()
        self.converter = build_docling_converter(
            ocr_mode=self.ocr_mode,
            table_mode=self.table_mode,
            num_threads=4,
        )
        print(
            f"[BASELINE DOCLING] Converter prêt (ocr={self.ocr_mode}, table={self.table_mode}) "
            f"en {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    @modal.method()
    def convert_batch(self, items: list[dict]) -> list[dict]:
        """Convertit un lot de PDFs mono-page avec Docling seul."""
        out: list[dict] = []
        for item in items:
            doc_name = item["doc_name"]
            try:
                md = convert_single_pdf_bytes_with_docling(self.converter, item["pdf_bytes"], doc_name)
                err = None
            except Exception as exc:
                md = ""
                err = f"{type(exc).__name__}: {exc}"
            out.append({"doc_name": doc_name, "markdown": md, "error": err})
        return out


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as fh:
        tmp = Path(fh.name)
    try:
        tmp.write_text(text, encoding="utf-8", newline="\n")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _page_key(rel_dir: str, pdf_name: str) -> str:
    digest = hashlib.sha256(f"{rel_dir}/{pdf_name}".encode("utf-8")).hexdigest()[:20]
    return f"frbench_{digest}"


def _stratified_sample(pages_meta: list[dict], limit: int) -> list[dict]:
    if limit >= len(pages_meta):
        return pages_meta
    by_cat: dict[str, list[dict]] = {}
    for pm in pages_meta:
        by_cat.setdefault(pm["primary_category"], []).append(pm)
    cats = sorted(by_cat)
    selected: list[dict] = []
    cursors = {c: 0 for c in cats}
    while len(selected) < limit:
        progressed = False
        for c in cats:
            if len(selected) >= limit:
                break
            idx = cursors[c]
            if idx < len(by_cat[c]):
                selected.append(by_cat[c][idx])
                cursors[c] += 1
                progressed = True
        if not progressed:
            break
    return selected


def run_docling_baseline(
    *,
    limit: int | None = None,
    category: str | None = None,
    workers: int = 8,
    batch_size: int = 16,
    max_rpc_mb: int = 12,
    ocr_mode: str = "auto",
    table_mode: str = "accurate",
    local: bool = False,
    predictions_only: bool = False,
    eval_only: bool = False,
) -> None:
    from evaluate_fr_bench import evaluate_predictions, load_fr_bench_dataset
    from dataset import ensure_dataset

    data_dir = ensure_dataset(ROOT / "data")
    pages_meta, test_rows = load_fr_bench_dataset(data_dir, filter_category=category)
    if not pages_meta:
        raise SystemExit(f"Aucune page trouvée dans {data_dir} (category={category!r}).")

    total_pages = len(pages_meta)
    if limit is not None and limit < total_pages:
        pages_meta = _stratified_sample(pages_meta, limit)
        selected_paths = {str(p["pdf_path"]) for p in pages_meta}
        test_rows = [r for r in test_rows if r["pdf_path"] in selected_paths]

    run_tag = f"baseline_docling_{ocr_mode}_{table_mode}"
    run_dir = ROOT / "runs" / run_tag
    preds_dir = run_dir / "predictions"
    eval_tag = (
        f"sample-{len(pages_meta)}"
        if (limit is not None and limit < total_pages)
        else (f"cat-{category}" if category else "full")
    )
    eval_dir = run_dir / "eval" / eval_tag
    preds_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"fr-bench-pdf2md [BASELINE Docling seul] · {len(pages_meta)}/{total_pages} pages · "
        f"{len(test_rows)} tests · ocr={ocr_mode} table={table_mode} mode={'local' if local else 'Modal CPU'}",
        flush=True,
    )

    predictions_by_pdf: dict[str, Path] = {}
    pending: dict[str, dict] = {}
    for pm in pages_meta:
        doc_key = _page_key(pm["rel_dir"], pm["pdf_name"])
        pred_path = preds_dir / f"{doc_key}.md"
        predictions_by_pdf[str(pm["pdf_path"])] = pred_path
        if not pred_path.is_file():
            pending[doc_key] = {**pm, "doc_key": doc_key, "pred_path": pred_path}

    extraction_time_s: float | None = None

    if pending and not eval_only:
        count = len(pending)
        started = time.perf_counter()

        if local:
            converter = build_docling_converter(ocr_mode=ocr_mode, table_mode=table_mode)
            for idx, (doc_key, meta) in enumerate(list(pending.items()), start=1):
                try:
                    md = convert_single_pdf_bytes_with_docling(converter, meta["pdf_path"].read_bytes(), doc_key)
                except Exception as exc:
                    print(f"[WARN] Erreur Docling sur {meta['pdf_name']}: {exc}", file=sys.stderr, flush=True)
                    md = ""
                _write_atomic(meta["pred_path"], md)
                pending.pop(doc_key, None)
                print(f"[{idx}/{count}] ({meta['primary_category']}) {meta['pdf_name']}", flush=True)
        else:
            worker_count = min(max(1, workers), count)
            eff_batch = min(max(1, batch_size), max(1, math.ceil(count / worker_count)))
            max_rpc_bytes = max(2, max_rpc_mb) * 1024 * 1024

            batch_specs: list[list[dict]] = []
            cur: list[dict] = []
            cur_bytes = 0
            for item in pending.values():
                fsize = item["pdf_path"].stat().st_size
                if cur and (len(cur) >= eff_batch or cur_bytes + fsize > max_rpc_bytes):
                    batch_specs.append(cur)
                    cur = []
                    cur_bytes = 0
                cur.append(item)
                cur_bytes += fsize
            if cur:
                batch_specs.append(cur)

            print(
                f"Modal · CPU (4 vCPU / 8 Go) · {worker_count} conteneur(s) · "
                f"{len(batch_specs)} lot(s) (<= {eff_batch} pages / {max_rpc_mb} Mo)",
                flush=True,
            )

            pending_lock = threading.Lock()

            def _dispatch(worker_handle, spec: list[dict]) -> list[dict]:
                payload = [
                    {"pdf_bytes": it["pdf_path"].read_bytes(), "doc_name": it["doc_key"]}
                    for it in spec
                ]
                last_exc: Exception | None = None
                for attempt in range(3):
                    try:
                        return worker_handle.convert_batch.remote(items=payload)
                    except Exception as exc:
                        last_exc = exc
                        if attempt < 2:
                            time.sleep(3.0 * (attempt + 1))
                assert last_exc is not None
                raise last_exc

            with modal.enable_output(), app.run():
                worker = DoclingBaselineWorker.with_options(max_containers=worker_count)(
                    ocr_mode=ocr_mode,
                    table_mode=table_mode,
                )
                with ThreadPoolExecutor(max_workers=worker_count) as pool:
                    futs = [pool.submit(_dispatch, worker, sp) for sp in batch_specs]
                    for fut in as_completed(futs):
                        try:
                            batch_res = fut.result()
                        except Exception as exc:
                            print(f"[ERREUR] Lot Modal Docling : {exc}", file=sys.stderr, flush=True)
                            continue
                        for res in batch_res:
                            doc_key = res["doc_name"]
                            with pending_lock:
                                meta = pending.pop(doc_key)
                                done = count - len(pending)
                            _write_atomic(meta["pred_path"], res["markdown"])
                            err_tag = f" [ERR: {res['error'][:40]}]" if res.get("error") else ""
                            print(f"[{done}/{count}] ({meta['primary_category']}) {meta['pdf_name']}{err_tag}", flush=True)

        extraction_time_s = time.perf_counter() - started
        if pending:
            raise SystemExit(f"{len(pending)} page(s) manquante(s). Relancez la commande pour reprendre.")
        print(
            f"Baseline Docling terminée : {count} page(s) en {extraction_time_s:.1f} s "
            f"({extraction_time_s / max(1, count):.2f} s/page)",
            flush=True,
        )

    print(f"Prédictions Markdown : {preds_dir}", flush=True)
    if not predictions_only:
        report_path, metrics = evaluate_predictions(
            test_rows=test_rows,
            predictions_by_pdf=predictions_by_pdf,
            output_dir=eval_dir,
            model_label=f"baseline_docling_only ({ocr_mode}/{table_mode})",
            report_filename="resultats_baseline_docling.md",
            total_time_s=extraction_time_s,
        )
        print(
            f"\n=== SCORE OFFICIEL fr-bench-pdf2md [Docling seul] : "
            f"{metrics['avg_result'] * 100:.2f} % (± {metrics['avg_margin_2std'] * 100:.2f} %) ===",
            flush=True,
        )
        print(f"Rapport complet : {report_path}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Baseline Docling seul sur fr-bench-pdf2md (Modal CPU ou local).")
    p.add_argument("--limit", type=int, default=None, help="Échantillon stratifié de N pages (ex: 50).")
    p.add_argument("--category", type=str, default=None, help="Filtrer une catégorie (forms, graphics, long_table…).")
    p.add_argument("--workers", type=int, default=8, help="Conteneurs CPU Modal en parallèle (défaut: 8).")
    p.add_argument("--batch-size", type=int, default=16, help="Pages par lot RPC (défaut: 16).")
    p.add_argument("--max-rpc-mb", type=int, default=12, help="Plafond taille RPC en Mo (défaut: 12).")
    p.add_argument(
        "--ocr-mode",
        choices=("auto", "force", "off"),
        default="auto",
        help="Mode OCR Docling RapidOCR : auto (défaut), force (pleine page), off (natif seul).",
    )
    p.add_argument(
        "--table-mode",
        choices=("accurate", "fast"),
        default="accurate",
        help="Mode TableFormer Docling : accurate (défaut) ou fast.",
    )
    p.add_argument("--local", action="store_true", help="Exécute Docling en local au lieu de Modal CPU.")
    p.add_argument("--predictions-only", action="store_true", help="Génère uniquement les .md sans scorer.")
    p.add_argument("--eval-only", action="store_true", help="Score uniquement les prédictions déjà présentes.")
    return p


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    run_docling_baseline(
        limit=args.limit,
        category=args.category,
        workers=args.workers,
        batch_size=args.batch_size,
        max_rpc_mb=args.max_rpc_mb,
        ocr_mode=args.ocr_mode,
        table_mode=args.table_mode,
        local=args.local,
        predictions_only=args.predictions_only,
        eval_only=args.eval_only,
    )
