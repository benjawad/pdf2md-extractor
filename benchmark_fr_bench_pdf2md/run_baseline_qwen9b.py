"""Baseline pure `Qwen/Qwen3.5-9B` (pleine page, SANS Docling ni post-traitement) sur `fr-bench-pdf2md`.

Objectif : mesurer la performance brute de Qwen3.5-9B seul sur les 721 pages françaises
de `pulsia/fr-bench-pdf2md` pour quantifier le gain réel du pipeline hybride (Docling + routage + QA).

Réutilise la même image Modal et les mêmes volumes `hf-cache` / `vllm-cache` que le pipeline
(zéro rebuild Docker, batching GPU continu 32 slots, reprise automatique si interrompu).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import math
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
import threading
import time

import modal

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

APP_NAME = "fr-bench-baseline-qwen9b"
MODEL_ID = "Qwen/Qwen3.5-9B"

# Prompt générique neutre de conversion PDF -> Markdown (baseline VLM pure, zéro règles spécifiques CND/pipeline)
BASELINE_FULLPAGE_PROMPT = (
    "Convert this PDF page to clean Markdown.\n"
    "Rules:\n"
    "- Transcribe all visible text faithfully in natural reading order, preserving the original language, accents, numbers and punctuation.\n"
    "- Represent tables as clean HTML <table> (using <th>, <td>, rowspan and colspan when appropriate) or Markdown tables.\n"
    "- Represent mathematical equations in LaTeX ($...$ inline, $$...$$ display).\n"
    "- Do not invent content and do not wrap the output in ```markdown code fences."
)

# Même image CUDA que le pipeline -> réutilisation du cache Modal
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
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)

app = modal.App(APP_NAME)


def strip_outer_markdown_fence(text: str) -> str:
    """Retire uniquement un éventuel bloc ```markdown ... ``` englobant toute la réponse."""
    s = (text or "").strip()
    m = re.match(r"^```(?:markdown|md|html)?\s*\n(.*?)\n```\s*$", s, flags=re.S | re.I)
    return m.group(1).strip() if m else s


def render_pdf_first_page_rgb(pdf_bytes: bytes, dpi: int = 250, max_dim: int = 2400):
    """Rend la première page du PDF en image PIL RGB (bornée par `max_dim`)."""
    import fitz
    from PIL import Image

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        page = doc[0]
        scale = dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    finally:
        doc.close()

    if max(img.width, img.height) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    return img


@app.cls(
    image=image,
    gpu="L40S",
    timeout=3600,
    scaledown_window=300,
    volumes={
        "/root/.cache/huggingface": hf_cache,
        "/root/.cache/vllm": vllm_cache,
    },
)
class Qwen9BBaselineWorker:
    """Worker GPU minimal exécutant uniquement Qwen/Qwen3.5-9B en pleine page (batching continu vLLM)."""

    max_num_seqs: int = modal.parameter(default=32)
    max_model_len: int = modal.parameter(default=12288)
    gpu_memory_utilization_pct: int = modal.parameter(default=90)
    enforce_eager: bool = modal.parameter(default=False)

    @modal.enter()
    def load_model(self):
        from transformers import AutoProcessor
        from vllm import LLM

        t0 = time.perf_counter()
        llm_kwargs = {
            "model": MODEL_ID,
            "dtype": "auto",
            "trust_remote_code": True,
            "max_model_len": self.max_model_len,
            "max_num_seqs": self.max_num_seqs,
            "gpu_memory_utilization": self.gpu_memory_utilization_pct / 100.0,
            "enforce_eager": self.enforce_eager,
            "limit_mm_per_prompt": {"image": 1, "video": 0},
        }
        try:
            self.llm = LLM(**llm_kwargs, enable_prefix_caching=True)
        except (TypeError, ValueError):
            self.llm = LLM(**llm_kwargs)

        self.processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": BASELINE_FULLPAGE_PROMPT},
                ],
            }
        ]
        try:
            self.formatted_prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            self.formatted_prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

        try:
            vllm_cache.commit()
        except Exception:
            pass
        print(f"[BASELINE QWEN9B] {MODEL_ID} chargé en {time.perf_counter() - t0:.1f}s", flush=True)

    @modal.method()
    def infer_batch(
        self,
        items: list[dict],
        dpi: int = 250,
        max_dim: int = 2400,
        max_tokens: int = 4096,
    ) -> list[dict]:
        """Rend un lot de PDFs mono-page et exécute Qwen3.5-9B en un seul appel batché vLLM."""
        from vllm import SamplingParams

        reqs: list[dict] = []
        keys: list[str] = []
        for item in items:
            img = render_pdf_first_page_rgb(item["pdf_bytes"], dpi=dpi, max_dim=max_dim)
            reqs.append(
                {
                    "prompt": self.formatted_prompt,
                    "multi_modal_data": {"image": img},
                }
            )
            keys.append(item["doc_name"])

        params = SamplingParams(
            temperature=0.0,
            top_p=1.0,
            max_tokens=max_tokens,
            repetition_penalty=1.05,
        )
        outputs = self.llm.generate(reqs, params, use_tqdm=False)

        results: list[dict] = []
        for doc_name, out in zip(keys, outputs):
            raw_text = out.outputs[0].text if getattr(out, "outputs", None) else ""
            finish_reason = out.outputs[0].finish_reason if getattr(out, "outputs", None) else None
            results.append(
                {
                    "doc_name": doc_name,
                    "markdown": strip_outer_markdown_fence(raw_text),
                    "finish_reason": finish_reason,
                }
            )
        return results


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


def run_qwen9b_baseline(
    *,
    limit: int | None = None,
    category: str | None = None,
    gpu: str | None = None,
    workers: int = 2,
    batch_size: int = 32,
    max_rpc_mb: int = 12,
    dpi: int = 250,
    max_dim: int = 2400,
    max_tokens: int = 4096,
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

    run_dir = ROOT / "runs" / "baseline_qwen9b"
    preds_dir = run_dir / "predictions"
    eval_tag = (
        f"sample-{len(pages_meta)}"
        if (limit is not None and limit < total_pages)
        else (f"cat-{category}" if category else "full")
    )
    eval_dir = run_dir / "eval" / eval_tag
    preds_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"fr-bench-pdf2md [BASELINE Qwen3.5-9B seul] · {len(pages_meta)}/{total_pages} pages · "
        f"{len(test_rows)} tests · dpi={dpi} max_dim={max_dim}",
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
            f"Modal · GPU {gpu or 'L40S'} · {worker_count} conteneur(s) · "
            f"{len(batch_specs)} lot(s) (<= {eff_batch} pages / {max_rpc_mb} Mo)",
            flush=True,
        )

        pending_lock = threading.Lock()
        started = time.perf_counter()

        def _dispatch(worker_handle, spec: list[dict]) -> list[dict]:
            payload = [
                {"pdf_bytes": it["pdf_path"].read_bytes(), "doc_name": it["doc_key"]}
                for it in spec
            ]
            last_exc: Exception | None = None
            for attempt in range(3):
                try:
                    return worker_handle.infer_batch.remote(
                        items=payload,
                        dpi=dpi,
                        max_dim=max_dim,
                        max_tokens=max_tokens,
                    )
                except Exception as exc:
                    last_exc = exc
                    if attempt < 2:
                        time.sleep(3.0 * (attempt + 1))
            assert last_exc is not None
            raise last_exc

        with modal.enable_output(), app.run():
            worker = Qwen9BBaselineWorker.with_options(gpu=gpu, max_containers=worker_count)()
            with ThreadPoolExecutor(max_workers=worker_count) as pool:
                futs = [pool.submit(_dispatch, worker, sp) for sp in batch_specs]
                for fut in as_completed(futs):
                    try:
                        batch_res = fut.result()
                    except Exception as exc:
                        print(f"[ERREUR] Lot Modal Qwen9B : {exc}", file=sys.stderr, flush=True)
                        continue
                    for res in batch_res:
                        doc_key = res["doc_name"]
                        with pending_lock:
                            meta = pending.pop(doc_key)
                            done = count - len(pending)
                        _write_atomic(meta["pred_path"], res["markdown"])
                        trunc = " [TRUNC]" if res.get("finish_reason") == "length" else ""
                        print(f"[{done}/{count}] ({meta['primary_category']}) {meta['pdf_name']}{trunc}", flush=True)

        extraction_time_s = time.perf_counter() - started
        if pending:
            raise SystemExit(f"{len(pending)} page(s) manquante(s). Relancez la commande pour reprendre.")
        print(
            f"Baseline Qwen3.5-9B terminée : {count} page(s) en {extraction_time_s:.1f} s "
            f"({extraction_time_s / max(1, count):.2f} s/page)",
            flush=True,
        )

    print(f"Prédictions Markdown : {preds_dir}", flush=True)
    if not predictions_only:
        report_path, metrics = evaluate_predictions(
            test_rows=test_rows,
            predictions_by_pdf=predictions_by_pdf,
            output_dir=eval_dir,
            model_label="baseline_qwen3.5_9b_only",
            report_filename="resultats_baseline_qwen9b.md",
            total_time_s=extraction_time_s,
        )
        print(
            f"\n=== SCORE OFFICIEL fr-bench-pdf2md [Qwen3.5-9B seul] : "
            f"{metrics['avg_result'] * 100:.2f} % (± {metrics['avg_margin_2std'] * 100:.2f} %) ===",
            flush=True,
        )
        print(f"Rapport complet : {report_path}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Baseline Qwen/Qwen3.5-9B seul sur fr-bench-pdf2md (Modal GPU).")
    p.add_argument("--limit", type=int, default=None, help="Échantillon stratifié de N pages (ex: 50).")
    p.add_argument("--category", type=str, default=None, help="Filtrer une catégorie (forms, graphics, long_table…).")
    p.add_argument("--gpu", type=str, default=None, help="Surcharge GPU Modal (défaut: L40S).")
    p.add_argument("--workers", type=int, default=2, help="Nombre de conteneurs GPU Modal (défaut: 2).")
    p.add_argument("--batch-size", type=int, default=32, help="Pages par lot RPC / batch GPU (défaut: 32).")
    p.add_argument("--max-rpc-mb", type=int, default=12, help="Plafond taille RPC en Mo (défaut: 12).")
    p.add_argument("--dpi", type=int, default=250, help="Résolution rendu PyMuPDF pleine page (défaut: 250).")
    p.add_argument("--max-dim", type=int, default=2400, help="Dimension max image (défaut: 2400).")
    p.add_argument("--max-tokens", type=int, default=4096, help="Budget tokens par page (défaut: 4096).")
    p.add_argument("--predictions-only", action="store_true", help="Génère uniquement les .md sans scorer.")
    p.add_argument("--eval-only", action="store_true", help="Score uniquement les prédictions déjà présentes.")
    return p


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    run_qwen9b_baseline(
        limit=args.limit,
        category=args.category,
        gpu=args.gpu,
        workers=args.workers,
        batch_size=args.batch_size,
        max_rpc_mb=args.max_rpc_mb,
        dpi=args.dpi,
        max_dim=args.max_dim,
        max_tokens=args.max_tokens,
        predictions_only=args.predictions_only,
        eval_only=args.eval_only,
    )
