r"""Pipeline sur Modal : lecture pleine page LightOnOCR-3-4B + composants Docling (voie tableaux, réparations,
DocumentRecord). Le banc fr-bench utilise la même orchestration (`pipeline.py`) via `eval/frbench_gpu.py`.

Chaîne (détail : `pipeline.py`, `docs/ARCHITECTURE.md`) :
1. lecture LightOn pleine page (transcription, 5 MP, tuiles si petits glyphes) ;
2. relecture en 2 bandes des pages tronquées ou en boucle (`repair`) ;
3. sommaires scannés relus en grounding, passe figures grounding ;
4. Docling double régime (conteneur CPU) -> tableaux relus sur crop 300 DPI + chaîne `components/tables.py` ;
5. assemblage (recalage couche native) puis étapes CPU : arbitrage des tableaux, figures (imprimé dans le
   texte, généré dans `<description>`), tableaux pipe réparés, normes réinsérées, numéros d'équation ;
6. DocumentRecord (`components/document_builder.py`) + 10 hard gates + QA typée.

Usage :
  modal run pdf2md_extractor/modal_app.py --pdf-path ./pdfs --output-dir ./output
  (ablation : --no-tables, --no-repair, --no-structure, --figure-mode legacy)
Plan seul, en local et sans GPU :
  python -X utf8 -m pdf2md_extractor plan document.pdf
"""
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pdf2md_extractor import __version__  # noqa: E402
from pdf2md_extractor.planning import looks_like_toc_without_folios, plan_document, render_plan_images  # noqa: E402
from pdf2md_extractor.routing import PageRouter  # noqa: E402
from pdf2md_extractor.figure_pass import has_placeholders, run_figure_pass  # noqa: E402

LIGHTON_ID = "lightonai/LightOnOCR-3-4B"
INSTRUCT_ID = "Qwen/Qwen3.5-9B"
FULLPAGE_MAX_TOKENS = 8192
GPU_STRATEGIES = ("fullpage", "tiled", "figure_locate", "figure_read", "table_read")


# ====================================================================== Modal (GPU)
try:  # Modal n'est requis que pour l'exécution distante
    import modal
except ImportError:  # pragma: no cover
    modal = None

if modal is not None:
    from pdf2md_extractor.components.config import DEFAULT_CONFIG

    app = modal.App("pdf2md-extractor")
    image = DEFAULT_CONFIG.build_modal_image(include_local_source=True)
    hf_cache, vllm_cache, results_vol = DEFAULT_CONFIG.build_modal_volumes()
    VOLUMES = {"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache, "/root/results": results_vol}

    def _load_llm(model_id: str, *, max_model_len: int, gpu_util: float):
        from transformers import AutoProcessor
        from vllm import LLM

        kw = dict(
            model=model_id, trust_remote_code=True, dtype="auto", max_model_len=max_model_len,
            max_num_seqs=32, gpu_memory_utilization=gpu_util, limit_mm_per_prompt={"image": 1},
            enable_prefix_caching=False,
        )
        try:
            llm = LLM(**kw, mm_processor_cache_gb=0)
        except (TypeError, ValueError):
            llm = LLM(**kw)
        return llm, AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

    def _chat(processor, text: str | None) -> str:
        content = [{"type": "image"}] + ([{"type": "text", "text": text}] if text else [])
        msgs = [{"role": "user", "content": content}]
        try:
            return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @app.cls(image=image, gpu=DEFAULT_CONFIG.gpu, timeout=3600, scaledown_window=120, volumes=VOLUMES)
    class LightOnReader:
        identity: str = modal.parameter(default="")

        @modal.enter()
        def load(self):
            from pdf2md_extractor.engine import DiskJSONCache, SafeVLMEngine

            self.llm, self.processor = _load_llm(LIGHTON_ID, max_model_len=16384, gpu_util=0.90)
            self.prompt = _chat(self.processor, None)  # mode « transcription » : image seule
            self.grounding_prompt = _chat(self.processor, "grounding")
            self.engine = SafeVLMEngine(self.llm, cache=DiskJSONCache("/root/results/page_cache"), identity=self.identity)

        @modal.method()
        def read(self, pdf_bytes: bytes, plans: list[dict]) -> list[dict]:
            """Un PDF (pipeline CND)."""
            return self._read_items([(pdf_bytes, plans)])[0]

        @modal.method()
        def read_many(self, items: list[tuple[bytes, list[dict]]]) -> list[list[dict]]:
            """Plusieurs PDF en un seul lot GPU (banc fr-bench : 721 PDF d'une page)."""
            return self._read_items(items)

        def _read_items(self, items: list[tuple[bytes, list[dict]]]) -> list[list[dict]]:
            import pymupdf

            from pdf2md_extractor.engine import VLMRequest
            from pdf2md_extractor.tiling import stitch_tile_outputs

            reqs: list[VLMRequest] = []
            owners: list[tuple[int, int, int]] = []  # (index du PDF, index du plan, index de tuile)
            failed: dict[tuple[int, int], str] = {}
            sizes: dict[tuple[int, int], list[int]] = {}
            for di, (pdf_bytes, plans) in enumerate(items):
                try:
                    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
                except Exception as exc:  # PDF illisible : seules ses pages échouent, pas le lot
                    for pi in range(len(plans)):
                        failed[(di, pi)] = f"{type(exc).__name__}: {exc}"
                    continue
                with doc:
                    for pi, plan in enumerate(plans):
                        if plan["strategy"] not in GPU_STRATEGIES and not (plan["strategy"] == "toc_path" and not plan.get("born_digital", True)):
                            continue
                        try:
                            imgs = [im for im in render_plan_images(doc[plan["page_no"] - 1], plan) if im.width > 0 and im.height > 0]
                            if not imgs:
                                raise ValueError("aucune image rendue")
                        except Exception as exc:
                            failed[(di, pi)] = f"{type(exc).__name__}: {exc}"
                            print(f"[VLM][ERREUR] rendu impossible (PDF {di}, page {plan['page_no']}) : {failed[(di, pi)]}", flush=True)
                            continue
                        grounding = plan["strategy"] in ("toc_path", "figure_locate", "figure_read", "table_read") or plan.get("prompt_mode") == "grounding"
                        prompt = self.grounding_prompt if grounding else self.prompt
                        sizes[(di, pi)] = [imgs[0].width, imgs[0].height]
                        tiles = (plan.get("tiles") or {}).get("tiles") or []
                        for ti, img in enumerate(imgs):
                            # budget propre à la tuile (tableaux : `dyn_max`), sinon celui du plan
                            mt = (tiles[ti].get("max_tokens") if ti < len(tiles) and plan.get("render") == "table" else None) or plan.get("max_tokens") or FULLPAGE_MAX_TOKENS
                            reqs.append(VLMRequest(img, prompt, max_tokens=int(mt), tag=plan["strategy"],
                                                   repetition_penalty=float(plan.get("repetition_penalty") or 1.0)))
                            owners.append((di, pi, ti))
            results = self.engine.run(reqs) if reqs else []
            grouped: dict[tuple[int, int], list[tuple[int, str, str | None]]] = {}
            for (di, pi, ti), res in zip(owners, results):
                grouped.setdefault((di, pi), []).append((ti, res.text, res.finish_reason))
            out: list[list[dict]] = [[] for _ in items]
            for (di, pi), parts in sorted(grouped.items()):
                parts.sort()
                plan = items[di][1][pi]
                rec = {"page_no": plan["page_no"], "finish_reasons": [p[2] for p in parts], "n_tiles": len(parts),
                       "image_px": sizes.get((di, pi)), "strategy": plan["strategy"]}
                if plan.get("split_tiles"):
                    rec["tile_texts"] = [p[1] for p in parts]  # une sortie par tuile (figures), pas de recollage
                    rec["text"] = ""
                else:
                    mode = (plan.get("tiles") or {}).get("mode", "single")
                    rec["text"] = stitch_tile_outputs([p[1] for p in parts], mode="rows" if mode == "rows" else "columns")
                out[di].append(rec)
            for (di, pi), err in failed.items():
                plan = items[di][1][pi]
                out[di].append({"page_no": plan["page_no"], "text": "", "finish_reasons": ["render_error"], "n_tiles": 0, "error": err})
            return out

    @app.cls(image=image, gpu=DEFAULT_CONFIG.gpu, timeout=3600, scaledown_window=120, volumes=VOLUMES)
    class FigureAnalyst:
        identity: str = modal.parameter(default="")

        @modal.enter()
        def load(self):
            from pdf2md_extractor.components.prompts import PromptRegistry

            from pdf2md_extractor.engine import DiskJSONCache, SafeVLMEngine

            self.llm, self.processor = _load_llm(INSTRUCT_ID, max_model_len=12288, gpu_util=0.90)
            self.prompt = _chat(self.processor, PromptRegistry.FIGURE_UNIFIED_PROMPT)
            self.schema = PromptRegistry.get_json_schemas()["figure_auto"]
            self.engine = SafeVLMEngine(
                self.llm, cache=DiskJSONCache("/root/results/figure_cache"), identity=self.identity,
                sampling_factory=self._sampling,
            )

        def _sampling(self, **kw):
            from vllm import SamplingParams

            try:
                from vllm.sampling_params import StructuredOutputsParams

                return SamplingParams(**kw, structured_outputs=StructuredOutputsParams(json=self.schema))
            except Exception:
                return SamplingParams(**kw)

        @modal.method()
        def analyze(self, pdf_bytes: bytes, figures: list[dict]) -> list[dict]:
            import pymupdf
            from PIL import Image

            from pdf2md_extractor.components.figures import FigureAnalyzer

            from pdf2md_extractor.engine import VLMRequest

            reqs = []
            with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
                for f in figures:
                    page = doc[f["page_no"] - 1]
                    clip = pymupdf.Rect(*f["bbox"]) & page.rect
                    s = min(300 / 72, 2048 / max(1.0, clip.width, clip.height))
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(s, s), clip=clip, alpha=False)
                    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    reqs.append(VLMRequest(img, self.prompt, max_tokens=1536, tag="figure_auto"))
            out = []
            for f, res in zip(figures, self.engine.run(reqs)):
                data = FigureAnalyzer.parse_json_lenient(res.text)
                md = FigureAnalyzer.format_visual_analysis_markdown(data) if data else ""
                out.append({**f, "markdown": md, "kind": (data or {}).get("figure_kind"), "finish_reason": res.finish_reason})
            return out

    @app.cls(image=image, cpu=8.0, memory=16384, timeout=3600, scaledown_window=120, volumes=VOLUMES, max_containers=16)
    class DoclingLayout:
        """Mise en page Docling « double régime » (CPU) : régions table / picture / toc / formula par page."""

        @modal.enter()
        def load(self):
            from pdf2md_extractor.docling_layout import DoclingRunner

            self.runner = DoclingRunner()

        @modal.method()
        def analyze(self, pdf_bytes: bytes, name: str = "doc") -> dict:
            return self.runner.analyze(pdf_bytes, name=name)

    @app.local_entrypoint()
    def main(
        pdf_path: str = "tmp/cnd_96p",
        output_dir: str = "./output",
        tables: bool = True,
        repair: bool = True,
        structure: bool = True,
        figure_mode: str = "tagged",
        figures: bool = False,
        target_glyph_px: float = 22.0,
        max_pixels: int = 5_000_000,
        native_fast_path: bool = False,
        native_table_check: bool = False,
        domain: str = "cnd",
    ):
        """
        Pipeline sur un PDF ou un dossier. Options (toutes mesurées par rejeu, désactivables pour l'ablation) :
        --no-tables (voie tableaux), --no-repair (relecture en bandes), --no-structure (DocumentRecord),
        --figure-mode tagged|verified|literal|legacy, --figures (2e lecture Qwen3.5-9B des figures, non mesurée).
        """
        import pymupdf

        from pdf2md_extractor.components.cleaning import TextCleaner
        from pdf2md_extractor.components.tables import NativeLayerVerifier

        from pdf2md_extractor.manifest import RunManifest
        from pdf2md_extractor.postprocess import TextLayerPostprocessor
        from pdf2md_extractor.qa import QACollector
        from pdf2md_extractor.structure import build_document_record
        from pdf2md_extractor.pipeline import DocState, PipelineSettings, assemble_page, stage_repair, stage_tables

        settings = PipelineSettings(tables=tables, repair=repair, figure_mode=figure_mode, structure=structure)
        router = PageRouter(target_glyph_px=target_glyph_px, max_pixels=max_pixels, native_text_fast_path=native_fast_path,
                               native_table_check=native_table_check)
        run_settings = {"target_glyph_px": target_glyph_px, "max_pixels": max_pixels, "figures": figures,
                        "native_fast_path": native_fast_path, "native_table_check": native_table_check, "domain": domain,
                        "fullpage_max_tokens": FULLPAGE_MAX_TOKENS, "pipeline": settings.as_dict()}
        manifest = RunManifest.build(
            pipeline_version=__version__, text_model=LIGHTON_ID, figure_model=INSTRUCT_ID if figures else None,
            settings=run_settings, package_dirs=[ROOT / "pdf2md_extractor"],
        )
        print(f"Manifeste : {manifest.label}", flush=True)
        src = Path(pdf_path)
        pdfs = sorted(src.glob("*.pdf")) if src.is_dir() else [src]
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        # Même cache GPU que le banc fr-bench : une image déjà lue avec le même prompt n'est pas recalculée.
        reader = LightOnReader(identity=f"{LIGHTON_ID}|lighton-cache")
        docling = DoclingLayout() if tables else None
        analyst = FigureAnalyst(identity=manifest.identity) if figures else None
        post = TextLayerPostprocessor()

        for pdf in pdfs:
            t0 = time.perf_counter()
            raw = pdf.read_bytes()
            plans = plan_document(raw, router, domain=domain)
            plan_dicts = []
            for p in plans:
                d = asdict(p)
                d["born_digital"] = p.postprocess
                plan_dicts.append(d)
            st = DocState(raw=raw, page_plans=plans, plan_dicts=plan_dicts)
            docs = {pdf.name: st}

            def call(payloads):
                return {k: reader.read.remote(*v) for k, v in payloads.items()}

            text_fut = reader.read.spawn(raw, plan_dicts)
            dl_fut = docling.analyze.spawn(raw, pdf.stem) if docling else None  # CPU, en parallèle du GPU
            fig_jobs = [{"page_no": p.page_no, "bbox": list(b)} for p in plans if p.figure_model for b in p.figure_regions]
            fig_fut = analyst.analyze.spawn(raw, fig_jobs) if (analyst and fig_jobs) else None
            st.out = {r["page_no"]: r for r in text_fut.get()}

            # 1) relecture en bandes des pages tronquées / en boucle
            n_reread = stage_repair(docs, call) if repair else 0
            # 2) sommaires scannés lus sans folios : relecture grounding
            born = {p.page_no: p for p in plans}
            toc_redo = [{**plan_dicts[pn - 1], "strategy": "toc_path", "born_digital": False}
                        for pn, r in st.out.items() if not born[pn].postprocess and looks_like_toc_without_folios(r.get("text") or "")]
            if toc_redo:
                for r in reader.read.remote(raw, toc_redo):
                    r["text"] = TextCleaner.adapt_lighton_toc_output(r["text"])
                    r["toc_reread"] = True
                    st.out[r["page_no"]] = r
            # 3) passe figures : `![image]` remplacés par la lecture grounding des figures recadrées
            ph_pages = [pn for pn, r in st.out.items() if not r.get("error") and has_placeholders(r.get("text") or "")]
            lighton_figs = run_figure_pass(
                lambda pl: {k: res for k, res in zip(pl, reader.read_many.remote(list(pl.values())))},
                {pdf.name: {"raw": raw, "pages": ph_pages}},
            ) if ph_pages else {}
            # 4) voie tableaux : régions Docling -> crops -> chaîne tables.py
            n_tables = 0
            if dl_fut is not None:
                dl = dl_fut.get()
                st.regions = {int(k): v for k, v in (dl.get("regions") or {}).items()}
                st.docling_error = dl.get("error")
                if st.docling_error:
                    print(f"[Docling][WARN] Docling en échec sur {pdf.name} : {st.docling_error} (tableaux pleine page conservés)", flush=True)
                n_tables = stage_tables(docs, call)
            fig_out = fig_fut.get() if fig_fut else []

            # 5) assemblage + étapes CPU, page par page
            qa = QACollector()
            if st.docling_error:
                qa.add("docling_failed", f"Docling en échec : {st.docling_error}")
            pages_json, record_pages = [], []
            with pymupdf.open(stream=raw, filetype="pdf") as doc:
                for p in plans:
                    page = doc[p.page_no - 1]
                    md, trace, figs_struct = assemble_page(
                        page, p, st.out.get(p.page_no), settings=settings, qa=qa, post=post, verifier=NativeLayerVerifier,
                        adapt_toc=TextCleaner.adapt_lighton_toc_output, figure_mds=lighton_figs.get((pdf.name, p.page_no)),
                        crops=st.crops.get(p.page_no),
                    )
                    if p.page_no in st.repairs:
                        trace["repair"] = st.repairs[p.page_no]
                    qwen_md = [f["markdown"] for f in fig_out if f["page_no"] == p.page_no and f.get("markdown")]
                    if qwen_md:  # contenu généré balisé (piste B du benchmark neutre : retiré symétriquement)
                        md = md.rstrip() + "\n\n" + "\n\n".join(f"<description>\n{m.strip()}\n</description>" for m in qwen_md)
                        qa.add("generated_synthesis", f"{len(qwen_md)} analyse(s) Qwen de figure p.{p.page_no}", page=p.page_no)
                    crops_p = [{"bbox": c["bbox"], "html": c["html"], "native_override": c.get("native_override", False)}
                               for c in st.crops.get(p.page_no, [])]
                    pages_json.append({"page": p.page_no, "text": md, "plan": asdict(p), "trace": trace,
                                       "figures_structured": figs_struct, "table_crops": crops_p,
                                       "docling_regions": st.regions.get(p.page_no, [])})
                    record_pages.append({"page_no": p.page_no, "md": md, "strategy": p.strategy, "crops": crops_p,
                                         "figures": figs_struct, "born_digital": trace.get("born_digital", True)})
                # 6) DocumentRecord : blocs typés + bbox, sections, métadonnées, hard gates
                record = rag_md = qa_gates = None
                if structure:
                    try:
                        record, rag_md, qa_gates = build_document_record(pdf.name, doc, record_pages)
                    except Exception as exc:  # la structure ne doit jamais faire perdre le texte extrait
                        qa.add("structure_failed", f"DocumentRecord non construit : {type(exc).__name__}: {exc}")

            report = qa.report(stats={"pages": len(plans), "s_per_page": round((time.perf_counter() - t0) / max(1, len(plans)), 2),
                                      "pages_reread": n_reread, "tables_reread": n_tables})
            status = report.status
            if qa_gates and qa_gates.get("status") == "QUARANTINE":
                status = "QUARANTINE"
            elif qa_gates and qa_gates.get("status") == "WARN" and status in ("PASS", "PASS_WITH_REPAIRS"):
                status = "WARN"
            payload = {
                "model": manifest.label, "manifest": json.loads(manifest.to_json()), "pdf": pdf.name,
                "pdf_sha256": hashlib.sha256(raw).hexdigest(), "status": status, "qa": asdict(report),
                "qa_hard_gates": qa_gates, "pages": pages_json,
            }
            (out_dir / f"{pdf.stem}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            (out_dir / f"{pdf.stem}.md").write_text(
                "\n\n".join(f"<!-- page {pg['page']} -->\n{pg['text']}" for pg in pages_json), encoding="utf-8")
            if record is not None:
                (out_dir / f"{pdf.stem}.record.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
                (out_dir / f"{pdf.stem}.rag.md").write_text(rag_md or "", encoding="utf-8")
            gates_ko = [g for g, ok in ((qa_gates or {}).get("hard_gates") or {}).items() if not ok]
            print(f"{pdf.name} : {len(plans)} p · statut {status} (QA {report.status}, gates KO : {gates_ko or 'aucune'}) · "
                  f"{n_reread} page(s) relue(s) · {n_tables} tableau(x) relu(s) sur crop · {report.stats['s_per_page']} s/p", flush=True)


__all__ = ["main"] if modal is not None else []
