# pdf2md-extractor

A PDF-to-Markdown pipeline built around the LightOnOCR-3-4B vision-language model. The model reads each page; the pipeline then finds tables and re-reads them at the right resolution, checks the output against the PDF's own text layer, repairs the Markdown and builds a typed document record. No model was fine-tuned.

## At a glance

- **76.7 % on fr-bench-pdf2md** (721 French pages, 2,318 tests, official evaluator): second only to Gemini 3 Pro (78.6) in the published leaderboard, and 10.3 points above the best open model listed there (chandra, 66.4).
- **+2.6 points over LightOnOCR-3-4B alone** as reported by its vendor (74.1), with the largest gains on graphics (+13.1), the second long-table set (+8.5) and forms (+4.8).
- **Reproducible**: the official evaluator is included, every one of the 2,318 test results is published in [`results/fr-bench/pipeline`](results/fr-bench/pipeline), and a CPU replay of the GPU traces reproduces all 721 predictions exactly.
- **Measured changes**: changes are judged on test-level wins and losses with a McNemar test; the last change kept (+7 tests, 0 lost, p = 0.023) is documented in [`replay_report_fr.md`](results/fr-bench/pipeline/replay_report_fr.md).

## Results on fr-bench-pdf2md

| System | Overall | forms | graphics | handwritten | long_table | long_table2 | multicolumn | tiny_text |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemini 3 Pro preview (paper) | 78.6 | 72.5 | 77.3 | 60.0 | 81.3 | – | 86.7 | 83.1 |
| **pdf2md-extractor (this repository)** | **76.7** | 54.4 | 83.6 | 46.7 | 76.1 | 80.2 | 79.4 | 85.4 |
| Gemini 3 Flash preview (paper) | 75.5 | 68.4 | 73.4 | 58.2 | 82.8 | – | 86.7 | 80.4 |
| LightOnOCR-3-4B alone (vendor-reported) | 74.1 | 49.6 | 70.5 | 46.1 | 83.6 | 71.7 | 83.6 | 88.3 |
| chandra, best open model (paper) | 66.4 | 37.5 | 74.8 | 21.2 | 72.2 | – | 79.4 | 76.5 |
| Qwen3.5-9B alone (run here) | 60.3 | 46.4 | 43.9 | 29.1 | 67.2 | 54.1 | 76.4 | 78.5 |
| Docling alone (run here, 705 of 721 pages processed) | 45.1 | 7.3 | 22.7 | 0.6 | 56.0 | 43.9 | 53.3 | 75.6 |

- "Paper" rows come from Table 2 of the fr-bench paper (Rigal et al., [arXiv:2602.11960](https://arxiv.org/abs/2602.11960)). This pipeline is not part of that leaderboard.
- **Comparability.** "Overall" here is the mean over all non-baseline tests. The dataset ships long tables in two folders (`long_table`, `long_table2`); the paper has one long-table column and does not document how its "All categories" score is aggregated, so the comparison with the leaderboard is indicative. The LightOnOCR-3-4B line is the vendor's figure and was not reproduced here.
- **Uncertainty.** The 95 % interval is ±1.7 points over tests, and about ±3 points when whole pages are resampled. The 1.2-point lead over Gemini 3 Flash and the 2.6-point lead over LightOnOCR-3-4B's vendor figure are within that range; the 10-point lead over open models is well outside it.
- All 721 pages pass the evaluator's baseline test.

## What the pipeline adds to LightOnOCR-3-4B

The design choice is to let a strong page reader do the reading, and to add specialised components only where they help: locate, re-read at the right resolution, verify against the PDF, structure.

**Effect by category** (this pipeline minus LightOnOCR-3-4B alone, vendor figures):

| graphics | long_table2 | forms | handwritten | tiny_text | multicolumn | long_table | Overall |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **+13.1** | **+8.5** | **+4.8** | +0.6 | −2.9 | −4.2 | −7.5 | **+2.6** |

**The steps and what they act on:**

| Step | What it does | Categories it acts on |
|---|---|---|
| 1. Plan | renders each page at about 5 MP, or in tiles when glyphs are smaller than 22 px | tiny_text, multicolumn |
| 2. Read | LightOnOCR-3-4B reads the full page on vLLM | all |
| 3. Repair | re-reads truncated or looping pages in two bands | long tables, dense text |
| 4. Tables | Docling finds tables (native text or RapidOCR + TableFormer on scans), each table is re-read on a 300 DPI crop, then the crop and full-page versions are arbitrated | long_table, long_table2, forms |
| 5. Text-layer checks | on born-digital PDFs, words are re-anchored on the PDF text layer, missing blocks recovered, spacing and accents fixed | all born-digital pages |
| 6. Markdown repairs | text printed in figures kept as text and generated descriptions tagged, malformed pipe tables converted to HTML, missing standard codes and equation numbers restored | graphics, tables |
| 7. Document record | typed blocks with bounding boxes, sections and metadata, with quality gates | output for retrieval (RAG), not scored by fr-bench |

The categories in the last column are where each step can change the output, not a measured share of the gain: a per-step ablation on fr-bench has not been run yet. The switches for it exist: `--no-tables`, `--no-repair`, `--no-structure` and `--figure-mode` on the GPU app, and the `steps` setting of `PipelineSettings`. One step change is measured: disabling the native-grid table override gained 7 tests and lost none (p = 0.023). Details of each step are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Reproducible evaluation

- `benchmark_fr_bench_pdf2md/official_eval.py` is the official fr-bench evaluator (MIT), copied with two compatibility changes listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). `pdf2md_extractor/eval/frbench_eval.py` runs it in parallel and gives identical results per category.
- The same code path runs on a user's PDF and on the benchmark: `pipeline.assemble_page` is shared by `modal_app.py` and `eval/frbench_gpu.py`.
- Each GPU run keeps per-page traces. `eval/trace_replay.py` re-runs the CPU part on them, so a change can be measured on all 721 pages without a GPU; before any change it reproduces the run's 721 predictions exactly (`--check`).
- Published: per-test results, metrics, the run settings ([`configs/frbench.json`](configs/frbench.json)) and both baselines. Not published: the predictions themselves, because they contain transcriptions of the benchmark pages.

## Limits

- **Forms and handwriting remain weak** (54.4 % and 46.7 %). They depend mostly on the reading model; Gemini 3 Pro is 18 and 13 points higher there.
- **Reading order** is the weakest test type: 57.1 % of order tests pass (28 of 49), against 78.5 % for text-presence tests and 73.7 % for table tests.
- **Below LightOnOCR-3-4B alone** (vendor figures) on long_table, multicolumn and tiny_text. The vendor score was not reproduced in this environment, so the +2.6 is against a published figure, not a same-setup run.
- **No per-step ablation yet**, as noted above.
- **No OmniDocBench score for this pipeline.** Only fr-bench (French) is reported.
- **One GPU run.** GPU outputs vary slightly between runs (about ±0.5 point on tiny text), so a re-run may differ by a few tests.
- The pipeline was first developed on technical documents (non-destructive testing) that cannot be redistributed; the `cnd` domain and its standard-code repairs come from that work.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[gpu,eval]"
modal setup   # only for the GPU pipeline
```

Python 3.11 or later. vLLM, Docling and Transformers are installed inside the Modal GPU image (`pdf2md_extractor/components/config.py`), not locally.

## Run on one PDF

```bash
# CPU only: show the reading plan (resolution, tiles, tables, figures) for each page
python -X utf8 -m pdf2md_extractor plan my_document.pdf --domain generic

# Full pipeline on GPU (Modal)
modal run pdf2md_extractor/modal_app.py --pdf-path my_document.pdf --output-dir out/ --domain generic
```

`--pdf-path` also accepts a folder of PDFs. Ablation flags: `--no-tables`, `--no-repair`, `--no-structure`, `--figure-mode tagged|verified|literal|legacy`, `--figures` (Qwen figure pass, not measured).

## Reproduce the evaluation

```bash
# Unit tests (CPU, about 1 s)
python -X utf8 -m unittest discover -s pdf2md_extractor/tests -t .
(cd benchmark_fr_bench_pdf2md && python -X utf8 -m unittest test_fr_bench)

# fr-bench: the dataset (pulsia/fr-bench-pdf2md) is downloaded from Hugging Face on first use
python -X utf8 -m pdf2md_extractor.eval.frbench_gpu --mode pipeline --dry-run   # check without GPU
modal run pdf2md_extractor/eval/frbench_gpu.py::frbench --mode pipeline         # 721 pages + official evaluation
modal run pdf2md_extractor/eval/frbench_gpu.py::frbench --mode lighton          # LightOnOCR-3-4B alone, same settings

# Re-assemble the GPU traces of a run on CPU (no GPU needed)
python -X utf8 -m pdf2md_extractor.eval.trace_replay --run pipeline --tag trace_replay
```

Outputs go to `benchmark_fr_bench_pdf2md/runs/<run_tag>/` (ignored by git). `benchmark_fr_bench_pdf2md/official_eval.py` is the official fr-bench evaluator, copied from its repository with two compatibility changes; `pdf2md_extractor/eval/frbench_eval.py` runs it in parallel and gives identical results per category.

## Repository layout

| Path | Content |
|---|---|
| `pdf2md_extractor/` | pipeline, CPU command line, GPU app (`modal_app.py`), `eval/` runners, `tests/` |
| `pdf2md_extractor/components/` | shared components: layout routing, table chain, cleaning, prompts, document builder |
| `benchmark_fr_bench_pdf2md/` | fr-bench download, official evaluator, baselines (Docling, Qwen3.5-9B) |
| `configs/` | settings recorded in the manifest of the reported run |
| `results/` | metrics and per-test results of the reported runs |
| `docs/` | architecture notes |

## License and credits

Code: Apache License 2.0 (see [LICENSE](LICENSE)). Third-party components and data are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Benchmark: fr-bench-pdf2md (Rigal et al., [arXiv:2602.11960](https://arxiv.org/abs/2602.11960)). Its data is not included in this repository; download it from the original source and follow its terms.
