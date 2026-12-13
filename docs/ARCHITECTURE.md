# Architecture

The pipeline follows one rule: let a strong page reader (LightOnOCR-3-4B) read the whole page, then use smaller, specialised components only where they are known to help: re-reading at a better resolution, checking against the PDF's own text layer, and structuring the result.

## Where the code runs

| Part | Where | Files |
|---|---|---|
| Page planning, assembly, Markdown steps, document record | CPU (local or inside Modal) | `pipeline.py`, `assemble.py`, `post_steps.py`, `structure.py`, `qa.py` |
| Full-page and crop reading with LightOnOCR-3-4B (vLLM) | GPU, Modal L40S | `modal_app.py` (`LightOnReader`) |
| Layout and table detection with Docling | CPU inside the Modal image | `docling_layout.py` |
| fr-bench runner and evaluation | Modal + CPU | `eval/frbench_gpu.py`, `eval/frbench_eval.py` |

`pipeline.assemble_page` is shared by the document pipeline (`modal_app.main`) and the fr-bench runner, so what is measured is exactly what runs on a user's PDF.

## Chain for one page

1. **Plan** (`planning`, `routing`, `tiling`). Each page is rendered at about 5 MP. When the smallest glyphs would be under 22 px, the page is split into tiles instead.
2. **Read** the full page with LightOnOCR-3-4B.
3. **Repair** (`repair`). A page whose output is truncated or loops is re-read in two horizontal bands.
4. **Tables** (`docling_layout`, `table_pass`, `table_merge`, `tables_policy`). Docling finds table regions, from the native text on born-digital pages or with RapidOCR + TableFormer on scans. Each table is re-read on a 300 DPI crop and cleaned by the table chain in `components/tables.py`.
5. **Text layer checks** (`postprocess`, `anchoring`, `coverage`, `text_layer`). On born-digital pages the output is aligned with the PDF text layer: words are re-anchored, missing blocks are recovered, spacing and accents are fixed.
6. **Markdown steps** (`post_steps.STEP_ORDER`), in this order:
   - `hygiene`: clean-up, and removal of a running header read as a heading;
   - `tables`: arbitrate each table between the crop read and the full-page read (`table_merge`, policy `"verified"`);
   - `figures`: keep text printed in figures as text, put generated descriptions in `<description>` tags (`figure_policy`);
   - `mdtables`: convert malformed pipe tables to HTML (`markdown_tables`);
   - `norms`: restore standard codes the reader dropped, from the text layer (`norms`);
   - `equations`: normalise spacing runs and restore right-aligned equation numbers as `\tag{n}` (`equations`).
7. **Document record** (`structure`, `qa`, `components/document_builder.py`). Typed blocks with bounding boxes, sections and metadata, checked by quality gates.

The optional figure pass (`figure_pass`, Qwen3.5-9B) reads figures a second time. It is off by default and was off in the reported run.

## Settings

`pipeline.PipelineSettings` holds the switches used for ablations:

| Setting | Default | Effect |
|---|---|---|
| `tables` | `True` | Docling + crop re-reading of tables |
| `repair` | `True` | band re-reading of truncated or looping pages |
| `figure_mode` | `"tagged"` | how figure text and descriptions are written |
| `table_policy` | `"verified"` | how the crop table and the full-page table are arbitrated |
| `steps` | all six | which Markdown steps run |
| `structure` | `True` | build the document record |

`table_pass.NATIVE_GRID_OVERRIDE` is `False`: forcing the table grid from the native text layer lost more tests than it won on fr-bench, so it is disabled. It can be turned back on for an ablation.

## Components

`pdf2md_extractor/components/` holds the parts the pipeline shares with its first application on technical documents: layout routing (`layout_router`), crop building (`crop_builder`), the table cleaning chain (`tables`), text cleaning (`cleaning`), figure helpers (`figures`), prompts, the document builder and the Modal image definition (`config`).

## Measuring a change without a GPU

Each GPU run writes per-page traces (raw reads, crops, Docling regions). `eval/trace_replay.py` re-runs the CPU assembly on those traces, so a change to assembly or Markdown steps can be measured on all 721 pages without calling the GPU again. Before any change, the replay reproduces the run's 721 predictions exactly.
