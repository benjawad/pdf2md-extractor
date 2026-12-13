# Third-party notices

## Code included in this repository

### fr-bench-pdf2md official evaluator

`benchmark_fr_bench_pdf2md/official_eval.py` is a copy of the official evaluator of fr-bench-pdf2md, from https://github.com/ld-lab-pulsia/benchpdf2md, released under the MIT License. Changes: compatibility with `html-to-markdown` 1.x and 3.x, and an inlined `md_tables_to_html` to avoid the `vlmparse` dependency. The upstream file states that it is adapted from the olmOCR benchmark tests (https://github.com/allenai/olmocr, Apache License 2.0).

MIT License, copyright the benchpdf2md authors (see the LICENSE file of the upstream repository):

> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Models (downloaded at run time, not included)

| Model | License |
|---|---|
| [lightonai/LightOnOCR-3-4B](https://huggingface.co/lightonai/LightOnOCR-3-4B) | Apache License 2.0 |
| [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | Apache License 2.0 |
| Docling layout and TableFormer models | see https://github.com/docling-project/docling |

## Benchmark data (downloaded at run time, not included)

- **fr-bench-pdf2md** (Hugging Face `pulsia/fr-bench-pdf2md`). Part of its pages come from Gallica (BnF), whose terms allow free non-commercial reuse with attribution; commercial reuse needs a licence from the BnF.

Test identifiers in `results/` contain the file names of benchmark pages, but no page content.
