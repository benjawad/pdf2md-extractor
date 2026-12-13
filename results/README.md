# Results

Metrics of the runs reported in the main README. Run outputs (predictions and GPU traces) are not included, because they contain transcriptions of the benchmark documents.

## fr-bench-pdf2md

| Folder | Run | Notes |
|---|---|---|
| `pipeline` | pdf2md-extractor: GPU run re-assembled on CPU with the native-grid fix | `metrics.json` computed from `test_results.jsonl` (1,778 of 2,318 tests passed); `replay_report_fr.md` compares it with the GPU run |
| `baseline_qwen3.5-9b` | Qwen3.5-9B alone, full page | |
| `baseline_docling` | Docling alone | 705 of 721 pages processed; the 16 others count as failures |

`pipeline/test_results.jsonl` keeps the test id, category, type and result of each test.
