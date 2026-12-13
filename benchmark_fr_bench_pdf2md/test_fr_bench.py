"""Tests unitaires pour `benchmark_fr_bench_pdf2md` (évaluateur officiel MIT, exporteur et rapport)."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate_fr_bench import evaluate_predictions, load_fr_bench_dataset
from official_eval import BaselineTest, TextOrderTest, TextPresenceTest, load_single_test


class TestFrBenchOfficialEval(unittest.TestCase):
    def test_load_single_test_and_presence_order_baseline(self):
        sample_row = {
            "pdf": "Bilan premier semestre S1 2025_page10.pdf",
            "page": 0,
            "id": "sample_present_1",
            "type": "present",
            "max_diffs": 0,
            "alphanum": False,
            "unidecode": True,
            "ignore_newlines": True,
            "category": "graphics",
            "text": "Disponibilité historique (2010-2019)",
            "case_sensitive": True,
        }
        t = load_single_test(sample_row)
        self.assertIsInstance(t, TextPresenceTest)
        passed, expl, _ = t.run("- **Type** : Graphique\n- **Légende** : Disponibilité historique (2010-2019)")
        self.assertTrue(passed, expl)

        order_t = TextOrderTest(
            pdf="p.pdf",
            page=0,
            id="ord_1",
            category="multicolumn",
            before="Première colonne du texte",
            after="Deuxième colonne suivante",
        )
        ok_ord, _, _ = order_t.run("Première colonne du texte\n\nDeuxième colonne suivante")
        self.assertTrue(ok_ord)
        bad_ord, _, _ = order_t.run("Deuxième colonne suivante\n\nPremière colonne du texte")
        self.assertFalse(bad_ord)

        base_t = BaselineTest(pdf="p.pdf", page=0, id="base_1", category="baseline")
        ok_b, _, _ = base_t.run("Document français technique contenant suffisamment de texte valide.")
        self.assertTrue(ok_b)
        bad_b, _, _ = base_t.run("   ")
        self.assertFalse(bad_b)

    def test_end_to_end_dataset_loading_and_report_generation(self):
        with tempfile.TemporaryDirectory() as tmpd:
            root = Path(tmpd)
            page_dir = root / "pdfs" / "charts" / "doc_p1"
            page_dir.mkdir(parents=True)
            pdf_file = page_dir / "doc_p1.pdf"
            pdf_file.write_bytes(b"%PDF-1.4\n")
            (page_dir / "metadata.json").write_text(json.dumps({"pdf": "doc_p1.pdf", "page": 0}), encoding="utf-8")
            (page_dir / "tests_graphics.jsonl").write_text(
                json.dumps(
                    {
                        "pdf": "doc_p1.pdf",
                        "page": 0,
                        "id": "t1",
                        "type": "present",
                        "category": "graphics",
                        "text": "Disponibilité historique",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            pages_meta, test_rows = load_fr_bench_dataset(root)
            self.assertEqual(len(pages_meta), 1)
            self.assertEqual(len(test_rows), 1)

            pred_md = root / "pred_doc_p1.md"
            pred_md.write_text("- **Type** : Graphique\n- **Légende** : Disponibilité historique (2010-2019)\n", encoding="utf-8")

            report_path, metrics = evaluate_predictions(
                test_rows=test_rows,
                predictions_by_pdf={str(pdf_file): pred_md},
                output_dir=root / "eval_out",
                total_time_s=1.8,
                num_workers=2,
            )
            self.assertTrue(report_path.is_file())
            self.assertEqual(metrics["avg_result"], 1.0)
            self.assertEqual(metrics["by_category"]["graphics"]["mean"], 1.0)
            self.assertEqual(metrics["by_category"]["baseline"]["mean"], 1.0)
            report_txt = report_path.read_text(encoding="utf-8")
            self.assertIn("Positionnement face au leaderboard officiel", report_txt)
            self.assertIn("gemini-3-pro-preview", report_txt)


class TestBaselineScripts(unittest.TestCase):
    def test_qwen9b_and_docling_baseline_modules_load_and_helpers(self):
        import os

        tmp_cfg = Path(tempfile.gettempdir()) / "_frbench_empty_modal.toml"
        if not tmp_cfg.exists():
            tmp_cfg.write_text("", encoding="utf-8")
        os.environ.setdefault("MODAL_CONFIG_PATH", str(tmp_cfg))

        import run_baseline_docling as b_doc
        import run_baseline_qwen9b as b_qwen

        # Vérifie que les workers Modal sont bien construits sans erreur de type/paramètre
        q_cls = b_qwen.Qwen9BBaselineWorker._get_user_cls()
        self.assertEqual(q_cls.max_num_seqs.default, 32)
        self.assertEqual(q_cls.gpu_memory_utilization_pct.default, 90)

        d_cls = b_doc.DoclingBaselineWorker._get_user_cls()
        self.assertEqual(d_cls.ocr_mode.default, "auto")
        self.assertEqual(d_cls.table_mode.default, "accurate")

        # Vérifie le nettoyage de fence externe Qwen9B
        self.assertEqual(
            b_qwen.strip_outer_markdown_fence("```markdown\n# Titre\nTexte\n```"),
            "# Titre\nTexte",
        )
        self.assertEqual(b_qwen.strip_outer_markdown_fence("Texte brut"), "Texte brut")

        # Vérifie le parsing des arguments CLI
        q_args = b_qwen.build_arg_parser().parse_args(["--workers", "2", "--batch-size", "16", "--limit", "20"])
        self.assertEqual((q_args.workers, q_args.batch_size, q_args.limit), (2, 16, 20))
        d_args = b_doc.build_arg_parser().parse_args(["--workers", "6", "--ocr-mode", "force", "--table-mode", "fast"])
        self.assertEqual((d_args.workers, d_args.ocr_mode, d_args.table_mode), (6, "force", "fast"))

        # Vérifie le rendu PyMuPDF sur un vrai PDF minimal créé à la volée
        import fitz

        pdf_doc = fitz.open()
        page = pdf_doc.new_page(width=400, height=500)
        page.insert_text((40, 80), "Baseline test fr-bench-pdf2md")
        pdf_bytes = pdf_doc.tobytes()
        pdf_doc.close()

        img = b_qwen.render_pdf_first_page_rgb(pdf_bytes, dpi=150, max_dim=1200)
        self.assertGreater(img.width, 100)
        self.assertLessEqual(max(img.width, img.height), 1200)


if __name__ == "__main__":
    unittest.main()
