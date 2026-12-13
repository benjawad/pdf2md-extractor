"""Tests des étapes du pipeline (CPU, PDF synthétiques).

  python -X utf8 -m unittest discover -s pdf2md_extractor/tests -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pymupdf  # noqa: E402

from pdf2md_extractor.equations import normalize_spacing_runs, restore_equation_numbers  # noqa: E402
from pdf2md_extractor.figure_policy import apply_figure_policy, hygiene, verified_values  # noqa: E402
from pdf2md_extractor.markdown_tables import repair_pipe_tables  # noqa: E402
from pdf2md_extractor.repair import band_plan, choose, fullpage_loop  # noqa: E402
from pdf2md_extractor.running_headers import drop_running_header_heading  # noqa: E402
from pdf2md_extractor.table_merge import merge_page_tables, shape  # noqa: E402

pymupdf.TOOLS.mupdf_display_errors(False)
B = chr(92)


def _page(lines: list[tuple[float, float, str]], w: float = 595, h: float = 842):
    doc = pymupdf.open()
    page = doc.new_page(width=w, height=h)
    for x, y, txt in lines:
        page.insert_text((x, y), txt, fontsize=10)
    return doc, page


FULL_T = "<table><tr><th>Var</th><th>Moy</th></tr><tr><td>Age</td><td>43</td></tr></table>"
CROP_T = "<table><tr><th>Var</th><th>Moy</th><th>ET</th></tr><tr><td>Age</td><td>43</td><td>9,3</td></tr><tr><td>Anc</td><td>15</td><td>7,7</td></tr></table>"


class TableMergeTests(unittest.TestCase):
    def test_crop_replaces_matched_fullpage_table(self):
        md = f"Titre\n\n{FULL_T}\n\nFin"
        out, dec = merge_page_tables(md, [{"html": CROP_T, "bbox": (0, 0, 10, 10)}])
        self.assertIn("9,3", out)
        self.assertNotIn(FULL_T, out)
        self.assertEqual(dec[0].use, "crop")

    def test_degenerate_crop_keeps_fullpage(self):
        md = f"{CROP_T}"
        out, dec = merge_page_tables(md, [{"html": "<table><tr><td>Var Moy ET Age</td></tr></table>", "bbox": (0, 0, 1, 1)}])
        self.assertEqual(out, md)
        self.assertEqual(dec[0].use, "fullpage")

    def test_table_output_as_text_is_replaced(self):
        md = "Intro du document.\n\nVar Moy ET\nAge 43 9,3\nAnc 15 7,7\n\nConclusion."
        out, dec = merge_page_tables(md, [{"html": CROP_T, "bbox": (0, 0, 1, 1)}])
        self.assertEqual(dec[0].use, "inserted")
        self.assertIn("<table>", out)
        self.assertIn("Conclusion.", out)

    def test_fragment_of_same_table_removed(self):
        md = f"| Var | Moy |\n| Age | 43 |\n\n{FULL_T}"
        out, dec = merge_page_tables(md, [{"html": CROP_T, "bbox": (0, 0, 1, 1)}])
        self.assertTrue(any(d.use == "fragment_removed" for d in dec))
        self.assertEqual(out.count("<table>"), 1)

    def test_shape(self):
        self.assertEqual(shape(CROP_T)[:2], (3, 3))


class FigurePolicyTests(unittest.TestCase):
    FICHE = ("Texte avant.\n\n- **Type** : Graphique (bar) : Production 2010\n- **Légende** : Bois, Charbon\n"
             "- **Valeurs lues sur la courbe (estimées par le modèle, non vérifiées)** : Bois : 35, 99 ; 0.2 : 0.0, 0.0 ; Note : source INSEE\n"
             "- **Synthèse (générée, non vérifiée)** : bar chart of production\n\nTexte après.")

    def test_tagged_separates_printed_and_generated(self):
        md, st = apply_figure_policy(self.FICHE, "tagged", native_text="Bois 35 Charbon")
        printed = md.split("<description>")[0]
        self.assertIn("Production 2010", printed)
        self.assertIn("Bois : 35", printed)
        self.assertNotIn("99", printed)        # nombre absent de la couche native : hors texte imprimé
        self.assertNotIn("0.2 : 0.0", printed)  # série « repère d'axe : valeurs estimées » : hors texte imprimé
        self.assertIn("Note : source INSEE", printed)
        self.assertIn("bar chart of production", md.split("<description>")[1])
        self.assertEqual(st[0]["status"], "generated_unverified")

    def test_verified_values_numeric_label_dropped(self):
        self.assertEqual(verified_values("0.0 : 0.0, 0.0 ; 0.2 : 0.1", {"0"}), "")

    def test_hygiene_keeps_checkboxes(self):
        md = "<td>- **Type** : Schéma technique\n- **Valeurs / repères clés** : 5011</td> ☐ oui 😊"
        out = hygiene(md)
        self.assertIn("<td>5011</td>", out)
        self.assertIn("☐", out)
        self.assertNotIn("😊", out)


class MarkdownTablesTests(unittest.TestCase):
    def test_malformed_converted(self):
        out, n = repair_pipe_tables("| a | 1 |\n| b | 2 |")
        self.assertEqual(n, 1)
        self.assertIn("<td>a</td><td>1</td>", out)

    def test_wellformed_untouched(self):
        md = "| a | b |\n| --- | --- |\n| 1 | 2 |"
        self.assertEqual(repair_pipe_tables(md), (md, 0))


class EquationTests(unittest.TestCase):
    def test_tags_restored_when_unambiguous(self):
        doc, page = _page([(200, 100, "E = mc2"), (500, 100, "(5.3)"), (200, 200, "F = ma"), (500, 200, "(5.4)")])
        md = "$$\nE = mc^2\n$$\n\ntexte\n\n$$F = ma$$"
        out, n = restore_equation_numbers(md, page)
        self.assertEqual(n, 2)
        self.assertIn(B + "tag{5.3}", out)
        self.assertIn(B + "tag{5.4}", out)

    def test_ambiguous_untouched(self):
        doc, page = _page([(200, 100, "E = mc2"), (500, 100, "(1)")])
        md = "$$a$$\n\n$$b$$"
        self.assertEqual(restore_equation_numbers(md, page), (md, 0))

    def test_inline_citation_not_a_tag(self):
        doc, page = _page([(60, 100, "voir la référence (1)")])
        self.assertEqual(restore_equation_numbers("$$a$$", page), ("$$a$$", 0))

    def test_spacing_runs(self):
        out, n = normalize_spacing_runs("x " + B + "quad " + B + "quad " + B + "quad y")
        self.assertEqual(n, 1)
        self.assertIn(B + "qquad", out)


class NormsTests(unittest.TestCase):
    def test_missing_norm_reinserted(self):
        from pdf2md_extractor.norms import rescue_missing_norms

        lines = [(60, 80 + 14 * i, f"Paragraphe de texte courant numéro {i} sur les essais non destructifs.") for i in range(12)]
        lines += [(60, 300, "NF EN 583-1 (A 09-340-1) Essais non destructifs - Ultrasons - Partie 1 : Principes"),
                  (60, 314, "NF EN 583-3 (A 09-340-3) Essais non destructifs - Ultrasons - Partie 3 : Transmission")]
        doc, page = _page(lines)
        md = "\n\n".join(t for _, _, t in lines[:12]) + "\n\n" + lines[13][2]
        out, codes = rescue_missing_norms(md, page)
        self.assertIn("NF EN 583-1", codes)  # (+ l'indice AFNOR « A 09-340-1 », manquant lui aussi)
        self.assertIn("NF EN 583-1", out)
        self.assertEqual(out.count("NF EN 583-3"), 1)


class RepairTests(unittest.TestCase):
    def test_loop_detection(self):
        self.assertTrue(fullpage_loop("intro " + "ils sont jeunes, " * 80))
        self.assertFalse(fullpage_loop("<tr>\n<td></td>\n</tr>\n" * 200 + "fin du texte normal"))

    def test_choose_only_when_fixed(self):
        orig = {"text": "a " * 50, "finish_reasons": ["length"]}
        redo_ok = {"text": "b " * 40, "finish_reasons": ["stop", "stop"]}
        redo_bad = {"text": "c " * 90, "finish_reasons": ["length"]}
        self.assertTrue(choose(orig, redo_ok)[0].get("reread"))
        self.assertIs(choose(orig, redo_bad)[0], orig)

    def test_band_plan(self):
        p = band_plan({"page_no": 1, "strategy": "fullpage"}, 595, 842)
        t = p["tiles"]["tiles"]
        self.assertEqual(len(t), 2)
        self.assertLess(t[1]["y0"], t[0]["y1"])  # recouvrement
        self.assertEqual(p["repetition_penalty"], 1.05)


class RunningHeaderTests(unittest.TestCase):
    def test_duplicate_top_heading_dropped(self):
        md = "# 3.5. CONCLUSION\n\n### 3.4.2 Exemples\n\ntexte\n\n## 3.5 Conclusion\n\nfin"
        out, d = drop_running_header_heading(md)
        self.assertTrue(d)
        self.assertTrue(out.startswith("### 3.4.2"))

    def test_single_heading_kept(self):
        md = "# Titre\n\ntexte"
        self.assertEqual(drop_running_header_heading(md), (md, False))


class StructureTests(unittest.TestCase):
    def test_document_record_built_with_builder(self):
        from pdf2md_extractor.structure import build_document_record, page_raw_blocks

        lines = [(60, 80, "Introduction générale"), (60, 110, "Le contrôle par ultrasons utilise des ondes mécaniques."),
                 (60, 125, "Les traducteurs émettent et reçoivent les signaux.")]
        doc, page = _page(lines)
        md = ("# Introduction générale\n\nLe contrôle par ultrasons utilise des ondes mécaniques. "
              "Les traducteurs émettent et reçoivent les signaux.\n\n" + CROP_T + "\n\n$$E = mc^2$$")
        blocks = page_raw_blocks(md, page, page_no=1, crops=[{"html": CROP_T, "bbox": (50, 200, 300, 260)}])
        kinds = [b["kind"] for b in blocks]
        self.assertIn("table", kinds)
        self.assertIn("formula", kinds)
        tbl = blocks[kinds.index("table")]
        self.assertEqual(tbl["extraction_meta"]["bbox_source"], "docling_table")
        self.assertIn("| ---", tbl["content"])
        txt = next(b for b in blocks if b["kind"] == "text" and "ultrasons" in b["content"])
        self.assertEqual(txt["extraction_meta"]["bbox_source"], "native_words")
        rec, rag_md, qa = build_document_record("t.pdf", doc, [{"page_no": 1, "md": md, "strategy": "fullpage", "crops": [], "born_digital": True}])
        self.assertIn(qa["status"], ("PASS", "WARN", "QUARANTINE"))
        self.assertTrue(rec["pages"][0]["blocks"])


if __name__ == "__main__":
    unittest.main()
