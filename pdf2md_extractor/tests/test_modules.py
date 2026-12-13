"""Tests CPU de pdf2md_extractor (sans GPU, sans Modal, sans réseau).

  .\\.venv\\Scripts\\python.exe -X utf8 -m unittest discover -s pdf2md_extractor/tests -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pdf2md_extractor.anchoring import TextLayerAnchor, markdown_tokens  # noqa: E402
from pdf2md_extractor.coverage import NativeCoverageRescue  # noqa: E402
from pdf2md_extractor.engine import DiskJSONCache, SafeVLMEngine, VLMRequest, derive_seed  # noqa: E402
from pdf2md_extractor.headings import restore_heading_numbering  # noqa: E402
from pdf2md_extractor.manifest import RunManifest  # noqa: E402
from pdf2md_extractor.markdown_fixes import unwrap_multiline_blockquotes  # noqa: E402
from pdf2md_extractor.planning import looks_like_toc_without_folios  # noqa: E402
from pdf2md_extractor.postprocess import TextLayerPostprocessor  # noqa: E402
from pdf2md_extractor.qa import QACollector, Severity, classify_legacy_alert  # noqa: E402
from pdf2md_extractor.routing import PageRouter, PageSignals  # noqa: E402
from pdf2md_extractor.tables_policy import arbitrate, expand_grid, grid_to_cells, parse_html_table, rag_records, to_canonical_html  # noqa: E402
from pdf2md_extractor.text_layer import NativeBlock, NativeTextLayer, NativeWord, fix_spacing_accents, norm_key  # noqa: E402
from pdf2md_extractor.tiling import plan_tiles, stitch_tile_outputs  # noqa: E402


def layer_from_blocks(blocks: list[list[str]], *, page_w: float = 595.0, page_h: float = 842.0, top: float = 100.0,
                      invisible: float = 0.0, image_cov: float = 0.0, gap: float = 3.0) -> NativeTextLayer:
    """Couche synthétique : chaque bloc = liste de lignes ; mots de 10 pt de haut, espacés normalement."""
    words: list[NativeWord] = []
    out_blocks: list[NativeBlock] = []
    y = top
    for bno, lines in enumerate(blocks):
        b = NativeBlock(bno, (72.0, y, 72.0, y))
        for lno, line in enumerate(lines):
            x = 72.0
            for wno, w in enumerate(line.split()):
                nw = NativeWord(x, y, x + 6.0 * len(w), y + 10.0, w, bno, lno, wno)
                words.append(nw)
                b.words.append(nw)
                x += 6.0 * len(w) + gap
            y += 12.0
        xs = [w.x1 for w in b.words] or [72.0]
        b.bbox = (72.0, b.bbox[1], max(xs), y)
        out_blocks.append(b)
        y += 10.0
    words = NativeTextLayer._join_line_break_hyphens(words)
    return NativeTextLayer(words, out_blocks, page_width=page_w, page_height=page_h,
                           invisible_ratio=invisible, image_coverage=image_cov)


PROSE = (
    "Le contrôle par ultrasons permet de détecter les discontinuités internes des soudures "
    "avant la mise en service des équipements sous pression selon la norme applicable"
)


class TestTextLayer(unittest.TestCase):
    def test_spacing_accents_latex(self):
        self.assertEqual(fix_spacing_accents("PR´ESENTATION quantit´es o`u ˆetre fran¸cais"), "PRÉSENTATION quantités où être français")

    def test_norm_key(self):
        self.assertEqual(norm_key("Œuvre’s"), "oeuvre's")

    def test_hyphen_join(self):
        L = layer_from_blocks([["la vérification des chemi-", "nements de câbles est faite"]])
        texts = [w.text for w in L.words]
        self.assertIn("cheminements", texts)
        self.assertTrue(next(w for w in L.words if w.text == "cheminements").joined_hyphen)

    def test_reliability_scan_rejected(self):
        L = layer_from_blocks([PROSE.split(" ")[:20], PROSE.split(" ")[3:]], invisible=1.0)
        L.blocks = [b for b in L.blocks]
        rel = L.reliability(PROSE)
        self.assertFalse(rel.usable_for_anchor)
        self.assertFalse(rel.born_digital)

    def test_reliability_born_digital_ok(self):
        L = layer_from_blocks([[PROSE], [PROSE]])
        rel = L.reliability(PROSE + " " + PROSE)
        self.assertTrue(rel.usable_for_anchor and rel.usable_for_rescue, rel.reasons)


class TestAnchoring(unittest.TestCase):
    def setUp(self):
        self.anchor = TextLayerAnchor()

    def test_word_fix_with_context(self):
        L = layer_from_blocks([[PROSE + " TRANSDEV assure la maintenance des installations depuis longtemps"]])
        md = PROSE + " TRANSDDEV assure la maintenance des installations depuis longtemps"
        res = self.anchor.anchor(md, L, check_reliability=False)
        self.assertTrue(res.applied)
        self.assertIn("TRANSDEV assure", res.text)

    def test_line_break_hyphen_split(self):
        L = layer_from_blocks([[PROSE + " les contrevenants seront sanctionnés par le service compétent de la ville"]])
        md = PROSE + " les contre-  \nvenants seront sanctionnés par le service compétent de la ville"
        res = self.anchor.anchor(md, L, check_reliability=False)
        self.assertIn("contrevenants seront", res.text)

    def test_never_merge_or_split_spaces(self):
        # Couche native avec crénage (« con formes ») et justification (« envigueur ») : on ne touche pas.
        L = layer_from_blocks([[PROSE + " les pièces con formes à la règle envigueur sont acceptées par le client final"]])
        md = PROSE + " les pièces conformes à la règle en vigueur sont acceptées par le client final"
        res = self.anchor.anchor(md, L, check_reliability=False)
        self.assertNotIn("con formes", res.text)
        self.assertNotIn("envigueur", res.text)

    def test_ocr_mixed_case_rejected(self):
        L = layer_from_blocks([[PROSE + " un principe d'acUon partagé par les parties prenantes du projet"]])
        md = PROSE + " un principe d'action partagé par les parties prenantes du projet"
        res = self.anchor.anchor(md, L, check_reliability=False)
        self.assertIn("d'action", res.text)

    def test_protected_latex_and_html(self):
        L = layer_from_blocks([[PROSE + " la vitesse vaut c et la profondeur vaut delta pour la sonde utilisée"]])
        md = PROSE + " la vitesse vaut $c_{L} = 5920$ et la profondeur vaut <b>delta</b> pour la sonde utilisée"
        toks = [t.text for t in markdown_tokens(md)]
        self.assertNotIn("5920", toks)
        res = self.anchor.anchor(md, L, check_reliability=False)
        self.assertIn("$c_{L} = 5920$", res.text)
        self.assertIn("<b>", res.text)

    def test_number_fix_same_length(self):
        L = layer_from_blocks([[PROSE + " départ prévu à 15:55 depuis la gare centrale de la ville"]])
        md = PROSE + " départ prévu à 12:55 depuis la gare centrale de la ville"
        res = self.anchor.anchor(md, L, check_reliability=False)
        self.assertIn("15:55", res.text)

    def test_thread_safety_shared_instance(self):
        # Régression : le vocabulaire natif était stocké sur l'instance partagée entre threads.
        from concurrent.futures import ThreadPoolExecutor
        L1 = layer_from_blocks([[PROSE + " the exhibitors or theirs agents and their partners are welcome here"]])
        md1 = PROSE + " the exhibitors or their agents and their partners are welcome here"
        L2 = layer_from_blocks([[PROSE + " TRANSDEV assure la maintenance des installations depuis longtemps"]])
        md2 = PROSE + " TRANSDDEV assure la maintenance des installations depuis longtemps"
        seq = [self.anchor.anchor(m, L, check_reliability=False).text for m, L in ((md1, L1), (md2, L2))]
        with ThreadPoolExecutor(8) as ex:
            par = list(ex.map(lambda i: self.anchor.anchor(*((md1, L1) if i % 2 == 0 else (md2, L2)), check_reliability=False).text, range(64)))
        self.assertTrue(all(t == seq[i % 2] for i, t in enumerate(par)))
        self.assertIn("their agents", seq[0])  # « their » existe ailleurs dans la page : pas de « correction »

    def test_case_and_accent_surface(self):
        L = layer_from_blocks([[PROSE + " fonction de répartition empirique de l'État pour la période considérée"]])
        md = PROSE + " Fonction de répartition empirique de l'Etat pour la période considérée"
        res = self.anchor.anchor(md, L, check_reliability=False)
        self.assertIn("fonction de répartition", res.text)
        self.assertIn("l'État", res.text)


class TestCoverageRescue(unittest.TestCase):
    def test_inserts_missing_caption_after_previous_block(self):
        caption = "Le système d'endiguement entre Allex et Grâne vu depuis la berge nord"
        L = layer_from_blocks([[PROSE], [caption], ["La suite du texte décrit les travaux réalisés sur la digue principale en aval"]])
        md = PROSE + "\n\nLa suite du texte décrit les travaux réalisés sur la digue principale en aval"
        res = NativeCoverageRescue(skip_margins=False).rescue(md, L, check_reliability=False)
        self.assertTrue(res.applied)
        self.assertLess(res.text.index("endiguement"), res.text.index("La suite"))
        self.assertGreater(res.text.index("endiguement"), res.text.index("applicable"))

    def test_rejects_table_rows_math_and_labels(self):
        L = layer_from_blocks([
            [PROSE],
            ["0,5 Km 88,8 Km 38,0 Km TD D13 292 m 15:26 16:14"],
            ["Prt(t + 1) ≈ 1 PER −rt,t+1 = α × β + γ"],
            ["Janvier", "Février", "Mars", "Avril"],
        ])
        res = NativeCoverageRescue(skip_margins=False).rescue(PROSE, L, check_reliability=False)
        self.assertFalse(res.applied)
        whys = " ".join(r["why"] for r in res.rejected)
        self.assertIn("tableau", whys)

    def test_rejects_polluted_fragments_keeps_short_caption(self):
        L = layer_from_blocks([[PROSE], ["! C. qle Qu ! D. qle Qu"], ["Saints et saintes à Guillos (33)"]])
        res = NativeCoverageRescue(skip_margins=False, min_block_words=5).rescue(PROSE, L, check_reliability=False)
        self.assertIn("Saints et saintes", res.text)
        self.assertNotIn("qle Qu", res.text)

    def test_no_duplicate_when_reworded(self):
        L = layer_from_blocks([[PROSE]])
        md = " ".join(reversed(PROSE.split()))  # mêmes mots, ordre différent : pas de réinsertion
        res = NativeCoverageRescue(skip_margins=False).rescue(md, L, check_reliability=False)
        self.assertFalse(res.applied)


class TestSmallFixes(unittest.TestCase):
    def test_heading_numbering(self):
        L = layer_from_blocks([["8.5. Le Client certifie que les sources utilisées sont libres de droits"]])
        md = "## 8.5 Le Client certifie que les sources utilisées sont libres de droits"
        out, edits = restore_heading_numbering(md, L)
        self.assertTrue(out.startswith("## 8.5. Le Client"))
        self.assertEqual(len(edits), 1)

    def test_unwrap_blockquote_bold(self):
        md = "> **TABLE 4.4 – Performances de localisation des**\n> **architectures entraînées.**\n\nTexte."
        out, n = unwrap_multiline_blockquotes(md)
        self.assertEqual(n, 1)
        self.assertIn("> **TABLE 4.4 – Performances de localisation des architectures entraînées.**", out)

    def test_unwrap_keeps_lists(self):
        md = "> - item un\n> - item deux"
        out, n = unwrap_multiline_blockquotes(md)
        self.assertEqual((out, n), (md, 0))

    def test_toc_without_folios(self):
        toc = "\n".join(f"- 5.{i} Principe du radar et applications" for i in range(1, 12))
        self.assertTrue(looks_like_toc_without_folios(toc))
        toc_f = "\n".join(f"- 5.{i} Principe du radar ........ {100 + i}" for i in range(1, 12))
        self.assertFalse(looks_like_toc_without_folios(toc_f))
        self.assertFalse(looks_like_toc_without_folios("Un paragraphe.\n\nUn autre paragraphe de prose."))

    def test_postprocess_skips_scans(self):
        L = layer_from_blocks([[PROSE], [PROSE]], image_cov=1.0)
        out, rep = TextLayerPostprocessor().process_with_layer(PROSE + " TRANSDDEV", L)
        self.assertEqual(out, PROSE + " TRANSDDEV")
        self.assertEqual(rep.steps[-1]["action"], "skip")


class TestTiling(unittest.TestCase):
    @staticmethod
    def _words(page_w, page_h, glyph_pt):
        ws, y = [], 40.0
        while y < page_h - 40:
            x = 40.0
            while x < page_w - 80:
                ws.append((x, y, x + 30, y + glyph_pt, "mot"))
                x += 34
            y += glyph_pt * 1.3
        return ws

    def test_a4_single(self):
        plan = plan_tiles(595, 842, self._words(595, 842, 9.0))
        self.assertEqual(plan.mode, "single")
        self.assertGreater(plan.effective_dpi, 220)

    def test_a3_tiny_text_rows(self):
        plan = plan_tiles(1191, 842, self._words(1191, 842, 4.0))
        self.assertIn(plan.mode, ("rows", "columns"))
        self.assertGreaterEqual(len(plan.tiles), 2)
        self.assertGreaterEqual(plan.scale_px_per_pt * 4.0, 15.0)

    def test_stitch_dedups_overlap(self):
        a = "Ligne un du texte\nLigne deux du texte\nLigne trois du texte"
        b = "Ligne trois du texte\nLigne quatre du texte"
        out = stitch_tile_outputs([a, b])
        self.assertEqual(out.count("Ligne trois"), 1)
        self.assertIn("Ligne quatre", out)


class TestRoutingQAManifest(unittest.TestCase):
    def test_routing(self):
        r = PageRouter()
        toc = r.plan(PageSignals(1, 595, 842, is_toc=True))
        self.assertEqual(toc.strategy, "toc_path")
        sig = PageSignals(2, 595, 842, words=TestTiling._words(595, 842, 9.0),
                          picture_subtypes=Counter({"flowchart": 1}), picture_bboxes=[(50, 50, 300, 300)],
                          table_bboxes=[(50, 400, 500, 600)])
        p = r.plan(sig)
        self.assertEqual(p.strategy, "fullpage")
        self.assertEqual(p.figure_model, "instruct")
        self.assertEqual(p.table_check, "none")  # désactivé par défaut (fr-bench : 0 réussite sur 10 tests)
        self.assertEqual(PageRouter(native_table_check=True).plan(sig).table_check, "native_grid")

    def test_tables_never_split_in_columns(self):
        # Tableau dense : 4 colonnes de cellules courtes séparées par des « gouttières », glyphes minuscules
        ws = []
        for x0 in (40.0, 180.0, 320.0, 460.0):
            for y in range(30, 820, 6):
                ws.append((x0, float(y), x0 + 60, y + 4.0, "12,5"))
        tiled = plan_tiles(595, 842, ws, target_glyph_px=30.0)
        self.assertNotEqual(tiled.mode, "columns")  # cellules courtes : pas des colonnes de texte
        r = PageRouter(target_glyph_px=30.0)
        p = r.plan(PageSignals(1, 595, 842, words=ws, table_bboxes=[(30, 20, 560, 830)]))
        self.assertEqual(p.strategy, "fullpage")  # tableau sur toute la hauteur : jamais coupé

    def test_prose_columns_still_tiled(self):
        ws = []
        for x0 in (40.0, 310.0):
            for y in range(30, 820, 5):
                for j in range(6):
                    ws.append((x0 + j * 40, float(y), x0 + j * 40 + 35, y + 3.5, "mot"))
        # cible atteinte avec 2 tuiles -> les 2 colonnes de prose (6 mots par ligne) restent découpées en colonnes
        self.assertEqual(plan_tiles(595, 842, ws, target_glyph_px=14.0).mode, "columns")

    def test_qa_repairs_not_blocking(self):
        code, sev = classify_legacy_alert("Tableau p.3 réaligné sur la grille native PyMuPDF")
        self.assertEqual((code, sev), ("table_native_realign", Severity.INFO))
        qa = QACollector()
        qa.add(code, "Tableau p.3 réaligné", page=3)
        self.assertEqual(qa.report().status, "PASS_WITH_REPAIRS")
        qa.add("truncation", "p.4 tronquée", page=4)
        self.assertEqual(qa.report().status, "QUARANTINE")

    def test_manifest_label(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "a.py").write_text("x = 1", encoding="utf-8")
            m1 = RunManifest.build(pipeline_version="10.0.0", text_model="lightonai/LightOnOCR-3-4B", figure_model=None,
                                   settings={"dpi": 400}, package_dirs=[Path(d)])
            (Path(d) / "a.py").write_text("x = 2", encoding="utf-8")
            m2 = RunManifest.build(pipeline_version="10.0.0", text_model="lightonai/LightOnOCR-3-4B", figure_model=None,
                                   settings={"dpi": 400}, package_dirs=[Path(d)])
        self.assertIn("LightOnOCR-3-4B", m1.label)
        self.assertNotEqual(m1.identity, m2.identity)  # le code a changé : nouvelle identité, nouveau cache


class _FakeEngine:
    """Moteur vLLM factice : rend les sorties dans le désordre et laisse une orpheline d'un lot précédent."""

    def __init__(self):
        self.queue: list[tuple[str, str]] = [("orphan-1", "texte d'une autre page")]

    def add_request(self, request_id, prompt, params):
        self.queue.append((request_id, f"sortie de {request_id}"))

    def has_unfinished_requests(self):
        return bool(self.queue)

    def step(self):
        out = [SimpleNamespace(request_id=rid, finished=True, outputs=[SimpleNamespace(text=t, finish_reason="stop")])
               for rid, t in reversed(self.queue)]
        self.queue = []
        return out

    def abort_request(self, ids):
        self.queue = [q for q in self.queue if q[0] not in ids]


class _Img:
    def __init__(self, k):
        self.k = k

    def save(self, buf, format="PNG", optimize=False):
        buf.write(f"img{self.k}".encode())


class TestEngine(unittest.TestCase):
    def test_outputs_matched_by_id_and_orphan_drained(self):
        llm = SimpleNamespace(llm_engine=_FakeEngine())
        logs: list[str] = []
        eng = SafeVLMEngine(llm, sampling_factory=lambda **kw: kw, log=logs.append)
        reqs = [VLMRequest(_Img(i), "p") for i in range(3)]
        res = eng.run(reqs)
        self.assertEqual([r.text for r in res], [f"sortie de {q.request_id}" for q in reqs])
        self.assertTrue(any("orpheline" in m for m in logs))

    def test_seed_deterministic_and_cache(self):
        self.assertEqual(derive_seed("h", "p", 1), derive_seed("h", "p", 1))
        self.assertNotEqual(derive_seed("h", "p", 1), derive_seed("h", "p", 2))
        with tempfile.TemporaryDirectory() as d:
            cache = DiskJSONCache(d)
            llm = SimpleNamespace(llm_engine=_FakeEngine())
            eng = SafeVLMEngine(llm, sampling_factory=lambda **kw: kw, cache=cache, identity="test", log=lambda m: None)
            first = eng.run([VLMRequest(_Img(7), "p")])[0]
            second = eng.run([VLMRequest(_Img(7), "p")])[0]
            self.assertTrue(second.from_cache)
            self.assertEqual(first.text, second.text)


class TestTables(unittest.TestCase):
    HTML = ("<table><tr><th>Pré-entraînement</th><th>Base</th><th>mAP</th></tr>"
            "<tr><td rowspan=\"2\">Direct</td><td>A</td><td>0.64</td></tr><tr><td>B</td><td>0.30</td></tr></table>")

    def test_expand_and_roundtrip(self):
        rows = parse_html_table(self.HTML)
        grid = expand_grid(rows)
        self.assertEqual(grid[2], ["Direct", "B", "0.30"])
        html = to_canonical_html(grid_to_cells(grid))
        self.assertIn('rowspan="2"', html)

    def test_rag_records(self):
        recs = rag_records(parse_html_table(self.HTML), caption="Tableau 4.4")
        self.assertEqual(recs[1], "[Tableau 4.4] Pré-entraînement : Direct ; Base : B ; mAP : 0.30")

    def test_arbitrate_moved_value(self):
        vlm = parse_html_table("<table><tr><th>a</th><th>b</th></tr><tr><td>1.5</td><td>2.5</td></tr><tr><td>3.5</td><td>4.5</td></tr></table>")
        native = [["a", "b"], ["1.5", "2.5"], ["4.5", "3.5"]]
        self.assertEqual(arbitrate(vlm, native).use, "native")
        self.assertEqual(arbitrate(vlm, [["a", "b"], ["1.5", "2.5"], ["3.5", "4.5"]]).use, "vlm")


def _synthetic_pdf(text: str = PROSE, *, w: float = 595.0, h: float = 842.0):
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=w, height=h)
    page.insert_textbox(pymupdf.Rect(60, 60, w - 60, h - 60), text, fontsize=10)
    return doc


class TestBenchTooling(unittest.TestCase):
    def test_lighton_plan_and_rendering_5mp(self):
        from pdf2md_extractor.eval.frbench_gpu import lighton_plan
        from pdf2md_extractor.planning import render_plan_images

        doc = _synthetic_pdf()
        plan = lighton_plan(doc[0].rect.width, doc[0].rect.height)
        imgs = render_plan_images(doc[0], plan)
        self.assertEqual(len(imgs), 1)
        self.assertLessEqual(imgs[0].width * imgs[0].height, 5_000_000)
        self.assertAlmostEqual(imgs[0].width / imgs[0].height, 595 / 842, places=2)

    def test_tiles_rendering(self):
        from pdf2md_extractor.planning import render_plan_images

        doc = _synthetic_pdf()
        plan = {"tiles": {"mode": "rows", "scale_px_per_pt": 2.0, "tiles": [
            {"x0": 0, "y0": 0, "x1": 595, "y1": 430}, {"x0": 0, "y0": 410, "x1": 595, "y1": 842}]}}
        imgs = render_plan_images(doc[0], plan)
        self.assertEqual([im.width for im in imgs], [1190, 1190])

    def test_finalize_page_postprocess_and_qa(self):
        from pdf2md_extractor.assemble import finalize_page
        from pdf2md_extractor.routing import PagePlan

        text = PROSE + " TRANSDEV assure la maintenance des installations depuis longtemps. " + PROSE
        doc = _synthetic_pdf(text)
        plan = PagePlan(1, "fullpage", None, None, postprocess=True, table_check="none")
        qa = QACollector()
        raw = {"text": text.replace("TRANSDEV", "TRANSDDEV"), "finish_reasons": ["length"], "n_tiles": 1}
        md, trace = finalize_page(doc[0], plan, raw, qa=qa, post=TextLayerPostprocessor())
        self.assertIn("TRANSDEV assure", md)
        self.assertEqual(qa.report().status, "QUARANTINE")  # troncature = bloquant
        native = finalize_page(doc[0], PagePlan(1, "native_text", None, None), None, qa=QACollector())[0]
        self.assertIn("ultrasons", native)

    def test_run_batches_bounded_and_resilient(self):
        from pdf2md_extractor.eval.frbench_gpu import _run_batches

        class _Fut:
            def __init__(self, items, fail):
                self.items, self.fail = items, fail

            def get(self):
                if self.fail:
                    raise RuntimeError("conteneur perdu")
                return [[{"page_no": 1, "text": f"ok-{i}"}] for i, _ in enumerate(self.items)]

        class _Reader:
            calls = 0

            class read_many:  # noqa: N801 - imite l'API Modal `.spawn`
                @staticmethod
                def spawn(items):
                    _Reader.calls += 1
                    return _Fut(items, fail=_Reader.calls == 2)

        payloads = {f"k{i}": (b"", [{}]) for i in range(10)}
        logs: list[str] = []
        out = _run_batches(_Reader, payloads, batch_size=4, parallel=2, log=logs.append)
        self.assertEqual(len(out), 6)  # le 2e lot (4 pages) a échoué : repris au prochain lancement
        self.assertTrue(any("ERREUR" in m for m in logs))


class TestRunFixes(unittest.TestCase):
    """Régressions trouvées sur le premier run Modal fr-bench (2026-12-10)."""

    def test_tiling_never_inverted_on_dense_page(self):
        # Page dense sans blanc pleine largeur : deux colonnes aux lignes décalées (cas Parcoursup p.10)
        ws = []
        for col, x0 in ((0, 20.0), (1, 215.0)):
            y = 10.0 + 3.0 * col
            while y < 585:
                ws.append((x0, y, x0 + 180, y + 4.5, "mot"))
                y += 5.0
        plan = plan_tiles(420, 595, ws, target_glyph_px=40.0)
        for t in plan.tiles:
            self.assertLess(t.y0, t.y1)
        ys = [t.y0 for t in plan.tiles]
        self.assertEqual(ys, sorted(ys))

    def test_no_useless_bottom_sliver(self):
        ws = [(40.0, y, 500.0, y + 5.0, "mot") for y in range(20, 800, 6)] + [(40.0, 815.0, 500.0, 820.0, "fin")]
        plan = plan_tiles(595, 842, ws, target_glyph_px=40.0)
        self.assertEqual(plan.mode, "rows")
        ideal = 842 / len(plan.tiles)
        for t in plan.tiles:  # ancien découpage : bandes « 0–804 + 777–842 » (une quasi-page + un liseré inutile)
            self.assertGreater(t.y1 - t.y0, 0.5 * ideal)

    def test_render_skips_degenerate_tile(self):
        from pdf2md_extractor.planning import render_plan_images

        doc = _synthetic_pdf()
        plan = {"tiles": {"mode": "rows", "scale_px_per_pt": 2.0, "tiles": [{"x0": 0, "y0": 568, "x1": 595, "y1": 207}]}}
        imgs = render_plan_images(doc[0], plan)
        self.assertEqual(len(imgs), 1)  # tuile inversée ignorée -> repli pleine page
        self.assertGreater(imgs[0].width * imgs[0].height, 1_000_000)

    def test_figure_boxes_and_placeholders(self):
        from pdf2md_extractor.figure_pass import PLACEHOLDER_RE, figure_boxes_from_grounding, insert_figures

        raw = "![title](50,20,950,60) Rapport\n![image](100,300,900,700)\n![text](50,720,950,980) Suite du texte"
        boxes = figure_boxes_from_grounding(raw, 595, 842)
        self.assertEqual(len(boxes), 1)
        x0, y0, x1, y1 = boxes[0]
        self.assertAlmostEqual(x0, 59.5 - 0.015 * 595, places=1)
        self.assertAlmostEqual(y1, 589.4 + 0.015 * 842, places=1)
        self.assertIsNone(PLACEHOLDER_RE.search("![image](100,300,900,700)"))
        md = "a\n\n![image](image_1.png)\n\nb\n\n![image](image_2.png)\n\nc"
        out, used = insert_figures(md, ["- **Légende** : Bagasse, Coques de noix de coco"])
        self.assertIn("Coques de noix de coco", out)
        self.assertNotIn("image_2.png", out)
        self.assertEqual(used, 1)

    def test_figure_boxes_pixel_coordinates(self):
        from pdf2md_extractor.figure_pass import figure_boxes_from_grounding

        boxes = figure_boxes_from_grounding("![image](400,600,1600,1400)", 595, 842, image_px=[2000, 2830], margin=0.0)
        self.assertAlmostEqual(boxes[0][0], 119.0, places=0)
        self.assertAlmostEqual(boxes[0][3], 1400 / 2830 * 842, places=0)

    def test_run_figure_pass_with_fake_reader(self):
        from pdf2md_extractor.figure_pass import run_figure_pass

        raw_pdf = _synthetic_pdf().tobytes()
        calls = []

        def fake_call(payloads):
            calls.append(payloads)
            out = {}
            for k, (_raw, plans) in payloads.items():
                res = []
                for pl in plans:
                    if pl["strategy"] == "figure_locate":
                        res.append({"page_no": pl["page_no"], "tile_texts": ["![image](100,300,900,700)"], "image_px": [1879, 2659]})
                    else:
                        res.append({"page_no": pl["page_no"], "tile_texts": ["Coques de noix de coco ; Charbon de bois"] * len(pl["tiles"]["tiles"])})
                out[k] = res
            return out

        got = run_figure_pass(fake_call, {"doc": {"raw": raw_pdf, "pages": [1]}}, log=lambda m: None)
        self.assertEqual(len(calls), 2)  # localiser puis lire
        self.assertEqual(calls[1]["doc"][1][0]["render"], "figure")
        self.assertIn("Coques de noix de coco", got[("doc", 1)][0])

    def test_plan_change_detection(self):
        from pdf2md_extractor.eval.frbench_gpu import _plan_changed

        plan = [{"strategy": "tiled", "tiles": {"tiles": [{"x0": 0, "y0": 0, "x1": 420, "y1": 108.0}]}}]
        with tempfile.TemporaryDirectory() as d:
            dj = Path(d) / "k.json"
            dj.write_text(json.dumps({"trace": {"plans": plan}}), encoding="utf-8")
            self.assertFalse(_plan_changed(dj, plan))
            moved = [{"strategy": "tiled", "tiles": {"tiles": [{"x0": 0, "y0": 568, "x1": 420, "y1": 207}]}}]
            self.assertTrue(_plan_changed(dj, moved))
            self.assertTrue(_plan_changed(Path(d) / "absent.json", plan))
            # tableau remplacé par la grille native alors que le contrôle est désormais coupé -> à relire
            dj.write_text(json.dumps({"trace": {"plans": plan, "last_page_trace": {"tables": [{"use": "native"}]}}}), encoding="utf-8")
            self.assertTrue(_plan_changed(dj, [{**plan[0], "table_check": "none"}]))
            self.assertFalse(_plan_changed(dj, [{**plan[0], "table_check": "native_grid"}]))


if __name__ == "__main__":
    unittest.main()
