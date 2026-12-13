"""Passe figures : remplacer les `![image](…)` de la transcription pleine page par le texte des figures.

Constat (run fr-bench, 2026-12-10) : en mode « transcription », LightOnOCR-3 remplace chaque figure par
`![image](image_1.png)` sans en lire le texte. Sur les pages lues, graphics tombe à 36,3 % (72,2 % avec une lecture sur crop) :
90 des 91 pages en échec contiennent ce marqueur. Relire chaque figure recadrée en mode `grounding`
(étiquettes, légendes, valeurs) corrige cela ; simulé hors ligne sur les mêmes pages : graphics 36,3 -> 75,9 % (+140 tests).

Trois temps, sur les seules pages qui contiennent un marqueur :
1. localiser : lecture pleine page en mode `grounding` -> boîtes `![image](x1,y1,x2,y2)` (coordonnées 0..1000),
   y compris dans les scans pleine page, où PyMuPDF ne voit qu'une image couvrant toute la page ;
2. lire : chaque figure recadrée (300 DPI, 2 048 px au plus) relue en `grounding` ;
3. insérer : mise en forme `FigureAnalyzer` à la place de chaque marqueur, dans l'ordre de lecture.
"""
from __future__ import annotations

import math
import re

PLACEHOLDER_RE = re.compile(r"!\[[^\]]*\]\((?![\s\d.,+-]+\))[^)]*\)")  # ![…](fichier) — pas les boîtes ![l](x,y,x,y)
_FIGURE_LABELS = {"image", "picture", "figure", "chart", "graph", "graphic", "diagram", "plot", "photo", "illustration", "drawing"}


def has_placeholders(md: str) -> bool:
    return bool(PLACEHOLDER_RE.search(md or ""))


def locate_plan(page_w: float, page_h: float, page_no: int = 1, *, max_pixels: int = 5_000_000) -> dict:
    """Plan GPU « localiser » : page entière, mode grounding, sortie brute (boîtes)."""
    s = min(400 / 72, math.sqrt(max_pixels / max(1.0, page_w * page_h)))
    return {
        "page_no": page_no, "strategy": "figure_locate", "prompt_mode": "grounding", "split_tiles": True,
        "born_digital": False, "max_tokens": 8192,
        "tiles": {"mode": "single", "scale_px_per_pt": s, "tiles": [{"x0": 0, "y0": 0, "x1": page_w, "y1": page_h}]},
    }


def read_plan(boxes: list[tuple[float, float, float, float]], page_no: int = 1) -> dict:
    """Plan GPU « lire » : une requête grounding par figure recadrée (échelle propre à chaque figure)."""
    return {
        "page_no": page_no, "strategy": "figure_read", "prompt_mode": "grounding", "split_tiles": True,
        "render": "figure", "born_digital": False, "max_tokens": 2048,
        "tiles": {"mode": "figures", "scale_px_per_pt": 300 / 72,
                  "tiles": [{"x0": b[0], "y0": b[1], "x1": b[2], "y1": b[3]} for b in boxes]},
    }


def figure_boxes_from_grounding(
    raw: str,
    page_w: float,
    page_h: float,
    image_px: tuple[int, int] | list[int] | None = None,
    *,
    margin: float = 0.015,
    min_area: float = 0.004,
) -> list[tuple[float, float, float, float]]:
    """Boîtes (points PDF) des blocs image/figure d'une sortie grounding pleine page, dans l'ordre de lecture."""
    from pdf2md_extractor.components.cleaning import TextCleaner

    blocks = [b for b in TextCleaner.parse_lighton_grounding_blocks(raw or "") if b.get("bbox") is not None]
    if not blocks:
        return []
    coords = [c for b in blocks for c in b["bbox"]]
    normalized = max(coords) <= 1050.0  # LightOnOCR-3 émet en général 0..1000, parfois des pixels
    iw, ih = (image_px or (1000, 1000))[:2]
    boxes = []
    for b in blocks:
        if b["label"].strip().lower() not in _FIGURE_LABELS:
            continue
        x0, y0, x1, y1 = b["bbox"]
        if normalized:
            x0, x1 = x0 / 1000 * page_w, x1 / 1000 * page_w
            y0, y1 = y0 / 1000 * page_h, y1 / 1000 * page_h
        else:
            x0, x1 = x0 / max(1, iw) * page_w, x1 / max(1, iw) * page_w
            y0, y1 = y0 / max(1, ih) * page_h, y1 / max(1, ih) * page_h
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        mx, my = margin * page_w, margin * page_h
        box = (max(0.0, x0 - mx), max(0.0, y0 - my), min(page_w, x1 + mx), min(page_h, y1 + my))
        if (box[2] - box[0]) * (box[3] - box[1]) >= min_area * page_w * page_h:
            boxes.append(box)
    return boxes  # ordre d'émission du modèle = ordre de lecture des marqueurs


def figure_markdown(raw: str, *, vec_txt: str = "") -> str:
    """Sortie grounding d'une figure recadrée -> bloc Markdown (type, légende, valeurs, textes relevés)."""
    from pdf2md_extractor.components.cleaning import TextCleaner
    from pdf2md_extractor.components.figures import FigureAnalyzer

    parsed = FigureAnalyzer.parse_lighton_figure_grounding_to_structured(
        raw or "", expected_kind="figure_auto", caption_ctx="", vec_txt=vec_txt or ""
    )
    if parsed is None:
        # Sortie non analysable : on garde le texte lu, sans balises (mieux que de perdre les étiquettes)
        return TextCleaner.strip_lighton_grounding_tags(raw or "").strip()
    # Photo / logo sans données : chaîne vide (le marqueur sera retiré, aucun bruit ajouté)
    return FigureAnalyzer.format_visual_analysis_markdown(parsed).strip()


def native_text_in_box(page, box: tuple[float, float, float, float]) -> str:
    """Texte natif (PyMuPDF) dans la boîte d'une figure : aide la mise en forme sur les PDF numériques."""
    import pymupdf

    try:
        return page.get_text("text", clip=pymupdf.Rect(*box)) or ""
    except Exception:
        return ""


def insert_figures(md: str, figure_mds: list[str]) -> tuple[str, int]:
    """Remplace les marqueurs dans l'ordre ; figures en surplus ajoutées en fin ; marqueurs restants retirés."""
    figs = [f for f in figure_mds if f.strip()]
    it = iter(figs)
    used = 0

    def _rep(_m: re.Match) -> str:
        nonlocal used
        nxt = next(it, None)
        if nxt is None:
            return ""
        used += 1
        return nxt

    out = PLACEHOLDER_RE.sub(_rep, md or "")
    rest = list(it)
    if rest:
        out = out.rstrip() + "\n\n" + "\n\n".join(rest)
        used += len(rest)
    return re.sub(r"\n{3,}", "\n\n", out).strip() + "\n", used


def run_figure_pass(call, jobs: dict[str, dict], *, log=print, raw_sink: dict | None = None) -> dict[tuple[str, int], list[str]]:
    """
    Orchestration des deux appels GPU.
    `jobs` : {clé: {"raw": octets du PDF, "pages": [numéros de page contenant un marqueur]}} ;
    `call(payloads)` : {clé: (octets, [plans])} -> {clé: [résultats par page]} (LightOnReader.read_many, par lots).
    Renvoie {(clé, page): [Markdown des figures, ordre de lecture]} ; une page absente = lot perdu (à reprendre),
    une liste vide = aucune figure localisée (les marqueurs seront simplement retirés).
    """
    import pymupdf

    sizes: dict[tuple[str, int], tuple[float, float]] = {}
    loc_payloads = {}
    for k, j in jobs.items():
        with pymupdf.open(stream=j["raw"], filetype="pdf") as d:
            plans = []
            for pn in j["pages"]:
                w, h = d[pn - 1].rect.width, d[pn - 1].rect.height
                sizes[(k, pn)] = (w, h)
                plans.append(locate_plan(w, h, pn))
        loc_payloads[k] = (j["raw"], plans)
    log(f"[FIG] localisation des figures : {len(sizes)} page(s)")
    located = call(loc_payloads) if loc_payloads else {}

    boxes: dict[tuple[str, int], list] = {}
    read_payloads = {}
    for k, pages in located.items():
        plans = []
        for r in pages:
            if r.get("error"):
                continue
            pn = r["page_no"]
            w, h = sizes[(k, pn)]
            bx = figure_boxes_from_grounding((r.get("tile_texts") or [""])[0], w, h, r.get("image_px"))
            boxes[(k, pn)] = bx
            if bx:
                plans.append(read_plan(bx, pn))
        if plans:
            read_payloads[k] = (jobs[k]["raw"], plans)
    log(f"[FIG] {sum(len(b) for b in boxes.values())} figure(s) localisée(s) ; lecture des figures recadrées")
    reads = call(read_payloads) if read_payloads else {}

    out: dict[tuple[str, int], list[str]] = {}
    for (k, pn), bx in boxes.items():
        if not bx:
            out[(k, pn)] = []
            continue
        res = next((r for r in reads.get(k, []) if r["page_no"] == pn and not r.get("error")), None)
        if res is None:
            continue  # lot perdu : la page sera reprise
        with pymupdf.open(stream=jobs[k]["raw"], filetype="pdf") as d:
            page = d[pn - 1]
            out[(k, pn)] = [figure_markdown(txt, vec_txt=native_text_in_box(page, b)) for txt, b in zip(res.get("tile_texts") or [], bx)]
        if raw_sink is not None:  # sorties GPU brutes, pour rejouer la mise en forme hors ligne
            raw_sink[(k, pn)] = [{"box": [round(c, 2) for c in b], "raw": t} for t, b in zip(res.get("tile_texts") or [], bx)]
    if raw_sink is not None:
        for (k, pn), bx in boxes.items():
            if not bx:
                raw_sink.setdefault((k, pn), [])
    return out


__all__ = [
    "PLACEHOLDER_RE", "has_placeholders", "locate_plan", "read_plan", "figure_boxes_from_grounding",
    "figure_markdown", "native_text_in_box", "insert_figures", "run_figure_pass",
]
