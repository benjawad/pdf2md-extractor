"""Routage : « LightOn d'abord, spécialistes ensuite ».

Ce que disent les mesures :
- Texte : LightOnOCR-3 pleine page brut bat une lecture par crops Docling + post-traitements sur les
  3 lots CND (8-gram F1 : 762 vs 733, 895 vs 884, 659 vs 621) et sur fr-bench (74,1 vs 72,3 %),
  écart concentré sur tiny_text / multicolonnes / manuscrit.
- Figures techniques : Qwen3.5-9B avec prompts à consignes obtient le meilleur jugement CND
  (144/156 contre 123 pour LightOn sur crop) : LightOn n'a que deux modes (transcription, grounding) et ne
  peut pas produire relations/Mermaid/données de courbe sur consigne.
- Tableaux : la pleine page LightOn fait mieux que les crops sur long_table2 (9/9 contre 4/9), mais
  se trompe sur des cellules fusionnées verticalement (CND p03) : la grille native corrige (C2).
- Sommaires : LightOn brut s'effondre sur une page de sommaire à points de conduite (iso p7 : 53/1000),
  le chemin TOC du pipeline fait 1000/1000.

D'où la politique : transcription pleine page (tuilée si nécessaire) pour tout le texte ; la grille
native vérifie les tableaux ; un modèle à consignes n'est appelé que sur les figures techniques ; le
chemin TOC dédié est conservé ; la couche native recale le tout sur les PDF d'origine numérique.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .tiling import TilePlan, plan_tiles


@dataclass
class PageSignals:
    page_no: int
    width_pt: float
    height_pt: float
    words: list[tuple] = field(default_factory=list)  # mots PyMuPDF (x0, y0, x1, y1, texte, ...)
    born_digital: bool = True
    image_coverage: float = 0.0
    region_kinds: Counter = field(default_factory=Counter)  # labels Docling : text/table/picture/formula/toc…
    picture_subtypes: Counter = field(default_factory=Counter)  # chart/flowchart/schematic/photo
    table_bboxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    picture_bboxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    is_toc: bool = False
    domain: str = "cnd"  # "cnd" (documents techniques) | "generic"


@dataclass
class PagePlan:
    page_no: int
    strategy: str  # "fullpage" | "tiled" | "toc_path" | "native_text"
    tiles: TilePlan | None
    figure_model: str | None  # "instruct" (Qwen…) | None
    figure_regions: list[tuple[float, float, float, float]] = field(default_factory=list)
    table_regions: list[tuple[float, float, float, float]] = field(default_factory=list)
    table_check: str = "native_grid"  # "native_grid" | "none"
    postprocess: bool = True
    reasons: list[str] = field(default_factory=list)


TECH_FIGURES = ("chart", "flowchart", "schematic")


class PageRouter:
    def __init__(
        self,
        *,
        target_glyph_px: float = 22.0,
        max_pixels: int = 5_000_000,
        max_dpi: float = 400.0,
        native_text_fast_path: bool = False,
        instruct_figures_domains: tuple[str, ...] = ("cnd",),
        native_table_check: bool = False,
    ) -> None:
        self.target_glyph_px = target_glyph_px
        self.max_pixels = max_pixels
        self.max_dpi = max_dpi
        self.native_text_fast_path = native_text_fast_path
        self.instruct_figures_domains = instruct_figures_domains
        # Remplacement d'un tableau VLM par la grille PyMuPDF : désactivé par défaut. Sur fr-bench,
        # les 10 tests des pages où il s'est déclenché ont tous échoué (0 réussite). À réactiver pour un
        # corpus où il est validé (CND p03, correctif C2) avec `native_table_check=True`.
        self.native_table_check = native_table_check

    def plan(self, s: PageSignals) -> PagePlan:
        reasons: list[str] = []
        if s.is_toc or s.region_kinds.get("toc", 0) > 0 or s.region_kinds.get("document_index", 0) > 0:
            reasons.append(
                "sommaire : chemin TOC dédié (LightOn brut 53/1000 sur iso p7, pipeline 1000/1000) — "
                + ("couche native" if s.born_digital else "relecture LightOn en mode grounding")
            )
            return PagePlan(s.page_no, "toc_path", None, None, reasons=reasons, table_check="none", postprocess=s.born_digital)

        tech_figs = sum(s.picture_subtypes.get(k, 0) for k in TECH_FIGURES)
        figure_model = "instruct" if (tech_figs and s.domain in self.instruct_figures_domains) else None
        if figure_model:
            reasons.append(f"{tech_figs} figure(s) technique(s) : 2e passe modèle à consignes (relations, Mermaid, données)")

        simple_native = (
            s.born_digital
            and not s.table_bboxes
            and not s.picture_bboxes
            and s.region_kinds.get("formula", 0) == 0
            and len(s.words) >= 30
        )
        if self.native_text_fast_path and simple_native:
            reasons.append("page native simple (sans tableau, figure ni formule) : texte natif, pas d'appel VLM")
            return PagePlan(s.page_no, "native_text", None, None, reasons=reasons, table_check="none")

        forbidden = [(b[1], b[3]) for b in (s.table_bboxes + s.picture_bboxes)]
        tiles = plan_tiles(
            s.width_pt, s.height_pt, s.words,
            target_glyph_px=self.target_glyph_px, max_pixels=self.max_pixels, max_dpi=self.max_dpi,
            forbidden_y=forbidden,
            no_split_y=[(b[1], b[3]) for b in s.table_bboxes],
            allow_columns=not s.table_bboxes,  # inter-colonnes d'un tableau != gouttières de texte
        )
        strategy = "fullpage" if tiles.mode == "single" else "tiled"
        reasons.append(f"{strategy} : {tiles.reason} ({tiles.effective_dpi:.0f} DPI effectifs)")
        table_check = "native_grid" if (self.native_table_check and s.table_bboxes and s.born_digital) else "none"
        if table_check == "native_grid":
            reasons.append("tableau(x) sur PDF natif : contrôle par la grille PyMuPDF (cellules fusionnées)")
        return PagePlan(
            s.page_no, strategy, tiles, figure_model,
            figure_regions=list(s.picture_bboxes) if figure_model else [],
            table_regions=list(s.table_bboxes),
            table_check=table_check, postprocess=s.born_digital, reasons=reasons,
        )


__all__ = ["PageSignals", "PagePlan", "PageRouter", "TECH_FIGURES"]
