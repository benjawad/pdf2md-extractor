"""Chaîne de post-traitement CPU d'une page Markdown, guidée par la couche texte native.

Ordre : hygiène Markdown (toujours) -> fiabilité de la couche -> recalage orthographique et de forme ->
numérotation des titres -> rattrapage des blocs omis. Chaque étape est désactivable (A/B) et laisse une
trace JSON (`repair_trace`). Les étapes guidées par la couche ne s'appliquent que si elle est fiable
pour cette page (PDF d'origine numérique, accord lexical avec la sortie VLM, couche lisible).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .anchoring import TextLayerAnchor
from .coverage import NativeCoverageRescue
from .headings import restore_heading_numbering
from .markdown_fixes import unwrap_multiline_blockquotes
from .text_layer import NativeTextLayer


@dataclass
class PostprocessConfig:
    enable_markdown_hygiene: bool = True
    enable_anchor: bool = True
    enable_heading_numbering: bool = True
    enable_coverage_rescue: bool = True
    anchor_fix_numbers: bool = True
    anchor_fix_surface: bool = True  # casse de l'initiale et accents perdus, sur mots alignés
    rescue_max_coverage: float = 0.30
    rescue_skip_margins: bool = True  # en-têtes / pieds de page : bruit pour le RAG (13 tests fr-bench seulement)
    rescue_max_blocks: int = 12


@dataclass
class PageReport:
    reliability: dict = field(default_factory=dict)
    steps: list[dict] = field(default_factory=list)
    changed: bool = False


class TextLayerPostprocessor:
    """Applique les corrections guidées par la couche native à une page Markdown."""

    def __init__(self, config: PostprocessConfig | None = None) -> None:
        self.config = config or PostprocessConfig()
        self.anchor = TextLayerAnchor(
            fix_numbers=self.config.anchor_fix_numbers,
            fix_surface=self.config.anchor_fix_surface,
        )
        self.rescuer = NativeCoverageRescue(
            max_coverage=self.config.rescue_max_coverage,
            skip_margins=self.config.rescue_skip_margins,
            max_blocks=self.config.rescue_max_blocks,
        )

    def process_page(self, md: str, page) -> tuple[str, PageReport]:
        """`page` : page PyMuPDF ouverte. Renvoie la page corrigée et le rapport."""
        layer = NativeTextLayer.from_page(page)
        return self.process_with_layer(md, layer)

    def process_with_layer(self, md: str, layer: NativeTextLayer | None) -> tuple[str, PageReport]:
        rep = PageReport()
        cfg = self.config
        out = md
        if cfg.enable_markdown_hygiene:
            out, n = unwrap_multiline_blockquotes(out)
            if n:
                rep.steps.append({"action": "unwrap_multiline_blockquotes", "groups": n})

        if layer is None:
            rep.changed = out != md
            return out, rep
        rel = layer.reliability(out)
        rep.reliability = asdict(rel)
        if not rel.usable_for_anchor:
            rep.steps.append({"action": "skip", "reason": "; ".join(rel.reasons)})
            rep.changed = out != md
            return out, rep

        if cfg.enable_anchor:
            res = self.anchor.anchor(out, layer, check_reliability=False)
            rep.steps.append(res.trace())
            if res.applied:
                out = res.text
        if cfg.enable_heading_numbering:
            out2, edits = restore_heading_numbering(out, layer)
            if edits:
                rep.steps.append({"action": "heading_numbering", "edits": edits})
                out = out2
        if cfg.enable_coverage_rescue and rel.usable_for_rescue:
            res2 = self.rescuer.rescue(out, layer, check_reliability=False)
            rep.steps.append(res2.trace())
            if res2.applied:
                out = res2.text
        rep.changed = out != md
        return out, rep


__all__ = ["PostprocessConfig", "TextLayerPostprocessor", "PageReport"]
