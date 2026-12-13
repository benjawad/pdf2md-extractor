"""Modèles de domaine (régions, actions de réparation, cache VLM) et géométrie de boîtes."""
from dataclasses import dataclass
from typing import Literal


class BBoxUtils:
    """Utilitaires géométriques déterministes sur boîtes englobantes `(x0, y0, x1, y1)`."""

    @staticmethod
    def overlap_ratio(
        inner: tuple[float, float, float, float],
        outer: tuple[float, float, float, float],
    ) -> float:
        ix0, iy0 = max(inner[0], outer[0]), max(inner[1], outer[1])
        ix1, iy1 = min(inner[2], outer[2]), min(inner[3], outer[3])
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        area = max(0.1, (inner[2] - inner[0]) * (inner[3] - inner[1]))
        return ((ix1 - ix0) * (iy1 - iy0)) / area

    @staticmethod
    def containment(
        inner: tuple[float, float, float, float],
        outer: tuple[float, float, float, float],
    ) -> float:
        ix0, iy0 = max(inner[0], outer[0]), max(inner[1], outer[1])
        ix1, iy1 = min(inner[2], outer[2]), min(inner[3], outer[3])
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        inter = (ix1 - ix0) * (iy1 - iy0)
        area = max(1.0, (inner[2] - inner[0]) * (inner[3] - inner[1]))
        return inter / area

    @staticmethod
    def union_box(
        boxes: list[tuple[float, float, float, float]],
    ) -> tuple[float, float, float, float]:
        return (
            min(b[0] for b in boxes),
            min(b[1] for b in boxes),
            max(b[2] for b in boxes),
            max(b[3] for b in boxes),
        )


@dataclass
class Region:
    """Région de mise en page détectée sur une page PDF et routée vers le VLM."""

    page_no: int
    kind: Literal["text", "table", "picture", "toc", "formula"]
    bbox: tuple[float, float, float, float]
    is_caption: bool = False
    # Extensions (valeurs par défaut -> rétro-compatibles)
    region_id: int = 0
    docling_label: str = ""
    subtype: str = ""  # "chart" | "schematic" | "photo" | "unknown" | ""
    confidence: float = 1.0
    table_hint: tuple[int, int] | None = None
    ocr_text: str = ""
    # régions texte Docling d'origine conservées sous une région `fullpage_fast_path`
    # (référence pour le rattrapage des régions omises par la lecture pleine page)
    shadow_regions: list["Region"] | None = None

    @property
    def separate_text(self) -> bool:
        return self.is_caption or self.docling_label in ("caption", "footnote")


@dataclass
class RepairAction:
    """Action de réparation ciblée déclenchée par l'audit post-extraction."""

    page_no: int
    slot_idx: int
    action: Literal["reroute_toc", "reroute_table", "zoom_reread", "crosscheck_ocr", "reread_deficit"]
    bbox: tuple[float, float, float, float]
    reason: str
    missing_tokens: list[str] | None = None


@dataclass
class _CachedCompletion:
    """Completion minimale compatible avec les sorties vLLM (cache disque & tests)."""

    text: str
    finish_reason: str | None = "stop"
    stop_reason: str | None = None


@dataclass
class _CachedRequestOutput:
    """Conteneur minimal compatible avec `vllm.RequestOutput`."""

    outputs: list[_CachedCompletion]


# Alias rétro-compatibles
_box_overlap_ratio = BBoxUtils.overlap_ratio
_containment = BBoxUtils.containment
_union_box = BBoxUtils.union_box

__all__ = [
    "BBoxUtils",
    "Region",
    "RepairAction",
    "_CachedCompletion",
    "_CachedRequestOutput",
    "_box_overlap_ratio",
    "_containment",
    "_union_box",
]
