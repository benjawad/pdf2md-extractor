"""Mise en page Docling « double régime » (natif / scan RapidOCR + TableFormer).

Le pipeline lit le texte en pleine page mais localise les tableaux avec Docling : régime natif
sur les pages vectorielles (TableFormer FAST, sans OCR) et en régime scan sur les pages scannées (RapidOCR
pleine page ×2, TableFormer ACCURATE). Les régions sont extraites par `extract_docling_page_signals`,
qui conserve `table` (+ indice de grille TableFormer), `picture` (+ sous-type), `toc`, `formula`, `caption`.

Docling tourne sur CPU dans un conteneur Modal dédié (`modal_app.DoclingLayout`), en parallèle de la lecture
GPU ; il n'est pas installé dans l'environnement local.
"""
from __future__ import annotations

import tempfile
from pathlib import Path


def scanned_pages(doc) -> set[int]:
    """Pages à passer en régime scan : pas de texte visible exploitable et image couvrant la page ."""
    from pdf2md_extractor.text_layer import NativeTextLayer

    out = set()
    for i, page in enumerate(doc, start=1):
        layer = NativeTextLayer.from_page(page)
        visible = len(layer.words) * (1.0 - layer.invisible_ratio)
        if visible < 5 and layer.image_coverage >= 0.5:
            out.add(i)
    return out


def region_dict(r) -> dict:
    return {
        "kind": r.kind, "bbox": [round(float(c), 2) for c in r.bbox], "region_id": int(getattr(r, "region_id", 0) or 0),
        "docling_label": getattr(r, "docling_label", "") or "", "subtype": getattr(r, "subtype", "") or "",
        "confidence": float(getattr(r, "confidence", 1.0) or 1.0),
        "table_hint": list(r.table_hint) if getattr(r, "table_hint", None) else None,
        "is_caption": bool(getattr(r, "is_caption", False)),
    }


class DoclingRunner:
    """Convertisseurs Docling (construits une fois par conteneur) + extraction des régions par page."""

    def __init__(self):
        from pdf2md_extractor.components.crop_builder import CropBuilderMixin

        self._mx = CropBuilderMixin()
        self._mx.docling_native_converter = self._mx._build_docling_converter(is_scan=False)
        self._mx.docling_scan_converter = self._mx._build_docling_converter(is_scan=True)

    def analyze(self, pdf_bytes: bytes, *, name: str = "doc") -> dict:
        """-> {"regions": {page_no: [région]}, "scanned": [pages], "error": str | None}."""
        import pymupdf

        from pdf2md_extractor.components import extract_docling_page_signals

        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            total = len(doc)
            sizes = {i + 1: (p.rect.width, p.rect.height) for i, p in enumerate(doc)}
            scans = scanned_pages(doc)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / "in.pdf"
            tmp.write_bytes(pdf_bytes)
            try:
                entries = self._mx._run_dual_regime_docling(tmp, name, total, scans)
                regions, *_ = extract_docling_page_signals(entries, sizes)
            except Exception as exc:  # Docling en échec : la page garde sa lecture pleine page (pas de passe tableaux)
                return {"regions": {}, "scanned": sorted(scans), "error": f"{type(exc).__name__}: {exc}"}
        return {"regions": {int(p): [region_dict(r) for r in regs] for p, regs in regions.items()},
                "scanned": sorted(scans), "error": None}


__all__ = ["scanned_pages", "region_dict", "DoclingRunner"]
