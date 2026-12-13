"""Structure RAG : la page finale découpée en blocs typés et localisés, puis assemblée par le builder.

La lecture pleine page ne produit que du texte par page (aucun bloc, aucune bbox : `items_available = False`,
`bbox_coverage = 0 %` au benchmark neutre). Le builder produit un `DocumentRecord` (blocs typés `body / table /
figure_asset / figure_caption / toc / normative_ref / bibliography`, `section_path`, métadonnées CND, 10 hard
gates QA). On garde ce contrat : on découpe le Markdown de la page en blocs bruts au format du builder
(`kind`, `bbox`, `content`, `extraction_meta`, `structured_data`), puis on appelle
`pdf2md_extractor.components.build_validated_document` sans le modifier.

Localisation des blocs :
- PDF numérique : alignement mot à mot (difflib) du bloc sur la couche native -> union des boîtes des mots ;
- tableau relu sur crop : bbox de la région Docling ;
- scan ou alignement impossible : page entière (`bbox_source = "page"`), signalé dans `extraction_meta`.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

_TABLE_RE = re.compile(r"<table\b.*?</table>", re.S | re.I)
_DESC_RE = re.compile(r"<description>\s*(.*?)\s*</description>", re.S | re.I)
_DISPLAY_RE = re.compile(r"\$\$.+?\$\$", re.S)
_WORD_RE = re.compile(r"[0-9A-Za-zÀ-ÖØ-öø-ÿŒœ]+")


def _segments(md: str) -> list[tuple[str, str]]:
    """(kind, texte) dans l'ordre : table, description, formula, text (paragraphes séparés par une ligne vide)."""
    spans = [("table", m.start(), m.end()) for m in _TABLE_RE.finditer(md)]
    spans += [("description", m.start(), m.end()) for m in _DESC_RE.finditer(md)]
    spans += [("formula", m.start(), m.end()) for m in _DISPLAY_RE.finditer(md)
              if not any(s <= m.start() < e for _k, s, e in spans)]
    spans.sort(key=lambda t: t[1])
    out, pos = [], 0
    for kind, s, e in spans:
        if s < pos:
            continue
        out += [("text", p) for p in re.split(r"\n\s*\n", md[pos:s]) if p.strip()]
        out.append((kind, md[s:e]))
        pos = e
    out += [("text", p) for p in re.split(r"\n\s*\n", md[pos:]) if p.strip()]
    return out


def _align_boxes(page, texts: list[str]) -> list[tuple[float, float, float, float] | None]:
    """
    Alignement global (une seule passe difflib par page) des mots de tous les blocs sur les mots natifs, dans
    l'ordre de lecture ; seules les correspondances d'au moins 2 mots consécutifs comptent (un « de » isolé ne
    localise rien). Bbox d'un bloc = union des mots natifs appariés, si au moins 30 % de ses mots le sont.
    """
    words = []
    for w in page.get_text("words", sort=True) or []:
        for t in _WORD_RE.findall(w[4]):
            words.append((t.lower(), w[:4]))
    toks, owner = [], []
    for bi, txt in enumerate(texts):
        for t in _WORD_RE.findall(txt or ""):
            toks.append(t.lower())
            owner.append(bi)
    out: list = [None] * len(texts)
    if not toks or not words:
        return out
    sm = SequenceMatcher(None, toks, [w[0] for w in words], autojunk=False)
    hits: dict[int, list] = {}
    for a, b, n in sm.get_matching_blocks():
        if n < 2:
            continue
        for k in range(n):
            hits.setdefault(owner[a + k], []).append(words[b + k][1])
    counts = {bi: 0 for bi in range(len(texts))}
    for bi in owner:
        counts[bi] += 1
    for bi, boxes in hits.items():
        if len(boxes) >= max(1, 0.3 * counts[bi]):
            out[bi] = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
    return out


def page_raw_blocks(md: str, page, *, page_no: int, strategy: str = "fullpage", crops: list[dict] | None = None,
                    figures: list[dict] | None = None, born_digital: bool = True) -> list[dict]:
    """Blocs bruts au format du builder (`raw_pages_blocks[page]`) pour une page assemblée."""
    from pdf2md_extractor.components import html_tables_to_markdown

    from pdf2md_extractor.table_merge import coverage, tokens

    full = (0.0, 0.0, page.rect.width, page.rect.height)
    if strategy == "toc_path":
        return [{"kind": "toc", "bbox": full, "content": md.strip(), "asset_path": None,
                 "extraction_meta": {"docling_label": "toc", "bbox_source": "page", "from_page_markdown": True}}]
    inline = {f.get("inline", "").strip(): f for f in (figures or []) if f.get("inline")}
    segs = _segments(md)
    aligned = _align_boxes(page, [t if k != "description" else "" for k, t in segs]) if born_digital else [None] * len(segs)
    blocks: list[dict] = []
    for si, (kind, txt) in enumerate(segs):
        meta = {"docling_label": kind, "from_page_markdown": True}
        if kind == "description":
            gen = _DESC_RE.search(txt).group(1).strip()
            if blocks and blocks[-1]["kind"] == "picture":
                blocks[-1]["structured_data"] = {**(blocks[-1].get("structured_data") or {}), "generated_text": gen}
            else:
                blocks.append({"kind": "picture", "bbox": full, "content": "", "asset_path": None,
                               "structured_data": {"generated_text": gen, "status": "generated_unverified"},
                               "extraction_meta": {**meta, "docling_label": "picture", "bbox_source": "page"}})
            continue
        bbox, src = None, "page"
        content = txt.strip()
        if kind == "table":
            ct = tokens(txt)
            best = max(crops or [], key=lambda c: coverage(tokens(c.get("html", "")), ct), default=None)
            if best is not None and coverage(tokens(best.get("html", "")), ct) >= 0.8:
                bbox, src = tuple(best["bbox"]), "docling_table"
            meta["benchmark_table"] = {"html": txt.strip()}
            content = html_tables_to_markdown(txt).strip() or txt.strip()
        if kind == "text" and content in inline:
            kind = "picture"
            meta["docling_label"] = "picture"
            fig = inline[content]
            blocks_sd = {k: fig.get(k) for k in ("type", "literal", "generated", "status")}
        else:
            blocks_sd = None
        if bbox is None and aligned[si] is not None:
            bbox, src = aligned[si], "native_words"
        meta["bbox_source"] = src
        blk = {"kind": kind, "bbox": bbox or full, "content": content, "asset_path": None, "extraction_meta": meta}
        if blocks_sd:
            blk["structured_data"] = blocks_sd
        blocks.append(blk)
    return blocks


def build_document_record(pdf_name: str, doc, pages: list[dict], *, alerts: list[str] | None = None,
                          timings: dict | None = None) -> tuple[dict, str, dict]:
    """
    `pages` : [{"page_no", "md", "strategy", "crops", "figures", "born_digital"}] -> (doc_json, Markdown RAG, QA).
    """
    from pdf2md_extractor.components import build_validated_document

    raw_blocks, texts, words, anchors, non_blank = {}, {}, {}, {}, {}
    for p in pages:
        pno = int(p["page_no"])
        page = doc[pno - 1]
        bd = bool(p.get("born_digital", True))
        raw_blocks[pno] = page_raw_blocks(p.get("md") or "", page, page_no=pno, strategy=p.get("strategy", "fullpage"),
                                          crops=p.get("crops"), figures=p.get("figures"), born_digital=bd)
        texts[pno] = page.get_text() if bd else ""
        words[pno] = [w[:5] for w in (page.get_text("words") or [])] if bd else []
        anchors[pno] = "pymupdf" if bd and words[pno] else "none"
        non_blank[pno] = bool((p.get("md") or "").strip())
    return build_validated_document(
        doc_id=pdf_name.rsplit(".", 1)[0], raw_doc_name=pdf_name, total_pages=len(doc), raw_pages_blocks=raw_blocks,
        page_texts_clean=texts, vlm_alerts=list(alerts or []), timings=dict(timings or {}), page_words_clean=words,
        anchor_sources=anchors, repair_counts={}, running_headers={}, page_non_blank=non_blank, repair_trace=[],
    )


__all__ = ["page_raw_blocks", "build_document_record"]
