"""Analyse visuelle structurée : organigrammes vectoriels/Mermaid, graphiques/axes et formatage Markdown."""

import json
import math
import re

from .cleaning import (
    _TOC_LEADER_LINE_RE,
    clean_md,
    has_loop,
    is_empty_ocr_comment,
    parse_lighton_grounding_blocks,
    strip_lighton_grounding_tags,
)
from .models import _containment
from .pdf_signals import extract_numeric_tokens
from .taxonomy import WORD_RE, strip_accents

_VIS_PLACEHOLDER_SENTINELS = {
    "n/a", "na", "none", "null", "aucun", "aucune", "non applicable", "sans objet", "-", "—", "–",
}

FIGURE_PROMPT_LEAK_RE = re.compile(
    r"(?:r[èe]gles?\s+impos[ée]es?|key_values|relations?\s+orient[ée]es?|code\s+Mermaid|image\s+est\s+vide"
    r"|conform[ée]ment\s+aux\s+r[èe]gles|sch[ée]ma\s+demand[ée]|n['’]est\s+utilis[ée]e?\s+comme\s+source\s+ou\s+cible"
    r"|aucun\s+[ée]l[ée]ment\s+n['’]a\s+[ée]t[ée]\s+invent[ée]|r[ée]sum[ée]\s+reste\s+factuel"
    r"|l['’]objet\s+JSON|strictement\s+conforme\s+au\s+sch[ée]ma)",
    re.I,
)

class FigureAnalyzer:
    """Analyse, réconcilie et formate les graphiques, schémas techniques et organigrammes Mermaid."""

    @staticmethod
    def parse_json_lenient(raw_text: str) -> dict | None:
        """Parse un objet JSON produit par Qwen (même entouré de fences Markdown ou d'espaces)."""
        if not raw_text:
            return None
        s = raw_text.strip()
        m_fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.S | re.I)
        if m_fence:
            s = m_fence.group(1).strip()
        else:
            start = s.find("{")
            end = s.rfind("}")
            if start >= 0 and end > start:
                s = s[start : end + 1]
        try:
            obj = json.loads(s)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    @staticmethod
    def _clean_vis_field(val) -> str:
        s = str(val or "").strip()
        if not s or s.casefold() in _VIS_PLACEHOLDER_SENTINELS:
            return ""
        # Élimine les délimiteurs LaTeX vides/orphelins (`$$`, `$`) émis dans les étiquettes visuelles
        if re.fullmatch(r"\$+", s):
            return ""
        if s.replace(r"\$", "").count("$$") % 2 != 0:
            s = re.sub(r"(?<!\\)\$\$", "", s).strip()
        s_no_dd = s.replace(r"\$", "").replace("$$", "")
        if s_no_dd.count("$") % 2 != 0:
            s = re.sub(r"(?<!\\)\$", "", s).strip()
        return "" if not s or s.casefold() in _VIS_PLACEHOLDER_SENTINELS else s

    @staticmethod
    def normalize_figure_relations(raw_relations) -> list[dict[str, str]]:
        """Normalise des relations d'organigramme (`dict` ou `str` héritée `A -> B`) en `{source, target, label}`."""
        edges: list[dict[str, str]] = []
        seen: set[tuple[str, str, str]] = set()
        for item in raw_relations or []:
            if isinstance(item, dict):
                src = _clean_vis_field(item.get("source") or item.get("from") or item.get("src"))
                dst = _clean_vis_field(item.get("target") or item.get("cible") or item.get("to") or item.get("dst"))
                lbl = _clean_vis_field(item.get("label") or item.get("libelle") or item.get("libellé") or item.get("edge_label"))
                if src and dst and src.casefold() != dst.casefold():
                    sig = (src.casefold(), dst.casefold(), lbl.casefold())
                    if sig not in seen:
                        seen.add(sig)
                        edges.append({"source": src, "target": dst, "label": lbl})
            elif isinstance(item, str):
                s = _clean_vis_field(item)
                if not s or "->" not in s:
                    continue
                hops = [h.strip() for h in re.split(r"\s*->\s*", s) if h.strip()]
                for a, b in zip(hops, hops[1:]):
                    if a.casefold() != b.casefold():
                        sig = (a.casefold(), b.casefold(), "")
                        if sig not in seen:
                            seen.add(sig)
                            edges.append({"source": a, "target": b, "label": ""})
        return edges

    @staticmethod
    def format_relation_entry(item) -> str:
        """Formate une relation pour le Markdown RAG (`Source -> Cible (Libellé)` ou chaîne brute)."""
        if isinstance(item, dict):
            src = _clean_vis_field(item.get("source") or item.get("from") or item.get("src"))
            dst = _clean_vis_field(item.get("target") or item.get("cible") or item.get("to") or item.get("dst"))
            lbl = _clean_vis_field(item.get("label") or item.get("libelle") or item.get("libellé") or item.get("edge_label"))
            if not src or not dst:
                return ""
            return f"{src} -> {dst} ({lbl})" if lbl else f"{src} -> {dst}"
        return _clean_vis_field(item)

    @staticmethod
    def build_mermaid_from_relations(relations: list[dict[str, str]], direction: str = "TD") -> str:
        """Construit un bloc Mermaid `flowchart` déterministe à partir de `{source, target, label}`."""
        if not relations:
            return ""
        dir_clean = direction.upper() if direction.upper() in ("TD", "TB", "LR", "RL", "BT") else "TD"
        node_ids: dict[str, str] = {}
        defined: set[str] = set()
        edge_lines: list[str] = []
        seen_edges: set[tuple[str, str, str]] = set()

        def _safe_txt(t: str) -> str:
            return re.sub(r"\s+", " ", t).strip().replace('"', "'")

        def _tok(raw_label: str) -> str:
            clean = _safe_txt(raw_label)
            key = clean.casefold()
            if key not in node_ids:
                node_ids[key] = f"N{len(node_ids) + 1}"
            nid = node_ids[key]
            if nid not in defined:
                defined.add(nid)
                return f'{nid}["{clean}"]'
            return nid

        for rel in relations:
            src = _safe_txt(rel.get("source", ""))
            dst = _safe_txt(rel.get("target", ""))
            lbl = _safe_txt(rel.get("label", ""))
            if not src or not dst or src.casefold() == dst.casefold():
                continue
            esig = (src.casefold(), dst.casefold(), lbl.casefold())
            if esig in seen_edges:
                continue
            seen_edges.add(esig)
            src_tok = _tok(src)
            dst_tok = _tok(dst)
            if lbl:
                edge_lines.append(f'    {src_tok} -->|"{lbl}"| {dst_tok}')
            else:
                edge_lines.append(f"    {src_tok} --> {dst_tok}")

        if not edge_lines:
            return ""
        return "\n".join([f"flowchart {dir_clean}", *edge_lines])

    @staticmethod
    def extract_vector_flowchart_topology(
        reg_bbox: tuple[float, float, float, float],
        page_words: list[tuple[float, float, float, float, str]],
        page_drawings: list[dict],
    ) -> dict | None:
        """
        Extrait géométriquement les nœuds pleins, les étiquettes en pointillés posées sur les flèches
        et les connecteurs orientés d'un synoptique vectoriel (ex: Fig. 20 SIAS p. 6).
        """
        if not page_drawings or not page_words:
            return None

        rx0, ry0, rx1, ry1 = reg_bbox
        reg_area = max(1.0, (rx1 - rx0) * (ry1 - ry0))

        def _is_dashed_draw(d: dict) -> bool:
            ds = str(d.get("dashes") or "")
            return ("[" in ds) and any(ch.isdigit() and ch != "0" for ch in ds.split("]", 1)[0])

        def _pt_box_dist(px: float, py: float, bx: tuple[float, float, float, float]) -> float:
            return math.hypot(max(bx[0] - px, 0.0, px - bx[2]), max(bx[1] - py, 0.0, py - bx[3]))

        def _pt_seg_dist(px: float, py: float, a: tuple[float, float], b: tuple[float, float]) -> float:
            ax, ay = a
            bx_, by_ = b
            vx, vy = bx_ - ax, by_ - ay
            denom = vx * vx + vy * vy
            if denom < 1e-6:
                return math.hypot(px - ax, py - ay)
            t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / denom))
            return math.hypot(px - (ax + t * vx), py - (ay + t * vy))

        def _text_in_box(bx: tuple[float, float, float, float]) -> str:
            ws = [
                w for w in page_words
                if bx[0] - 2.0 <= (w[0] + w[2]) / 2.0 <= bx[2] + 2.0
                and bx[1] - 2.0 <= (w[1] + w[3]) / 2.0 <= bx[3] + 2.0
            ]
            ws.sort(key=lambda w: (round(w[1] / 4.0), w[0]))
            return re.sub(r"\s+", " ", " ".join(w[4] for w in ws)).strip()

        dashed_rects: list[tuple[float, float, float, float]] = []
        solid_rects: list[tuple[float, float, float, float]] = []
        line_drawings: list[list[tuple[tuple[float, float], tuple[float, float]]]] = []
        arrowheads: list[tuple[float, float]] = []

        for d in page_drawings:
            r = d.get("rect")
            if not r:
                continue
            bx = (float(r.x0), float(r.y0), float(r.x1), float(r.y1))
            if not (rx0 - 4.0 <= bx[0] and bx[2] <= rx1 + 4.0 and ry0 - 4.0 <= bx[1] and bx[3] <= ry1 + 4.0):
                continue
            bw, bh = bx[2] - bx[0], bx[3] - bx[1]
            if bw * bh > 0.65 * reg_area:
                continue
            items = d.get("items") or []
            dashed = _is_dashed_draw(d)
            if dashed and bw >= 22.0 and bh >= 8.0:
                dashed_rects.append(bx)
            elif (not dashed) and d.get("fill") is None and bw >= 45.0 and bh >= 28.0 and any(it[0] == "re" for it in items):
                solid_rects.append(bx)
            elif (not dashed) and d.get("fill") is not None and d.get("color") is None and bw <= 10.0 and bh <= 10.0 and len(items) == 3:
                pts = [(float(it[1].x), float(it[1].y)) for it in items if it[0] == "l"]
                if pts:
                    arrowheads.append((sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)))
            elif (not dashed) and d.get("color") is not None and items and all(it[0] == "l" for it in items):
                line_drawings.append([((float(it[1].x), float(it[1].y)), (float(it[2].x), float(it[2].y))) for it in items])

        solid_nodes: list[tuple[tuple[float, float, float, float], str]] = []
        for bx in sorted(solid_rects, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])):
            if any(_containment(bx, prev[0]) >= 0.85 for prev in solid_nodes):
                continue
            lbl = _text_in_box(bx)
            if lbl:
                solid_nodes.append((bx, lbl))

        callouts: list[tuple[tuple[float, float, float, float], str]] = []
        for bx in dashed_rects:
            if any(_containment(bx, sb) >= 0.85 for sb, _ in solid_nodes):
                continue
            lbl = _text_in_box(bx)
            if lbl:
                callouts.append((bx, lbl))

        if len(solid_nodes) < 3 or not callouts:
            return None

        connectors: list[tuple[str, str, list[tuple[tuple[float, float], tuple[float, float]]]]] = []
        for segs in line_drawings:
            p_start, p_end = segs[0][0], segs[-1][1]
            end_has_ah = any(math.hypot(p_end[0] - ax, p_end[1] - ay) <= 7.0 for ax, ay in arrowheads)
            start_has_ah = any(math.hypot(p_start[0] - ax, p_start[1] - ay) <= 7.0 for ax, ay in arrowheads)
            if start_has_ah and not end_has_ah:
                p_start, p_end = p_end, p_start
            s_dist, s_lbl = min((_pt_box_dist(p_start[0], p_start[1], sb), sl) for sb, sl in solid_nodes)
            t_dist, t_lbl = min((_pt_box_dist(p_end[0], p_end[1], sb), sl) for sb, sl in solid_nodes)
            if s_dist <= 8.0 and t_dist <= 8.0 and s_lbl != t_lbl:
                connectors.append((s_lbl, t_lbl, segs))

        if not connectors:
            return None

        edge_labels_map: dict[tuple[str, str], list[str]] = {}
        for cbx, clbl in callouts:
            hits: list[tuple[float, str, str]] = []
            for segs in line_drawings:
                if len(segs) != 1:
                    continue
                a, b = segs[0]
                da, db = _pt_box_dist(a[0], a[1], cbx), _pt_box_dist(b[0], b[1], cbx)
                if min(da, db) <= 4.5 and max(da, db) > 8.0:
                    tip = b if da < db else a
                    for s_lbl, t_lbl, csegs in connectors:
                        d_conn = min(_pt_seg_dist(tip[0], tip[1], ca, cb) for ca, cb in csegs)
                        if d_conn <= 6.0:
                            hits.append((d_conn, s_lbl, t_lbl))
            if hits:
                best_d = min(h[0] for h in hits)
                # Garde l'arête la plus proche (ou les branches sortant exactement du même sommet à distance similaire)
                best_srcs = {s for d, s, _ in hits if d <= best_d + 1.5}
                chosen_src = min((h for h in hits if h[0] == best_d), key=lambda h: h[0])[1]
                for d, s_lbl, t_lbl in hits:
                    if d <= best_d + 1.5 and (len(best_srcs) == 1 or s_lbl == chosen_src):
                        lst = edge_labels_map.setdefault((s_lbl, t_lbl), [])
                        if clbl not in lst:
                            lst.append(clbl)

        edges_out: list[dict[str, str]] = []
        seen_e: set[tuple[str, str]] = set()
        for s_lbl, t_lbl, _ in connectors:
            if (s_lbl, t_lbl) in seen_e:
                continue
            seen_e.add((s_lbl, t_lbl))
            lbl = " / ".join(edge_labels_map.get((s_lbl, t_lbl), []))
            edges_out.append({"source": s_lbl, "target": t_lbl, "label": lbl})

        return {
            "solid_nodes": solid_nodes,
            "callouts": callouts,
            "edges": edges_out,
        }

    @staticmethod
    def sanitize_figure_summary(
        summary: str,
        *,
        is_flowchart: bool = False,
        max_sentences: int = 2,
        max_words: int = 45,
    ) -> str:
        """Élimine les fuites de consignes du prompt dans `summary` et borne les synthèses d'organigrammes."""
        s = _clean_vis_field(summary)
        if not s:
            return ""
        sents = [st.strip() for st in re.split(r"(?<=[.!?])\s+", s) if st.strip()]
        kept: list[str] = []
        seen_norm: set[str] = set()
        for st in sents:
            if FIGURE_PROMPT_LEAK_RE.search(st):
                continue
            key = " ".join(st.casefold().split())
            if key in seen_norm:
                continue
            seen_norm.add(key)
            kept.append(st)
        if not kept:
            return ""
        if is_flowchart:
            kept = kept[:max_sentences]
            out = " ".join(kept).strip()
            words = out.split()
            if len(words) > max_words:
                # Conserve la 1ère phrase si elle tient dans le budget, sinon coupe proprement
                if len(kept[0].split()) <= max_words:
                    out = kept[0]
                else:
                    out = " ".join(words[:max_words]).rstrip(",;: ") + "."
            return out
        return " ".join(kept).strip()

    @staticmethod
    def parse_short_figure_retry(
        raw_text: str,
        vis_kind: str,
        vec_info: dict | None = None,
    ) -> tuple[dict | None, str]:
        """
        Convertit la sortie d'un retry court (`temperature=0.0, repetition_penalty=1.1, max_tokens=300`)
        en `(structured_data, markdown)` propre, sans jamais vider une figure valide ni tomber en OCR brut.
        """
        pre = strip_lighton_grounding_tags(raw_text or "")
        pre = re.sub(r"</?figure\b[^>]*>", " ", pre, flags=re.I)
        pre = re.sub(
            r"(?:^|\n)\s*#{1,6}\s*Figure\s*[–—:-]\s*[^\n]*?\*?\s*Type\s*:\s*[A-Za-zÀ-ÿ_-]+\s*\*?\s*",
            "\n",
            pre,
            flags=re.I,
        )
        pre = re.sub(r"(?:^|\n)\s*#{1,6}\s*Figure\s*[–—:-]\s*[^\n]*(?=\n|$)", "\n", pre, flags=re.I)
        pre = re.sub(r"\*?\s*Type\s*:\s*[A-Za-zÀ-ÿ_-]+\s*\*?", " ", pre, flags=re.I)
        cleaned = clean_md(pre)
        if not cleaned or is_empty_ocr_comment(cleaned) or has_loop(cleaned):
            return None, ""
        if FIGURE_PROMPT_LEAK_RE.search(cleaned):
            clean_lines = [ln for ln in cleaned.splitlines() if not FIGURE_PROMPT_LEAK_RE.search(ln)]
            cleaned = "\n".join(clean_lines).strip()
            if not cleaned:
                return None, ""

        # Si le modèle a malgré tout retourné du JSON valide, le réutiliser directement
        maybe_json = parse_json_lenient(cleaned)
        if isinstance(maybe_json, dict) and maybe_json.get("figure_kind"):
            if vis_kind == "flowchart" or str(maybe_json.get("figure_kind")).lower() == "flowchart":
                maybe_json = reconcile_flowchart_with_vector_topology(maybe_json, None)
            md_j = format_visual_analysis_markdown(maybe_json)
            if md_j:
                return maybe_json, md_j

        if vis_kind == "flowchart":
            rels: list[dict[str, str]] = []
            summary_lines: list[str] = []
            for raw_ln in cleaned.splitlines():
                ln = re.sub(r"^\s*(?:[-*•]\s*|\d+[.)]\s*)", "", raw_ln).strip()
                if not ln:
                    continue
                if "->" in ln or "→" in ln:
                    ln_norm = ln.replace("→", "->")
                    m_lbl = re.search(r"\(([^()]{1,60})\)\s*$", ln_norm)
                    lbl = m_lbl.group(1).strip() if m_lbl else ""
                    core = ln_norm[: m_lbl.start()].strip() if m_lbl else ln_norm
                    hops = [h.strip() for h in re.split(r"\s*->\s*", core) if h.strip()]
                    for idx_h, (a, b) in enumerate(zip(hops, hops[1:])):
                        rels.append({"source": a, "target": b, "label": lbl if idx_h == len(hops) - 2 else ""})
                else:
                    summary_lines.append(ln)
            norm_rels = normalize_figure_relations(rels)
            nodes: list[str] = []
            for r in norm_rels:
                for k in (r["source"], r["target"]):
                    if k not in nodes:
                        nodes.append(k)
            summ = sanitize_figure_summary(" ".join(summary_lines), is_flowchart=True)
            parsed = {
                "figure_kind": "flowchart",
                "has_meaningful_data": True,
                "key_values": nodes,
                "relations": norm_rels,
                "mermaid": build_mermaid_from_relations(norm_rels, direction="TD") if norm_rels else "",
                "summary": summ,
            }
            md_f = format_visual_analysis_markdown(parsed)
            return (parsed, md_f) if md_f else (None, "")

        # Extraction des champs du format court (`- **Type** : ...`, `- **Axes** : ...`, `- **Synthèse** : ...`)
        fkind = vis_kind if vis_kind in ("chart", "schematic") else "chart"
        summary_parts: list[str] = []
        key_vals: list[str] = []
        for raw_ln in cleaned.splitlines():
            s_ln = raw_ln.strip()
            if not s_ln:
                continue
            m_kv = re.match(r"^[-*•]\s*\*\*([^*]+)\*\*\s*[:：]\s*(.+)$", s_ln)
            if m_kv:
                k_lbl, val = strip_accents(m_kv.group(1)).lower().strip(), m_kv.group(2).strip()
                if "type" in k_lbl:
                    vl = strip_accents(val).lower()
                    if "schema" in vl:
                        fkind = "schematic"
                    elif "graph" in vl or "courbe" in vl:
                        fkind = "chart"
                    elif "organigramme" in vl or "synoptique" in vl:
                        fkind = "flowchart"
                elif "legende" in k_lbl or "repere" in k_lbl:
                    key_vals.extend([x.strip() for x in re.split(r"[;,]", val) if x.strip() and x.strip().casefold() not in _VIS_PLACEHOLDER_SENTINELS])
                elif "synthese" in k_lbl:
                    summary_parts.append(val)
            else:
                summary_parts.append(re.sub(r"^[-*•]\s*", "", s_ln))

        summ = sanitize_figure_summary(" ".join(summary_parts) if summary_parts else cleaned, is_flowchart=False)
        parsed_s: dict = {
            "figure_kind": fkind,
            "has_meaningful_data": True,
            "key_values": key_vals[:20],
            "summary": summ,
        }
        if vec_info:
            if vec_info.get("x_axis_label"):
                parsed_s["x_axis_label"] = vec_info["x_axis_label"]
            if vec_info.get("x_axis_ticks"):
                parsed_s["x_axis_ticks"] = list(vec_info["x_axis_ticks"])
            if vec_info.get("y_axis_label"):
                parsed_s["y_axis_label"] = vec_info["y_axis_label"]
            if vec_info.get("y_axis_ticks"):
                parsed_s["y_axis_ticks"] = list(vec_info["y_axis_ticks"])
        md_s = format_visual_analysis_markdown(parsed_s)
        return (parsed_s, md_s) if md_s else (None, "")

    @staticmethod
    def reconcile_flowchart_with_vector_topology(parsed: dict, topo: dict | None) -> dict:
        """Aligne les relations VLM sur la topologie vectorielle réelle, nettoie `summary` et génère Mermaid en Python."""
        if not isinstance(parsed, dict):
            return parsed
        norm_rels = normalize_figure_relations(parsed.get("relations") or [])

        if topo and topo.get("edges") and topo.get("callouts"):
            solid_keys = {lbl.casefold() for _, lbl in topo.get("solid_nodes", [])}
            pure_callout_keys = {lbl.casefold() for _, lbl in topo.get("callouts", [])} - solid_keys
            filtered = [
                r for r in norm_rels
                if r["source"].casefold() not in pure_callout_keys and r["target"].casefold() not in pure_callout_keys
            ]
            by_pair: dict[tuple[str, str], dict[str, str]] = {
                (r["source"].casefold(), r["target"].casefold()): dict(r)
                for r in filtered
            }
            merged: list[dict[str, str]] = []
            seen_pairs: set[tuple[str, str]] = set()
            for e in topo["edges"]:
                pk = (e["source"].casefold(), e["target"].casefold())
                if pk in seen_pairs:
                    continue
                seen_pairs.add(pk)
                lbl = e["label"] or (by_pair[pk]["label"] if pk in by_pair else "")
                merged.append({"source": e["source"], "target": e["target"], "label": lbl})
            for r in filtered:
                pk = (r["source"].casefold(), r["target"].casefold())
                if pk not in seen_pairs:
                    seen_pairs.add(pk)
                    merged.append(r)
            norm_rels = merged

        is_fc = str(parsed.get("figure_kind") or "").strip().lower() == "flowchart"
        if "summary" in parsed:
            parsed["summary"] = sanitize_figure_summary(str(parsed.get("summary") or ""), is_flowchart=is_fc)

        if norm_rels:
            parsed["relations"] = norm_rels
            if is_fc:
                # Génération Mermaid 100 % déterministe depuis `relations` (toujours `flowchart TD` en ligne 1)
                parsed["mermaid"] = build_mermaid_from_relations(norm_rels, direction="TD")
        elif is_fc and parsed.get("mermaid"):
            parsed["mermaid"] = sanitize_mermaid_flowchart(str(parsed.get("mermaid") or ""))
        return parsed

    @staticmethod
    def sanitize_mermaid_flowchart(mermaid_raw: str) -> str:
        """
        Valide et assainit un graphe Mermaid `flowchart` :
        auto-préfixe `flowchart TD` si omis devant des arêtes valides,
        remplace tout nœud nu contenant espaces/accents/slashs par `N1["..."]`,
        et préserve les libellés d'arêtes `-->|"..."|` ou `-->|...|`.
        """
        raw = str(mermaid_raw or "").strip()
        raw = re.sub(r"^```(?:mermaid)?\s*\n?", "", raw, flags=re.I)
        raw = re.sub(r"\n?```\s*$", "", raw).strip()
        if not raw:
            return ""
        if not any(op in raw for op in ("-->", "---", "-.->", "==>")):
            return ""
        lines = [ln.rstrip() for ln in raw.splitlines() if ln.strip()]
        m_hdr = re.match(r"^(?:flowchart|graph)\s+(TD|TB|LR|RL|BT)\b(.*)$", lines[0].strip(), re.I)
        if m_hdr:
            direction = m_hdr.group(1).upper()
            body_lines = lines[1:]
        else:
            direction = "TD"
            body_lines = lines

        out_lines = [f"flowchart {direction}"]
        node_ids_by_label: dict[str, str] = {}
        defined_ids: set[str] = set()
        auto_idx = 0
        edge_split_re = re.compile(r'\s*((?:-->|---|-\.->|==>)(?:\s*\|[^|\n]+\|)?)\s*')

        def _safe_lbl(txt: str) -> str:
            s = txt.strip().strip('"').strip()
            return s.replace('"', "'")

        def _emit_node(tok: str) -> str:
            nonlocal auto_idx
            t = tok.strip().rstrip(";")
            if not t:
                return t
            # Forme explicite `ID["Label"]` ou `ID[Label]` / `ID(Label)` / `ID{Label}`
            m_explicit = re.match(r'^([A-Za-z][A-Za-z0-9_]*)\s*(\[|\(\(?|\{\{?)(.+?)(\]|\)\)?|\}\}?)$', t)
            if m_explicit:
                nid, open_br, inner, close_br = m_explicit.groups()
                lbl = _safe_lbl(inner)
                is_first = nid not in defined_ids
                defined_ids.add(nid)
                node_ids_by_label.setdefault(lbl.casefold(), nid)
                if is_first:
                    # Préserve la forme `[...]` avec guillemets systématiques (compatibilité maximale Mermaid)
                    if open_br == "[" and close_br == "]":
                        return f'{nid}["{lbl}"]'
                    return f'{nid}{open_br}"{lbl}"{close_br}'
                return nid

            if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", t) and t in defined_ids:
                return t

            lbl = _safe_lbl(t)
            key = lbl.casefold()
            if key in node_ids_by_label:
                return node_ids_by_label[key]
            auto_idx += 1
            nid = f"N{auto_idx}"
            while nid in defined_ids:
                auto_idx += 1
                nid = f"N{auto_idx}"
            defined_ids.add(nid)
            node_ids_by_label[key] = nid
            return f'{nid}["{lbl}"]'

        for ln in body_lines:
            s = ln.strip()
            if edge_split_re.search(s):
                parts = edge_split_re.split(s)
                if len(parts) >= 3 and len(parts) % 2 == 1:
                    rebuilt = [_emit_node(parts[0])]
                    for k in range(1, len(parts), 2):
                        rebuilt.append(re.sub(r"\s+", " ", parts[k]).strip())
                        rebuilt.append(_emit_node(parts[k + 1]))
                    out_lines.append("    " + " ".join(rebuilt))
                    continue
            out_lines.append("    " + s)

        return "\n".join(out_lines) if len(out_lines) >= 2 else ""

    @staticmethod
    def _normalize_log_axis_ticks(ticks: list[str]) -> list[str]:
        """Formate les puissances de 10 aplaties par PyMuPDF (`102`, `10-1`) lorsque la suite contient `1` et `10`."""
        has_base = ("1" in ticks and "10" in ticks) or any(re.fullmatch(r"10-\d+", t) for t in ticks)
        out: list[str] = []
        for t in ticks:
            if has_base and re.fullmatch(r"10([2-9]|-\d+)", t):
                out.append(f"10^{t[2:]}")
            else:
                out.append(t)
        return out

    @staticmethod
    def extract_vector_chart_axes_and_interior_nums(
        reg_bbox: tuple[float, float, float, float],
        page_words: list[tuple[float, float, float, float, str]],
    ) -> dict:
        """
        Extrait indépendamment les graduations X/Y, les libellés d'axes et les seuls nombres
        imprimés à l'intérieur du graphe (hors graduations d'axes et identifiants de séries `_`).
        """
        if not page_words or not reg_bbox:
            return {}
        fx0, fy0, fx1, fy1 = reg_bbox
        fw, fh = max(1.0, fx1 - fx0), max(1.0, fy1 - fy0)
        fwords = [
            w for w in page_words
            if fx0 - 2.0 <= (w[0] + w[2]) / 2.0 <= fx1 + 2.0
            and fy0 - 2.0 <= (w[1] + w[3]) / 2.0 <= fy1 + 2.0
        ]
        if not fwords:
            return {}

        num_tick_re = re.compile(r"^[+-]?(?:\d+(?:[.,]\d+)?|10[+-]?\d+)$")
        num_ws = [w for w in fwords if num_tick_re.match(w[4].strip())]

        # 1. Graduations horizontales X (>= 3 valeurs alignées dans la moitié inférieure)
        x_tick_groups: list[list[tuple[float, float, float, float, str]]] = []
        for w in sorted(num_ws, key=lambda z: z[3]):
            placed = False
            for g in x_tick_groups:
                if abs(w[3] - g[0][3]) <= 4.0:
                    g.append(w)
                    placed = True
                    break
            if not placed:
                x_tick_groups.append([w])
        x_axis_ws = [g for g in x_tick_groups if len(g) >= 3 and g[0][3] >= fy0 + 0.55 * fh]

        # 2. Graduations verticales Y (>= 3 valeurs alignées près d'un axe vertical gauche/centre/droit)
        y_tick_groups: list[list[tuple[float, float, float, float, str]]] = []
        for w in sorted(num_ws, key=lambda z: z[0]):
            placed = False
            for g in y_tick_groups:
                if abs(w[0] - g[0][0]) <= 6.0 or abs(w[2] - g[0][2]) <= 6.0:
                    g.append(w)
                    placed = True
                    break
            if not placed:
                y_tick_groups.append([w])
        y_axis_ws = [
            g for g in y_tick_groups
            if len(g) >= 3 and (
                min(w[0] for w in g) <= fx0 + 0.28 * fw
                or max(w[2] for w in g) >= fx1 - 0.22 * fw
                or (fx0 + 0.45 * fw <= min(w[0] for w in g) <= fx0 + 0.65 * fw)
            )
        ]

        tick_ids = {id(w) for g in (x_axis_ws + y_axis_ws) for w in g}
        series_id_re = re.compile(r"^[A-Za-z0-9]+_[A-Za-z0-9_]+$")

        # Exclut aussi les mots du titre/légende de chaque sous-graphe et les étiquettes d'axes
        x_ticks: list[str] = []
        x_tick_y1 = fy1
        if x_axis_ws:
            main_xg = x_axis_ws[-1]
            x_tick_y1 = max(w[3] for w in main_xg)
            x_ticks = _normalize_log_axis_ticks([w[4].strip() for w in sorted(main_xg, key=lambda z: z[0])])

        y_ticks: list[str] = []
        left_yg: list[tuple[float, float, float, float, str]] = []
        if y_axis_ws:
            left_yg = min(y_axis_ws, key=lambda g: sum(w[0] for w in g) / len(g))
            y_ticks = _normalize_log_axis_ticks([w[4].strip() for w in sorted(left_yg, key=lambda z: -z[1])])

        # Extraction prudente des libellés d'axes X et Y
        x_axis_label = ""
        if x_axis_ws:
            below_ws = [
                w for w in fwords
                if id(w) not in tick_ids and w[1] >= x_tick_y1 - 4.0 and w[3] <= fy1 + 2.0
            ]
            # Groupe par ligne puis écart horizontal > 14 pt pour séparer `ρ résistivité μ perméabilité` de `f (Hz)`
            below_rows: list[list[tuple[float, float, float, float, str]]] = []
            for w in sorted(below_ws, key=lambda z: (round(z[1] / 4.0), z[0])):
                if below_rows and abs(w[1] - below_rows[-1][0][1]) <= 5.0 and -2.0 <= (w[0] - below_rows[-1][-1][2]) <= 14.0:
                    below_rows[-1].append(w)
                else:
                    below_rows.append([w])
            cand_x_lbls = [" ".join(it[4] for it in seg).strip() for seg in below_rows]
            cand_x_lbls = [
                c for c in cand_x_lbls
                if c and not re.search(r"(?:résistivité|perméabilité)", c, re.I)
            ]
            if cand_x_lbls:
                x_axis_label = max(cand_x_lbls, key=lambda c: (1 if "(" in c else 0, len(c)))

        y_axis_label = ""
        if left_yg:
            y_min_x = min(w[0] for w in left_yg)
            y_max_y = max(w[3] for w in left_yg)
            left_lbl_ws = [
                w for w in fwords
                if id(w) not in tick_ids and w[2] <= y_min_x + 4.0 and w[3] <= y_max_y + 4.0 and w[1] >= fy0 + 2.0
            ]
            if left_lbl_ws:
                # Axe Y vertical empilé (ex: `(mm)` au-dessus de `δ` lu de bas en haut) vs horizontal (`FTI_t`)
                if len(left_lbl_ws) >= 2 and (max(w[2] for w in left_lbl_ws) - min(w[0] for w in left_lbl_ws)) <= 18.0:
                    left_lbl_ws.sort(key=lambda z: -z[1])
                else:
                    left_lbl_ws.sort(key=lambda z: (round(z[1] / 4.0), z[0]))
                y_axis_label = " ".join(w[4] for w in left_lbl_ws).strip()

        interior_ws = [
            w for w in fwords
            if id(w) not in tick_ids and not series_id_re.match(w[4].strip())
        ]
        interior_point_nums = extract_numeric_tokens(" ".join(w[4].replace(",", ".") for w in interior_ws))

        return {
            "x_axis_ticks": x_ticks,
            "y_axis_ticks": y_ticks,
            "x_axis_label": x_axis_label,
            "y_axis_label": y_axis_label,
            "interior_point_nums": interior_point_nums,
        }

    @staticmethod
    def verify_and_enrich_chart_data(
        parsed: dict,
        page_words: list[tuple[float, float, float, float, str]] | None = None,
        reg_bbox: tuple[float, float, float, float] | None = None,
        force_chart: bool = False,
    ) -> dict:
        """
        Vérifie les coordonnées numériques de points après génération VLM et restaure les graduations imprimées :
        - rejette tout couple `(x, y)` approximatif (`≈`, `~`) ou non rattachable à une étiquette sur point ;
        - ne tient pas compte des graduations présentes uniquement sur les axes ;
        - conserve indépendamment les séries (`legend`), unités et graduations (`x_axis_ticks`, `y_axis_ticks`).
        """
        if not isinstance(parsed, dict):
            return parsed

        vec_info = (
            extract_vector_chart_axes_and_interior_nums(reg_bbox, page_words)
            if (page_words and reg_bbox)
            else {}
        )

        if not (parsed.get("x_axis_ticks") or []) and vec_info.get("x_axis_ticks"):
            parsed["x_axis_ticks"] = list(vec_info["x_axis_ticks"])
        if not (parsed.get("y_axis_ticks") or []) and vec_info.get("y_axis_ticks"):
            parsed["y_axis_ticks"] = list(vec_info["y_axis_ticks"])
        if not _clean_vis_field(parsed.get("x_axis_label")) and vec_info.get("x_axis_label"):
            parsed["x_axis_label"] = vec_info["x_axis_label"]
        if not _clean_vis_field(parsed.get("y_axis_label")) and vec_info.get("y_axis_label"):
            parsed["y_axis_label"] = vec_info["y_axis_label"]

        has_vec = bool(vec_info)
        interior_nums: set[str] = vec_info.get("interior_point_nums", set()) if has_vec else set()
        approx_pat = re.compile(r"[≈~≃]|\b(?:environ|approx(?:\.|imately)?)\b", re.I)
        pair_pat = re.compile(
            r"\(\s*([^(),;\n]{0,16}?[+-]?\d+(?:[.,]\d+)?)\s*[,;]\s*([^(),;\n]{0,16}?[+-]?\d+(?:[.,]\d+)?)\s*\)"
        )
        approx_val_pat = re.compile(
            r"\b(?:[xyτδ]|FTI_t)\s*[≈~≃]\s*[+-]?\d+(?:[.,]\d+)?(?:\s*(?:mm|µm|Hz|kHz|MHz|dB))?",
            re.I,
        )

        def _clean_point_pairs(txt: str) -> str:
            def _repl_pair(m: re.Match) -> str:
                full, a_part, b_part = m.group(0), m.group(1), m.group(2)
                if approx_pat.search(full):
                    return ""
                nx = extract_numeric_tokens(a_part.replace(",", "."))
                ny = extract_numeric_tokens(b_part.replace(",", "."))
                if not nx or not ny:
                    return full
                if has_vec and (nx <= interior_nums) and (ny <= interior_nums):
                    return full
                return ""

            out = pair_pat.sub(_repl_pair, txt)
            out = approx_val_pat.sub("", out)
            out = re.sub(r"\(\s*\)", "", out)
            out = re.sub(r"\s*,\s*(?=,|$)", "", out)
            out = re.sub(r":\s*(?=,|;|$)", "", out)
            return re.sub(r"\s{2,}", " ", out).strip(" ,;")

        legend_tokens = set()
        for leg in parsed.get("legend") or []:
            legend_tokens.update(WORD_RE.findall(strip_accents(str(leg)).casefold()))

        cleaned_kvs: list[str] = []
        for kv in parsed.get("key_values") or []:
            kv_s = _clean_vis_field(kv)
            if not kv_s:
                continue
            kv_clean = _clean_point_pairs(kv_s)
            if not kv_clean:
                continue
            if legend_tokens:
                kv_toks = set(WORD_RE.findall(strip_accents(kv_clean).casefold()))
                if kv_toks and (kv_toks <= legend_tokens):
                    continue
            cleaned_kvs.append(kv_clean)
        parsed["key_values"] = cleaned_kvs

        summary = _clean_vis_field(parsed.get("summary"))
        if summary:
            parsed["summary"] = _clean_point_pairs(summary)

        has_chart_content = any(
            [
                _clean_vis_field(parsed.get("title")),
                _clean_vis_field(parsed.get("x_axis_label")),
                _clean_vis_field(parsed.get("y_axis_label")),
                parsed.get("x_axis_ticks"),
                parsed.get("y_axis_ticks"),
                parsed.get("legend"),
                parsed.get("key_values"),
                parsed.get("summary"),
            ]
        )
        if force_chart and has_chart_content:
            parsed["figure_kind"] = "chart"
            parsed["has_meaningful_data"] = True

        return parsed

    @staticmethod
    def format_visual_analysis_markdown(
        data: dict | None,
        *,
        enable_verbatim_figure_labels: bool = True,
    ) -> str:
        """
        Transforme la sortie structurée (`AnalyzeChart` / `AnalyzeFlowchart` / `AnalyzeSchematic` / `AnalyzeFigureAuto`)
        en synthèse Markdown concise et indexable RAG. Retourne '' pour une photo/logo sans données.
        """
        if not isinstance(data, dict):
            return ""
        kind = str(data.get("figure_kind") or "").strip().lower()
        has_data = bool(data.get("has_meaningful_data", False))
        title = _clean_vis_field(data.get("title"))
        chart_type = _clean_vis_field(data.get("chart_type"))
        x_lbl = _clean_vis_field(data.get("x_axis_label"))
        x_ticks = [_clean_vis_field(x) for x in (data.get("x_axis_ticks") or []) if _clean_vis_field(x)]
        y_lbl = _clean_vis_field(data.get("y_axis_label"))
        y_ticks = [_clean_vis_field(y) for y in (data.get("y_axis_ticks") or []) if _clean_vis_field(y)]
        legend = [_clean_vis_field(l) for l in (data.get("legend") or []) if _clean_vis_field(l)]
        key_vals = [_clean_vis_field(v) for v in (data.get("key_values") or []) if _clean_vis_field(v)]
        raw_verbatim = data.get("verbatim_labels") or []
        verbatim_labels: list[str] = []
        if enable_verbatim_figure_labels and isinstance(raw_verbatim, list):
            seen_exact: set[str] = set()
            if title:
                seen_exact.add(title)
            for item in legend:
                seen_exact.add(item)
            for item in key_vals:
                seen_exact.add(item)
            for raw_v in raw_verbatim:
                cleaned_v = _clean_vis_field(raw_v)
                if not cleaned_v or FIGURE_PROMPT_LEAK_RE.search(cleaned_v):
                    continue
                if cleaned_v not in seen_exact:
                    seen_exact.add(cleaned_v)
                    verbatim_labels.append(cleaned_v)
        raw_relations = data.get("relations") or []
        relations = [format_relation_entry(r) for r in raw_relations if format_relation_entry(r)]
        norm_rels = normalize_figure_relations(raw_relations)
        if not kind and norm_rels and not (x_lbl or y_lbl or x_ticks or y_ticks or chart_type):
            kind = "flowchart"
            data["figure_kind"] = "flowchart"
            if not has_data:
                has_data = True
                data["has_meaningful_data"] = True
        summary = sanitize_figure_summary(
            str(data.get("summary") or ""),
            is_flowchart=(kind == "flowchart"),
        )
        if summary and summary.replace(r"\$", "").count("$$") % 2 != 0:
            summary = re.sub(r"(?<!\\)\$\$", "", summary).strip()
        if "summary" in data:
            data["summary"] = summary

        raw_mermaid = sanitize_mermaid_flowchart(str(data.get("mermaid") or ""))
        if kind == "flowchart" and norm_rels:
            mermaid_valid = build_mermaid_from_relations(norm_rels, direction="TD")
            if mermaid_valid:
                data["mermaid"] = mermaid_valid
        else:
            mermaid_valid = raw_mermaid

        if kind in ("photo", "logo") and not has_data and not (key_vals or verbatim_labels or relations or x_lbl or y_lbl or mermaid_valid):
            return ""
        if not any([title, x_lbl, y_lbl, legend, key_vals, verbatim_labels, relations, summary, mermaid_valid]):
            return ""

        lines: list[str] = []
        if kind == "chart":
            hdr = f"Graphique ({chart_type})" if chart_type else "Graphique"
        elif kind == "flowchart":
            hdr = "Organigramme / Synoptique"
        elif kind == "schematic":
            hdr = "Schéma technique"
        else:
            hdr = "Figure technique"
        if title:
            hdr += f" : {title}"
        lines.append(f"- **Type** : {hdr}")

        if kind != "flowchart":
            if x_lbl or x_ticks:
                x_part = x_lbl or "Axe X"
                if x_ticks:
                    x_part += f" [{', '.join(x_ticks[:10])}]"
                lines.append(f"- **Axe X** : {x_part}")
            if y_lbl or y_ticks:
                y_part = y_lbl or "Axe Y"
                if y_ticks:
                    y_part += f" [{', '.join(y_ticks[:10])}]"
                lines.append(f"- **Axe Y** : {y_part}")
        if legend:
            lines.append(f"- **Légende** : {', '.join(legend[:12])}")
        if key_vals:
            if data.get("values_estimated"):
                lines.append(
                    "- **Valeurs lues sur la courbe (estimées par le modèle, non vérifiées)** : "
                    + " ; ".join(key_vals[:40])
                )
            else:
                lines.append("- **Valeurs / repères clés** : " + " ; ".join(key_vals[:20]))
        if verbatim_labels:
            lines.append("- **Textes littéraux relevés** : " + " ; ".join(verbatim_labels[:40]))
        if relations:
            lines.append("- **Relations** : " + " ; ".join(relations[:40]))
        if summary:
            # la synthèse est une interprétation générée (Qwen comme LightOn), jamais une transcription
            lines.append(f"- **Synthèse (générée, non vérifiée)** : {summary}")
        if mermaid_valid:
            lines.append(f"\n```mermaid\n{mermaid_valid}\n```")
        return "\n".join(lines)

    @staticmethod
    def _extract_html_table_rows_simple(html_str: str) -> list[list[str]]:
        """Extrait les lignes/cellules d'un `<table>` HTML (ex: courbe convertie en tableau par LightOnOCR-3)."""
        if not html_str or "<table" not in html_str.lower():
            return []
        from html.parser import HTMLParser

        class _P(HTMLParser):
            def __init__(self):
                super().__init__()
                self.rows: list[list[str]] = []
                self._row: list[str] | None = None
                self._cell: list[str] | None = None

            def handle_starttag(self, tag, attrs):
                t = tag.lower()
                if t == "tr":
                    self._row = []
                elif t in ("td", "th") and self._row is not None:
                    self._cell = []

            def handle_endtag(self, tag):
                t = tag.lower()
                if t in ("td", "th") and self._cell is not None and self._row is not None:
                    self._row.append(re.sub(r"\s+", " ", "".join(self._cell)).strip())
                    self._cell = None
                elif t == "tr" and self._row is not None:
                    if any(c for c in self._row):
                        self.rows.append(self._row)
                    self._row = None

            def handle_data(self, data):
                if self._cell is not None:
                    self._cell.append(data)

        parser = _P()
        try:
            parser.feed(html_str)
        except Exception:
            return []
        return parser.rows

    @staticmethod
    def parse_lighton_grounding_to_triage_plan(raw_text: str) -> dict | None:
        """
        Convertit une sortie LightOnOCR-3 en mode `"grounding"` (`![label](x1,y1,x2,y2)`)
        en `PageTriagePlan` compatible avec `apply_page_triage_plan` (remplace le JSON `PAGE_TRIAGE_PROMPT`).
        """
        blocks = parse_lighton_grounding_blocks(raw_text)
        if not blocks:
            return None

        # Normalise les ordonnées en [0, 1000] (LightOnOCR-3 émet généralement 0..1000, parfois px <= 2048)
        all_coords = [c for b in blocks if b["bbox"] is not None for c in b["bbox"]]
        max_c = max(all_coords) if all_coords else 1000.0
        scale = (1000.0 / max(1000.0, max_c)) if max_c > 1050.0 else 1.0

        def _norm_y_span(b_list: list[dict]) -> list[float]:
            ys = [b["bbox"] for b in b_list if b["bbox"] is not None]
            if not ys:
                return []
            y0 = max(0.0, min(1000.0, min(bb[1] for bb in ys) * scale))
            y1 = max(0.0, min(1000.0, max(bb[3] for bb in ys) * scale))
            return [round(y0, 1), round(y1, 1)] if (y1 - y0) >= 95.0 else []

        full_text = "\n".join(b["content"] for b in blocks if b["content"])
        non_empty_lines = [ln.strip() for ln in full_text.splitlines() if ln.strip()]

        # Détection TOC
        dot_hits = sum(1 for ln in non_empty_lines if _TOC_LEADER_LINE_RE.search(ln))
        toc_hdr = bool(
            non_empty_lines
            and any(
                re.search(r"\b(?:sommaire|table\s+des\s+mati[èe]res|table\s+of\s+contents|contents)\b", ln, re.I)
                for ln in non_empty_lines[:5]
            )
        )
        if (dot_hits >= 5 and dot_hits / max(1, len(non_empty_lines)) >= 0.35) or (
            toc_hdr and dot_hits >= 3
        ):
            return {
                "page_kind": "toc",
                "has_missed_table": False,
                "has_chart_or_schematic": False,
                "figure_subtype": "none",
                "needs_vertical_split": False,
                "table_bbox_y_norm": [],
                "figure_bbox_y_norm": [],
            }

        table_blocks = [
            b for b in blocks
            if b["label"] in ("table", "tabular") or "<table" in (b["content"] or "").lower()
        ]
        # Une table générée à l'intérieur d'un bloc `image`/`chart` indique une courbe/figure, pas un tableau autonome
        pure_table_blocks = [
            b for b in table_blocks if b["label"] not in ("image", "figure", "chart", "picture", "diagram")
        ]
        fig_blocks = [
            b for b in blocks
            if b["label"] in ("image", "figure", "chart", "diagram", "picture", "graphic", "plot")
        ]

        chart_kw_re = re.compile(
            r"\b(?:graph|chart|plot|curve|courbe|spectre|spectrum|histogram|bar\s+chart|line\s+chart|axes?|axis|abscisse|ordonn[ée]e)\b",
            re.I,
        )
        flow_kw_re = re.compile(
            r"\b(?:flowchart|organigramme|synoptique|workflow|block\s+diagram|arrows?|fl[èe]ches?)\b",
            re.I,
        )
        schem_kw_re = re.compile(
            r"\b(?:schematic|sch[ée]ma|diagram|diagramme|cross[- ]?section|coupe|montage|circuit|apparatus|weld|soudure)\b",
            re.I,
        )
        photo_only_re = re.compile(
            r"\b(?:photograph|photo\s+of|logo|emblem|icon|portrait|micrograph)\b",
            re.I,
        )

        best_fig_sub = "none"
        meaningful_figs: list[dict] = []
        for fb in fig_blocks:
            fc = fb["content"] or ""
            if flow_kw_re.search(fc):
                meaningful_figs.append(fb)
                best_fig_sub = "flowchart"
            elif chart_kw_re.search(fc) or "<table" in fc.lower():
                meaningful_figs.append(fb)
                if best_fig_sub != "flowchart":
                    best_fig_sub = "chart"
            elif schem_kw_re.search(fc):
                meaningful_figs.append(fb)
                if best_fig_sub == "none":
                    best_fig_sub = "schematic"
            elif fc and not photo_only_re.search(fc) and len(WORD_RE.findall(fc)) >= 8:
                meaningful_figs.append(fb)
                if best_fig_sub == "none":
                    best_fig_sub = "schematic"

        has_missed_table = bool(pure_table_blocks)
        has_chart_or_schematic = bool(meaningful_figs)
        table_span = _norm_y_span(pure_table_blocks)
        fig_span = _norm_y_span(meaningful_figs)

        qcm_hits = sum(1 for ln in non_empty_lines if re.match(r"^(?:[-*•☐□☑]\s*)?[A-Ea-e][.)]\s+\S", ln))
        if has_missed_table and (
            not fig_blocks and (len(pure_table_blocks) >= len(blocks) * 0.5 or (table_span and (table_span[1] - table_span[0]) >= 520.0))
        ):
            page_kind = "table_dominant"
        elif has_missed_table:
            page_kind = "mixed_table"
        elif has_chart_or_schematic:
            page_kind = "mixed_figure"
        elif qcm_hits >= 4:
            page_kind = "qcm"
        else:
            page_kind = "prose"

        needs_vertical_split = (page_kind == "prose") and len(non_empty_lines) > 35

        return {
            "page_kind": page_kind,
            "has_missed_table": has_missed_table,
            "has_chart_or_schematic": has_chart_or_schematic,
            "figure_subtype": best_fig_sub if has_chart_or_schematic else "none",
            "needs_vertical_split": needs_vertical_split,
            "table_bbox_y_norm": table_span,
            "figure_bbox_y_norm": fig_span,
        }

    @staticmethod
    def _extract_mermaid_graph(raw_text: str) -> tuple[list[dict[str, str]], list[str], str]:
        """
        lit un graphe Mermaid (```mermaid … ``` ou bloc `mermaid` mal clôturé) émis par LightOnOCR-3
        en transcription. Retourne (relations {source, target, label}, libellés des nœuds, texte restant).
        """
        text = raw_text or ""
        m = re.search(r"(?:```\s*)?mermaid\s*\n\s*((?:graph|flowchart)\b.*?)(?:```|\Z)", text, re.S | re.I)
        if not m:
            return [], [], text
        body = m.group(1)
        rest = (text[: m.start()] + "\n" + text[m.end():]).strip()
        node_re = re.compile(
            r"([A-Za-z_][\w-]*)\s*(?:\[\[?\s*\"?([^\]\"]*)\"?\s*\]\]?|\(\(?\s*\"?([^)\"]*)\"?\s*\)\)?|\{\s*\"?([^}\"]*)\"?\s*\})"
        )
        edge_re = re.compile(
            r"^(?P<l>.+?)\s*(?:-{2,}>|={2,}>|-\.+->|-{3,})\s*(?:\|\s*\"?(?P<lab>[^|\"]*)\"?\s*\|)?\s*(?P<r>.+?)\s*;?$"
        )
        labels: dict[str, str] = {}

        def _clean(lbl: str) -> str:
            return re.sub(r"\s+", " ", re.sub(r"<br\s*/?>", " ", lbl or "", flags=re.I)).strip()

        def _resolve(side: str) -> str:
            side = side.strip()
            nm = node_re.search(side)
            if nm:
                nid = nm.group(1)
                lbl = _clean(next((g for g in nm.groups()[1:] if g), "")) or nid
                labels[nid] = lbl
                return lbl
            nid = re.sub(r"[^\w-]", "", side)
            return labels.get(nid, nid)

        for ln in body.splitlines():
            ln = ln.strip()
            if not ln or re.match(r"^(?:graph|flowchart)\b", ln, re.I) or ln.startswith(("%%", "classDef", "style ", "class ")):
                continue
            for nm in node_re.finditer(ln):
                lbl = _clean(next((g for g in nm.groups()[1:] if g), ""))
                if lbl:
                    labels[nm.group(1)] = lbl
        relations: list[dict[str, str]] = []
        for ln in body.splitlines():
            em = edge_re.match(ln.strip())
            if not em:
                continue
            src, dst = _resolve(em.group("l")), _resolve(em.group("r"))
            if src and dst and src != dst:
                relations.append({"source": src, "target": dst, "label": _clean(em.group("lab") or "")})
        node_labels = list(dict.fromkeys(v for v in labels.values() if v))
        return relations, node_labels, rest

    @staticmethod
    def parse_lighton_figure_grounding_to_structured(
        raw_text: str,
        *,
        expected_kind: str = "figure_auto",
        caption_ctx: str = "",
        vec_txt: str = "",
    ) -> dict | None:
        """
        Convertit la sortie LightOnOCR-3 (mode `"grounding"` ou transcription) d'une figure
        en dictionnaire `FigureUnifiedSchema` / `FlowchartAnalysisSchema` prêt pour
        `verify_and_enrich_chart_data`, `reconcile_flowchart_with_vector_topology` et `format_visual_analysis_markdown`.
        """
        mermaid_rels, mermaid_labels, raw_text = FigureAnalyzer._extract_mermaid_graph(raw_text)
        blocks = parse_lighton_grounding_blocks(raw_text) if raw_text.strip() else []
        if not blocks and not mermaid_rels:
            return None

        cleaned_all = strip_lighton_grounding_tags(raw_text)
        if (not cleaned_all or is_empty_ocr_comment(cleaned_all)) and not mermaid_rels:
            return None
        # Ne jamais interpréter un fragment JSON tronqué (`{incomplet`) comme une sortie LightOnOCR-3
        if cleaned_all.lstrip().startswith("{") and not cleaned_all.rstrip().endswith("}"):
            return None

        title = ""
        chart_type = ""
        legend: list[str] = []
        verbatim_labels: list[str] = []
        key_values: list[str] = []
        relations: list[dict[str, str]] = []
        summary_parts: list[str] = []
        has_chart_table = False

        arrow_re = re.compile(r"^(.{2,80}?)\s*(?:-->|->|→|⇒|=>)\s*(.{2,80}?)(?:\s*\(([^()]{1,60})\))?$")
        kv_re = re.compile(r"^([^:\n]{2,48}?)\s*:\s*([^\n]{1,90})$")
        photo_only_re = re.compile(
            r"^(?:a\s+|an\s+|the\s+|une?\s+)?(?:photo(?:graph)?|micrograph|radiograph|logo|icon|emblem)\b",
            re.I,
        )

        seen_v: set[str] = set()
        seen_kv: set[str] = set()
        relations.extend(mermaid_rels)

        def _add_verbatim(s: str) -> None:
            sc = _clean_vis_field(re.sub(r"^[#>*\s-]+|\*+$", "", s))
            if sc and len(sc) <= 140 and sc not in seen_v:
                seen_v.add(sc)
                verbatim_labels.append(sc)

        def _add_kv(s: str) -> None:
            sc = _clean_vis_field(s)
            if sc and len(sc) <= 120 and sc.casefold() not in seen_kv:
                seen_kv.add(sc.casefold())
                key_values.append(sc)

        for m_lbl in mermaid_labels:
            _add_verbatim(m_lbl)

        for blk in blocks:
            lbl = blk["label"]
            content = (blk["content"] or "").strip()
            if not content:
                continue

            # 1. Tableau HTML extrait d'un graphique/courbe par LightOnOCR-3
            if "<table" in content.lower():
                rows = FigureAnalyzer._extract_html_table_rows_simple(content)
                if rows:
                    has_chart_table = True
                    headers = [c for c in rows[0] if c]
                    for h in headers[1:10]:
                        if h not in legend:
                            legend.append(h)
                    for h in headers[:10]:
                        _add_verbatim(h)
                    # Résume les séries / étiquettes de lignes imprimées sans exploser le bloc
                    for r in rows[1:41]:
                        if len(r) >= 2 and r[0]:
                            _add_kv(f"{r[0]} : {', '.join(c for c in r[1:5] if c)}")
                # Texte éventuel hors <table>
                non_tbl = re.sub(r"<table\b[^>]*>.*?</table>", "", content, flags=re.I | re.S).strip()
                if non_tbl:
                    content = non_tbl
                else:
                    continue

            # 2. Descriptions visuelles produites par LightOnOCR-3 sur `![image](...)`
            if lbl in ("image", "figure", "picture", "chart", "diagram", "graphic"):
                desc = re.sub(r"</?figure\b[^>]*>", " ", content, flags=re.I)
                desc = re.sub(r"(?:^|\n)\s*#{1,6}\s*Figure\s*[–—:-]?\s*[^\n]*", " ", desc, flags=re.I)
                desc = re.sub(r"\*?\s*Type\s*:\s*[A-Za-zÀ-ÿ_-]+\s*\*?", " ", desc, flags=re.I)
                desc = re.sub(r"^\[|\]$", "", desc).strip()
                desc = re.sub(r"\s+", " ", desc)
                if desc:
                    summary_parts.append(desc)
                continue

            # 3. Titres / textes / formules / étiquettes imprimés sur la figure
            for ln in content.splitlines():
                s = re.sub(r"^[ \t]*[-*•■]\s*", "", ln).strip()
                if not s:
                    continue
                if lbl in ("title", "header") and not title and len(s) <= 120:
                    title = re.sub(r"^#+\s*", "", s).strip("* ")
                    _add_verbatim(title)
                    continue
                m_arr = arrow_re.match(s)
                if m_arr:
                    relations.append(
                        {
                            "source": m_arr.group(1).strip(),
                            "target": m_arr.group(2).strip(),
                            "label": (m_arr.group(3) or "").strip(),
                        }
                    )
                    continue
                m_kv = kv_re.match(s)
                if m_kv and len(s) <= 110:
                    _add_kv(f"{m_kv.group(1).strip()} : {m_kv.group(2).strip()}")
                    _add_verbatim(s)
                    continue
                if len(s) <= 120:
                    _add_verbatim(s)
                    if re.search(r"\d|(?:°C|Hz|kHz|MHz|mm|µm|MPa|dB|ISO|EN|NF)", s):
                        _add_kv(s)
                elif not summary_parts:
                    summary_parts.append(s)

        # Détermine `figure_kind` en combinant l'indice Docling/légende et la sortie LightOnOCR-3
        joined_summary = " ".join(summary_parts).strip()
        joined_all = f"{caption_ctx}\n{joined_summary}\n{vec_txt}"
        if expected_kind == "flowchart" or relations:
            fig_kind = "flowchart"
        elif expected_kind == "chart" or has_chart_table or re.search(
            r"\b(?:graph|chart|plot|curve|courbe|spectre|spectrum|histogram|bar\s+chart|line\s+chart|axes?|abscisse|ordonn[ée]e)\b",
            joined_all,
            re.I,
        ):
            fig_kind = "chart"
            if re.search(r"\b(?:bar\s+chart|histogram|histogramme)\b", joined_all, re.I):
                chart_type = "bar"
            elif re.search(r"\b(?:spectrum|spectre)\b", joined_all, re.I):
                chart_type = "spectrum"
            elif re.search(r"\b(?:scatter|nuage)\b", joined_all, re.I):
                chart_type = "scatter"
            else:
                chart_type = "line"
        elif expected_kind == "schematic" or re.search(
            r"\b(?:schematic|sch[ée]ma|diagram|diagramme|coupe|montage|dispositif|weld|soudure)\b",
            joined_all,
            re.I,
        ):
            fig_kind = "schematic"
        elif photo_only_re.match(joined_summary) and not (verbatim_labels or key_values or relations or has_chart_table):
            return {
                "figure_kind": "photo",
                "has_meaningful_data": False,
                "title": "",
                "chart_type": "",
                "x_axis_label": "",
                "x_axis_ticks": [],
                "y_axis_label": "",
                "y_axis_ticks": [],
                "legend": [],
                "verbatim_labels": [],
                "key_values": [],
                "relations": [],
                "summary": "",
            }
        else:
            fig_kind = "schematic" if (verbatim_labels or key_values) else "other"

        # Synthèse concise (1-2 phrases max)
        summary = ""
        if joined_summary:
            sents = re.split(r"(?<=[.!?])\s+", joined_summary)
            summary = " ".join(sents[:2]).strip()[:360]

        has_data = bool(
            title or legend or key_values or verbatim_labels or relations or summary
        )
        if not has_data:
            return None

        return {
            "figure_kind": fig_kind,
            "has_meaningful_data": has_data,
            "title": title,
            "chart_type": chart_type,
            "x_axis_label": "",
            "x_axis_ticks": [],
            "y_axis_label": "",
            "y_axis_ticks": [],
            "legend": legend[:12],
            "verbatim_labels": verbatim_labels[:40],
            "key_values": key_values[:40],
            "relations": normalize_figure_relations(relations),
            "summary": sanitize_figure_summary(summary, is_flowchart=(fig_kind == "flowchart")),
            # tableau HTML issu d'une courbe = lecture graphique estimée par le VLM, pas une donnée imprimée
            "values_estimated": bool(has_chart_table and fig_kind == "chart"),
        }

    @staticmethod
    def parse_lighton_table_band_to_structured(
        raw_text: str,
        *,
        expected_count: int = 1,
    ) -> dict | None:
        """
        Convertit une sortie LightOnOCR-3 `"grounding"` d'une bande de croquis normatifs (ex: ISO 6520-1)
        en objet `TableIllustrationBandSchema` (`ref_codes`, `sketch_count`, `sketches`, `summary`).
        """
        blocks = parse_lighton_grounding_blocks(raw_text)
        if not blocks:
            return None

        # Trie de gauche à droite lorsque des bbox sont disponibles
        ordered = sorted(blocks, key=lambda b: (b["bbox"][0] if b["bbox"] is not None else 1e9))
        full_clean = strip_lighton_grounding_tags(raw_text)
        if not full_clean:
            return None
        if full_clean.lstrip().startswith("{") and not full_clean.rstrip().endswith("}"):
            return None

        code_re = re.compile(r"\b(\d{3,4}[a-z]?)\b")
        ref_codes: list[str] = []
        seen_codes: set[str] = set()
        sketches: list[dict[str, str]] = []
        desc_pool: list[str] = []

        for blk in ordered:
            raw_c = re.sub(r"^\[|\]$", "", (blk["content"] or "")).strip()
            if not raw_c:
                continue
            had_html_markup = bool(re.search(r"<(?:table|tr|t[dh]|div|p|span)\b", raw_c, re.I))
            content = re.sub(r"</?[A-Za-z][\w:-]*(?:\s+[^<>]*?)?\s*/?>", " ", raw_c)
            content = re.sub(r"\s+", " ", content).strip()
            if not content:
                continue
            # Interdit d'inventer une géométrie tubulaire absente du texte imprimé
            content = re.sub(r"\bstructure\s+tubulaire\s+ou\s+cylindrique\b", "coupe de soudure", content, flags=re.I)
            codes_in_blk = code_re.findall(content)
            alpha_words = re.findall(r"[A-Za-zÀ-ÿ]{3,}", content)
            for c in codes_in_blk:
                if c not in seen_codes:
                    seen_codes.add(c)
                    ref_codes.append(c)
            # Rejette tout bloc purement HTML/numérique sans prose descriptive (ex: `300000 <div style=...>2016</div>`)
            # tout en conservant les `ref_codes` normatifs valides (3-4 chiffres) déjà collectés ci-dessus.
            if had_html_markup and len(alpha_words) < 2:
                continue
            if had_html_markup:
                content = re.sub(r"\b\d{5,}\b", " ", content)
                content = re.sub(r"\s+", " ", content).strip()
                if not content:
                    continue
            if (blk["label"] in ("image", "figure", "picture", "diagram") and (len(alpha_words) >= 2 or codes_in_blk)) or len(alpha_words) >= 3:
                desc_clean = content[:220]
                desc_pool.append(desc_clean)
                sketches.append(
                    {
                        "ref_code": codes_in_blk[0] if codes_in_blk else "",
                        "description": desc_clean,
                    }
                )

        if not sketches and ref_codes:
            for c in ref_codes:
                sketches.append({"ref_code": c, "description": f"Croquis normatif repère {c}"})
        elif ref_codes and sketches:
            # Associe les codes orphelins de gauche à droite aux croquis sans ref_code
            unassigned = [c for c in ref_codes if not any(sk["ref_code"] == c for sk in sketches)]
            for sk in sketches:
                if not sk["ref_code"] and unassigned:
                    sk["ref_code"] = unassigned.pop(0)

        if not ref_codes and not sketches:
            return None

        summary = desc_pool[0] if desc_pool else f"Bande de {max(len(sketches), expected_count)} croquis normatif(s)."
        return {
            "ref_codes": ref_codes,
            "sketch_count": max(len(sketches), len(ref_codes), 1),
            "sketches": sketches[: max(expected_count + 2, 6)],
            "summary": summary[:260],
        }

# Alias rétro-compatibles vers les méthodes de classe
parse_json_lenient = FigureAnalyzer.parse_json_lenient
_clean_vis_field = FigureAnalyzer._clean_vis_field
normalize_figure_relations = FigureAnalyzer.normalize_figure_relations
format_relation_entry = FigureAnalyzer.format_relation_entry
build_mermaid_from_relations = FigureAnalyzer.build_mermaid_from_relations
extract_vector_flowchart_topology = FigureAnalyzer.extract_vector_flowchart_topology
sanitize_figure_summary = FigureAnalyzer.sanitize_figure_summary
parse_short_figure_retry = FigureAnalyzer.parse_short_figure_retry
reconcile_flowchart_with_vector_topology = FigureAnalyzer.reconcile_flowchart_with_vector_topology
sanitize_mermaid_flowchart = FigureAnalyzer.sanitize_mermaid_flowchart
_normalize_log_axis_ticks = FigureAnalyzer._normalize_log_axis_ticks
extract_vector_chart_axes_and_interior_nums = FigureAnalyzer.extract_vector_chart_axes_and_interior_nums
verify_and_enrich_chart_data = FigureAnalyzer.verify_and_enrich_chart_data
format_visual_analysis_markdown = FigureAnalyzer.format_visual_analysis_markdown
parse_lighton_grounding_to_triage_plan = FigureAnalyzer.parse_lighton_grounding_to_triage_plan
parse_lighton_figure_grounding_to_structured = FigureAnalyzer.parse_lighton_figure_grounding_to_structured
parse_lighton_table_band_to_structured = FigureAnalyzer.parse_lighton_table_band_to_structured

__all__ = [
    "FigureAnalyzer",
    "_VIS_PLACEHOLDER_SENTINELS",
    "FIGURE_PROMPT_LEAK_RE",
    "parse_json_lenient",
    "_clean_vis_field",
    "normalize_figure_relations",
    "format_relation_entry",
    "build_mermaid_from_relations",
    "extract_vector_flowchart_topology",
    "sanitize_figure_summary",
    "parse_short_figure_retry",
    "reconcile_flowchart_with_vector_topology",
    "sanitize_mermaid_flowchart",
    "_normalize_log_axis_ticks",
    "extract_vector_chart_axes_and_interior_nums",
    "verify_and_enrich_chart_data",
    "format_visual_analysis_markdown",
    "parse_lighton_grounding_to_triage_plan",
    "parse_lighton_figure_grounding_to_structured",
    "parse_lighton_table_band_to_structured",
]
