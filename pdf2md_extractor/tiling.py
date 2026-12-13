"""Lecture pleine page à résolution utile : plan de tuiles adaptatif et recollage des recouvrements.

Constat (fr-bench, diagnostic F2/F6) :
- pleine page réduite à 2048 px : une double page A3 (1191 pt) tombe à ~124 DPI, un corps 6 pt fait
  ~10 px ; `tiny_text` sur grandes pages passe de 83,0 % (crops) à 64,2 % (pleine page) ;
- `handwritten` : 97 des 117 tests pleine page sont des scans grand format réduits à 2048 px ;
- LightOn annonce ses meilleurs scores à 400 DPI avec un plafond de 5 MP ;
- renvoyer ces pages vers les crops Docling contourne le problème, mais perd le contexte pleine page
  (multicolonnes, formulaires) et les régions que Docling ne détecte pas.

Ici : on calcule l'échelle nécessaire pour que la hauteur médiane des glyphes atteigne une cible
(`target_glyph_px`). Si la page entière tient sous le plafond de pixels à cette échelle, une seule
image ; sinon on découpe en bandes horizontales (ou en colonnes si des gouttières nettes existent),
avec recouvrement, en coupant dans les blancs entre lignes et jamais à travers un tableau ou une figure.
Le recollage retire le texte dupliqué dans les zones de recouvrement.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from .text_layer import norm_key


@dataclass
class Tile:
    x0: float
    y0: float
    x1: float
    y1: float
    index: int

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)


@dataclass
class TilePlan:
    mode: str  # "single" | "rows" | "columns"
    scale_px_per_pt: float
    tiles: list[Tile] = field(default_factory=list)
    reason: str = ""

    @property
    def effective_dpi(self) -> float:
        return self.scale_px_per_pt * 72.0


def median_glyph_height_pt(words: list[tuple], *, min_len: int = 2) -> float | None:
    """Hauteur médiane (pt) des boîtes-mots PyMuPDF (x0, y0, x1, y1, texte, ...)."""
    hs = sorted(w[3] - w[1] for w in words if 0.0 < (w[3] - w[1]) < 60.0 and len(str(w[4])) >= min_len)
    return hs[len(hs) // 2] if hs else None


def _free_y_cuts(words: list[tuple], forbidden: list[tuple[float, float]], page_h: float) -> list[float]:
    """Ordonnées des blancs horizontaux (entre lignes), hors zones interdites (tableaux, figures)."""
    spans = sorted((w[1], w[3]) for w in words)
    cuts: list[float] = []
    cur_end = 0.0
    for y0, y1 in spans:
        if y0 > cur_end + 1.0:
            cuts.append((cur_end + y0) / 2.0)
        cur_end = max(cur_end, y1)
    if cur_end < page_h:
        cuts.append((cur_end + page_h) / 2.0)
    return [c for c in cuts if not any(a - 2.0 <= c <= b + 2.0 for a, b in forbidden)]


def _column_gutters(words: list[tuple], page_w: float, min_gap_pt: float = 14.0) -> list[float]:
    """Gouttières verticales traversant >= 70 % de la hauteur de texte (colonnes nettes)."""
    if not words:
        return []
    bins = int(page_w // 2) + 1
    occ = [0] * bins
    ys = [w[1] for w in words] + [w[3] for w in words]
    text_h = max(1.0, max(ys) - min(ys))
    for w in words:
        for b in range(max(0, int(w[0] // 2)), min(bins, int(w[2] // 2) + 1)):
            occ[b] += w[3] - w[1]
    gutters: list[float] = []
    run_start = None
    margin = int(0.08 * bins)
    for b in range(margin, bins - margin):
        empty = occ[b] < 0.02 * text_h
        if empty and run_start is None:
            run_start = b
        elif not empty and run_start is not None:
            if (b - run_start) * 2 >= min_gap_pt:
                gutters.append((run_start + b) * 1.0)  # (start+end)/2 bins * 2 pt
            run_start = None
    return gutters


def _prose_columns(words: list[tuple], xs: list[float], *, min_words_per_line: float = 4.0) -> bool:
    """
    Vraies colonnes de texte (et non colonnes de tableau) : dans chaque bande verticale, les lignes comptent
    en médiane au moins `min_words_per_line` mots. Un tableau a des cellules courtes (1 à 3 mots par ligne
    et par colonne) ; ses inter-colonnes ressemblent pourtant à des gouttières (fr-bench : 9 des 20 tests
    long_table perdus sur des pages découpées en colonnes).
    """
    for i in range(len(xs) - 1):
        lines: dict[int, int] = {}
        for w in words:
            cx = (w[0] + w[2]) / 2.0
            if xs[i] <= cx < xs[i + 1]:
                key = int(round(((w[1] + w[3]) / 2.0) / 3.0))  # lignes regroupées à 3 pt près
                lines[key] = lines.get(key, 0) + 1
        if not lines:
            return False
        counts = sorted(lines.values())
        if counts[len(counts) // 2] < min_words_per_line:
            return False
    return True


def plan_tiles(
    page_w: float,
    page_h: float,
    words: list[tuple],
    *,
    target_glyph_px: float = 22.0,
    max_pixels: int = 5_000_000,
    max_dpi: float = 400.0,
    overlap_pt: float = 18.0,
    forbidden_y: list[tuple[float, float]] | None = None,
    max_tiles: int = 6,
    allow_columns: bool = True,
    no_split_y: list[tuple[float, float]] | None = None,
    max_forbidden_frac: float = 0.5,
) -> TilePlan:
    """
    Plan de lecture d'une page. `words` : mots PyMuPDF (ou boîtes OCR) en points PDF.
    `forbidden_y` : bandes verticales à ne pas couper (tableaux, figures).
    `no_split_y` : tableaux ; s'ils couvrent plus de `max_forbidden_frac` de la hauteur, la page est lue d'un
    seul tenant au plafond de pixels (réglage LightOn : un long tableau coupé en deux perd son en-tête dans la
    seconde moitié). Les figures n'y sont pas soumises : la passe figures les relit à part.
    `allow_columns=False` interdit le découpage en colonnes (pages à tableaux).
    """
    area = max(1.0, page_w * page_h)
    s_cap = min(max_dpi / 72.0, math.sqrt(max_pixels / area))
    med = median_glyph_height_pt(words)
    if med is None:
        return TilePlan("single", s_cap, [Tile(0, 0, page_w, page_h, 0)], "pas de mots mesurables : pleine page au plafond")
    s_need = target_glyph_px / med
    if s_need <= s_cap:
        return TilePlan("single", s_cap, [Tile(0, 0, page_w, page_h, 0)], f"glyphe médian {med * s_cap:.0f} px à {s_cap * 72:.0f} DPI")
    covered = sum(max(0.0, min(page_h, b) - max(0.0, a)) for a, b in (no_split_y or []))
    if covered > max_forbidden_frac * page_h:
        return TilePlan("single", s_cap, [Tile(0, 0, page_w, page_h, 0)],
                        f"tableau sur {covered / page_h:.0%} de la hauteur : pleine page, jamais coupée")

    # Nombre de tuiles nécessaire pour atteindre la cible sous le plafond de pixels par tuile.
    n = min(max_tiles, max(2, math.ceil((s_need / s_cap) ** 2)))
    gutters = _column_gutters(words, page_w) if allow_columns else []
    if gutters and len(gutters) + 1 >= n and _prose_columns(words, [0.0] + sorted(gutters)[: n - 1] + [page_w]):
        xs = [0.0] + sorted(gutters)[: n - 1] + [page_w]
        tiles = [Tile(max(0.0, xs[i] - overlap_pt / 3), 0.0, min(page_w, xs[i + 1] + overlap_pt / 3), page_h, i) for i in range(len(xs) - 1)]
        s = min(max_dpi / 72.0, min(math.sqrt(max_pixels / max(1.0, (t.x1 - t.x0) * page_h)) for t in tiles))
        return TilePlan("columns", s, tiles, f"{len(tiles)} colonnes (glyphe médian {med:.1f} pt, cible {target_glyph_px:.0f} px)")

    cuts = _free_y_cuts(words, forbidden_y or [], page_h)
    bands: list[Tile] = []
    y = 0.0
    ideal = page_h / n
    for i in range(n - 1):
        target = (i + 1) * ideal
        # Coupe strictement en avant de la précédente et assez loin du bas de page. Sur une page dense sans
        # blanc pleine largeur (multicolonnes décalées), seules des coupes en bas de page existent : une version
        # antérieure en prenait une puis revenait en arrière (bande y0 > y1, image vide, lot de 32 pages perdu).
        cand = [c for c in cuts if y + 0.4 * ideal < c < page_h - 0.25 * ideal]
        inside_forbidden = any(a - 2.0 <= target <= b + 2.0 for a, b in (forbidden_y or []))
        if cand:
            cut = min(cand, key=lambda c: abs(c - target))
        elif y + 0.4 * ideal < target < page_h - 0.25 * ideal and not inside_forbidden:
            cut = target  # pas de blanc : coupe à la hauteur cible (le recouvrement garde la ligne coupée)
        else:
            break  # plus de place pour une bande utile (ou coupe dans un tableau) : le reste forme la dernière bande
        bands.append(Tile(0.0, max(0.0, y - (overlap_pt if i else 0.0)), page_w, min(page_h, cut + overlap_pt / 2), i))
        y = cut
    bands.append(Tile(0.0, max(0.0, y - overlap_pt), page_w, page_h, len(bands)))
    bands = [t for t in bands if t.y1 - t.y0 >= 1.0 and t.x1 - t.x0 >= 1.0]
    for i, t in enumerate(bands):
        t.index = i
    if len(bands) == 1:
        return TilePlan("single", s_cap, [Tile(0, 0, page_w, page_h, 0)], f"aucune coupe possible : pleine page au plafond (glyphe médian {med:.1f} pt)")
    s = min(max_dpi / 72.0, min(math.sqrt(max_pixels / max(1.0, (t.x1 - t.x0) * (t.y1 - t.y0))) for t in bands))
    return TilePlan("rows", s, bands, f"{len(bands)} bandes (glyphe médian {med:.1f} pt, cible {target_glyph_px:.0f} px)")


def _line_key(line: str) -> str:
    return re.sub(r"[^a-z0-9]", "", norm_key(line))


def stitch_tile_outputs(outputs: list[str], *, max_overlap_lines: int = 8, mode: str = "rows") -> str:
    """
    Recolle les sorties Markdown des tuiles dans l'ordre. En mode « rows », supprime au début de la tuile
    i+1 les lignes déjà présentes à la fin de la tuile i (recouvrement), y compris une première ligne
    tronquée qui est un suffixe de la dernière ligne précédente.
    """
    if not outputs:
        return ""
    if mode != "rows":
        return "\n\n".join(o.strip() for o in outputs if o.strip())
    merged_lines = outputs[0].rstrip().split("\n")
    for nxt in outputs[1:]:
        lines = nxt.strip().split("\n")
        tail = [_line_key(x) for x in merged_lines[-max_overlap_lines:] if _line_key(x)]
        drop = 0
        for k, ln in enumerate(lines[: max_overlap_lines]):
            key = _line_key(ln)
            if not key:
                if drop == k:
                    drop = k + 1
                continue
            if key in tail or any(len(key) >= 12 and t.endswith(key) for t in tail):
                drop = k + 1
            else:
                break
        rest = lines[drop:]
        if rest:
            merged_lines += [""] + rest if merged_lines and merged_lines[-1].strip() else rest
    return "\n".join(merged_lines).strip() + "\n"


__all__ = ["Tile", "TilePlan", "plan_tiles", "stitch_tile_outputs", "median_glyph_height_pt"]
