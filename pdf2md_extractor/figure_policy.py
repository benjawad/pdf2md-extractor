"""Politique des figures : le texte indexé ne contient que ce qui est LU, jamais ce qui est généré.

Constat mesuré (CND 96 p., 10/12/2026) : les fiches figure complètes (format `FigureAnalyzer`)
mettent dans le corps du texte des « Valeurs lues sur la courbe (estimées par le modèle, non vérifiées) » —
souvent inventées (« Atténuation : 0.0 » à toutes les fréquences, 443 nombres pour 13 attendus sur une page)
— et des « Synthèse (générée, non vérifiée) ». Sans fiches dans le texte, le score CND passe de
779 à 826 (pages à référence indépendante).

Politique (défaut `literal`) :
- corps du texte : les textes littéralement relevés dans la figure (étiquettes, légende, repères) ;
- `structured` : la fiche complète (type, synthèse, valeurs estimées), à ranger dans `structured_data` du
  `DocumentRecord`, hors du texte indexé, avec son statut « généré, non vérifié » ;
- jamais de fiche dans une cellule de tableau ; pictogrammes inventés retirés (☐ ☑ ✓ conservés).
"""
from __future__ import annotations

import re

FIELD_RE = re.compile(
    r"^[ \t]*- \*\*(Type|Légende|Valeurs lues sur la courbe[^*]*|Textes littéraux relevés|Synthèse[^*]*|Valeurs / repères clés)\*\* ?:(.*)$"
)
LITERAL_FIELDS = ("Textes littéraux relevés", "Légende", "Valeurs / repères clés")
GENERATED_PREFIXES = ("Valeurs lues", "Synthèse")
_PICTO = re.compile("[\U0001F000-\U0001FAFF️‍]")  # pictogrammes ; les cases ☐ ☑ ✓ (U+2610…) restent
_CELL = re.compile(r"(<t[dh][^>]*>)(.*?)(</t[dh]>)", re.S)


def _fiche_in_cell(m: re.Match) -> str:
    c = m.group(2)
    if "**Type** :" not in c and "Textes littéraux relevés" not in c and "Valeurs / repères clés" not in c:
        return m.group(0)
    labels = re.findall(r"(?:Textes littéraux relevés|Valeurs / repères clés|Légende)\*\*\s*:\s*([^\n<]+)", c)
    rest = re.sub(r"[ \t]*- \*\*[^*]+\*\* ?:[^\n<]*", "", c)  # texte du tableau autour de la fiche (ex. <br>…)
    keep = " ".join(x.strip() for x in labels if x.strip())
    rest = re.sub(r"^(?:\s|<br\s*/?>)+|(?:\s|<br\s*/?>)+$", "", rest)
    return m.group(1) + " ".join(x for x in (keep, rest) if x).strip() + m.group(3)


def hygiene(md: str) -> str:
    """Nettoyages mesurés sur fr-bench (+3 tests, 0 perte) : fiche hors des cellules, pictogrammes retirés."""
    out = _CELL.sub(_fiche_in_cell, md or "")
    out = _PICTO.sub("", out)
    return re.sub(r"[ \t]{2,}", " ", out)


_NUM_RE = re.compile(r"[-−]?\d+(?:[.,]\d+)?")
_ITEM_RE = re.compile(r"^(?P<label>.+?)\s*:\s*(?P<vals>[-−]?\d+(?:[.,]\d+)?%?(?:\s*,\s*[-−]?\d+(?:[.,]\d+)?%?)*)\s*$")


def _num_key(s: str) -> str:
    s = s.replace("−", "-").replace(",", ".").rstrip("%")
    try:
        f = float(s)
    except ValueError:
        return s
    return str(int(f)) if f == int(f) else repr(round(f, 6))


def native_numbers(text: str) -> set[str]:
    return {_num_key(m.group(0)) for m in _NUM_RE.finditer(text or "")}


def verified_values(field: str, native_nums: set[str]) -> str:
    """
    Champ « Valeurs lues sur la courbe » -> ce qui est vérifiable :
    - texte libre imprimé (notes, « Lecture : … ») : conservé ;
    - « libellé : v1, v2 » : libellé conservé, nombres conservés seulement s'ils figurent dans la couche native ;
    - « 0.2 : 0.0, 0.0 » (libellé numérique = repère d'axe suivi de valeurs estimées) : retiré.
    """
    kept = []
    for item in [x.strip() for x in (field or "").split(" ; ") if x.strip()]:
        m = _ITEM_RE.match(item)
        if not m:
            kept.append(item)
            continue
        label = m.group("label").strip()
        if _NUM_RE.fullmatch(label.replace(" ", "")):
            continue
        nums = [v.strip() for v in m.group("vals").split(",") if _num_key(v.strip()) in native_nums]
        kept.append(f"{label} : {', '.join(nums)}" if nums else label)
    return " ; ".join(kept)


def apply_figure_policy(md: str, mode: str = "literal", *, native_text: str = "") -> tuple[str, list[dict]]:
    """
    Renvoie (Markdown, fiches structurées). `mode` :
    - "verified" : textes relevés + éléments vérifiables du champ « Valeurs lues » (défaut du pipeline, voir
      `verified_values`) ; synthèse générée hors du texte ; `native_text` = couche native de la page ("" sur scan) ;
    - "literal"  : chaque fiche devient une ligne de textes relevés ;
    - "factual"  : fiche conservée sans valeurs estimées ni synthèse ;
    - "legacy"   : fiche complète dans le texte.
    Les fiches complètes sont toujours renvoyées dans la liste structurée.
    """
    nat_nums = native_numbers(native_text) if mode in ("verified", "tagged") else set()
    structured: list[dict] = []
    out_lines: list[str] = []
    block: list[tuple[str, str]] = []

    def flush():
        if not block:
            return
        fields = {k: v.strip() for k, v in block}
        structured.append({
            "type": fields.get("Type", ""),
            "literal": {k: fields[k] for k in LITERAL_FIELDS if fields.get(k)},
            "generated": {k: v for k, v in fields.items() if k.startswith(GENERATED_PREFIXES)},
            "status": "generated_unverified" if any(k.startswith(GENERATED_PREFIXES) for k in fields) else "literal",
        })
        if mode == "legacy":
            out_lines.extend(f"- **{k}** : {v}" for k, v in block)
        elif mode == "factual":
            out_lines.extend(f"- **{k}** : {v}" for k, v in block if not k.startswith(GENERATED_PREFIXES))
        elif mode in ("verified", "tagged"):
            title = fields.get("Type", "").split(" : ", 1)[1].strip() if " : " in fields.get("Type", "") else ""
            parts = ([title] if title else []) + [fields[k] for k in LITERAL_FIELDS if fields.get(k)]
            generated = []
            for k, v in fields.items():
                if k.startswith("Valeurs lues"):
                    vv = verified_values(v, nat_nums)
                    if vv:
                        parts.append(vv)
                    if v.strip():
                        generated.append(f"Valeurs estimées par le modèle (non vérifiées) : {v.strip()}")
                elif k.startswith("Synthèse") and v.strip():
                    generated.append(f"Synthèse générée (non vérifiée) : {v.strip()}")
            if parts:
                out_lines.append(" ; ".join(parts))
                structured[-1]["inline"] = " ; ".join(parts)  # ligne imprimée : repérée par `structure` (bloc picture)
            if mode == "tagged" and generated:
                out_lines.extend(["<description>", *generated, "</description>"])
        else:
            lits = [fields[k] for k in LITERAL_FIELDS if fields.get(k)]
            if lits:
                out_lines.append(" ; ".join(lits))
        block.clear()

    for line in (md or "").split("\n"):
        m = FIELD_RE.match(line)
        if m:
            block.append((m.group(1), m.group(2)))
            continue
        flush()
        out_lines.append(line)
    flush()
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out_lines)), structured


__all__ = ["FIELD_RE", "hygiene", "apply_figure_policy"]
