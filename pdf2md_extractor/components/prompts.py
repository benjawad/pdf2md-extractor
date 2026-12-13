"""Registre des prompts VLM spécialisés, chaînes d'arrêt anti-boucles et schémas JSON."""

import re
from typing import Literal

TEXT_REGION_PROMPT = r"""OCR strict d'un extrait mono-colonne de document technique (conserve la langue et tous les accents d'origine).
Règles impératives :
- Transcris UNIQUEMENT les caractères réellement imprimés sur l'image, mot pour mot, en Markdown brut (jamais de bloc ```markdown).
- INTERDICTION ABSOLUE d'inventer, compléter, résumer ou rédiger du texte absent de l'image. Si l'image ne contient qu'un titre, une équation, une légende ou une ligne, retourne UNIQUEMENT ce texte exact. Si l'image est vide, retourne une chaîne vide.
- Conserve scrupuleusement tous les accents français (é, è, ê, à, â, ù, û, ç, î, ô, ë, ï) sans jamais dériver vers du texte non accentué, ainsi que les termes techniques, noms propres, acronymes et codes de normes imprimés.
- Conserve fidèlement les passages et paragraphes en gras (**...**) ainsi que les tirets imprimés dans les numéros ISBN/ISSN (ex: ISBN : 978-2-36233-073-5, sans confondre l'ISBN tireté avec le code-barres EAN à 13 chiffres collés).
- Balise les vrais titres de section avec #, ##, ###, #### (réunis un titre numéroté multi-lignes sur une seule ligne). Pour un encadré sans numéro (ex: Bref historique), utilise `> **Titre**` au lieu de `#`.
- Utilise `- ` pour les puces (■, •, -) et un format homogène `- [ ] A. ...` (ou `- [x] A. ...` si cochée) pour les choix de QCM avec cases à cocher. Pour un formulaire à remplir avec longues lignes de pointillés, abrège les pointillés en `...`.
- Équations isolées en LaTeX $$...$$ (ferme toujours chaque bloc $$), symboles/unités inline en $...$.
- Pour numéroter une équation isolée, utilise UNIQUEMENT `\tag{...}` juste avant le `$$` fermant (ex: `$$a = b \tag{II.1}$$`). INTERDICTION ABSOLUE d'utiliser `\qquad`, `\quad`, `\hfill`, `\hspace`, `\phantom` ou des répétitions d'espaces (`~`, `\,`, `\;`, `\ `) pour aligner un numéro d'équation.
- N'utilise jamais de balises HTML brutes (`<tr>`, `<td>`, `<th>`) hors d'un bloc complet `<table>...</table>`. Si cet extrait contient en réalité un tableau structuré (même sans bordures), structure-le proprement dans un bloc HTML complet `<table>...</table>` (avec `<th>` pour les en-têtes et `<td>` pour les cellules).
- INTERDICTION de remplacer une icône visuelle, un logo ou un pictogramme graphique par un émoji Unicode décoratif (ex: 🏛, 👤, 💻, 🌀, 🐦) : conserve uniquement les caractères réellement imprimés (y compris les cases ☐, ☑ et symboles techniques/mathématiques).
- Pour une légende de figure ou tableau, écris `> **Figure X – ...**`, `> **Tableau X – ...**`, `> **Table X — ...**` ou `> **Tabelle X — ...**`. Ne crée jamais de tableau Markdown pour une légende de figure."""

TOC_PAGE_PROMPT = """Transcris ce sommaire / table des matières en Markdown brut (jamais de ```markdown).
- CONSERVE STRICTEMENT LA LANGUE D'ORIGINE de la page (ne traduis JAMAIS un titre, une rubrique ou un en-tête en français si le document est en anglais ou dans une autre langue).
- Mets le titre principal du document ou du sommaire en `# Titre`, suivi de l'auteur/affiliation éventuel en texte simple.
- Transcris la table des matières comme une liste à puces indentée (`- ...`, n'utilise pas de `#` pour les lignes du sommaire).
- INTERDICTION ABSOLUE de recopier les séries de points de conduite (`....`, `. . . .`, `……`) : sépare toujours l'intitulé de son numéro de page par ` — ` (ex: `- 2.1 Principe physique — 34`).
- Termine chaque rubrique par son renvoi imprimé (chiffres arabes ou romains). Conserve le numéro de section et le numéro de destination, même s'ils sont identiques. Si le renvoi est illisible, laisse-le vide.
- Ignore uniquement l'en-tête courant, les mentions légales et le folio isolé en pied de page. N'insère aucun émoji Unicode décoratif."""

TABLE_REGION_PROMPT = r"""Convertis UNIQUEMENT le tableau visible sur cette image en HTML minimal (<table>, <tr>, <th>, <td> avec rowspan/colspan exacts si des cellules sont fusionnées).
- Même si le tableau n'a pas de bordures visibles (ex: répertoire de normes à 2 colonnes code + intitulé), structure OBLIGATOIREMENT chaque ligne en `<tr><td>code</td><td>intitulé</td></tr>` à l'intérieur de `<table>...</table>`.
- Même si certaines cellules contiennent des vignettes photo, croquis ou icônes, conserve la grille complète avec TOUTES les valeurs numériques, unités et colonnes imprimées (laisse la cellule vide `<td></td>` pour une vignette sans texte ; n'écris JAMAIS le mot `[image]`).
- Conserve toute case à cocher (`☐`, `□`, `☑`) DANS la même cellule que le libellé qu'elle précède (ex: `<td>☐ Titre de l'ouvrage</td>`), sans créer de colonne séparée pour les cases.
- Place toute sous-rubrique interne au tableau DANS une ligne `<tr><td colspan="N"><b>Sous-rubrique</b></td></tr>` où `N` égale exactement le nombre de colonnes réelles du tableau, JAMAIS au-dessus de `<table>`. Lorsqu'une ligne de titre de groupe/catégorie/pays (ex: `RFA [D.M.]`) ne porte aucune valeur numérique et précède une ligne de données (`Dépenses totales | 31 905 | ...`), garde OBLIGATOIREMENT la ligne de groupe séparée de la première ligne de données (ne fusionne JAMAIS leurs cellules ni ne remonte les chiffres sur la ligne de groupe).
- Dans un formulaire ou bon de commande comportant des colonnes d'opérateurs (`×`, `=`), utilise une cellule vide `<td></td>` uniquement pour une case de saisie réellement présente sous un en-tête de colonne (ex: quantité), sans jamais inventer de colonnes vides supplémentaires.
- Aligne rigoureusement chaque valeur numérique sur la même ligne horizontale que sa propriété en colonne 1 (ne décale jamais les valeurs d'une ligne vers le bas après une ligne d'en-tête symbolique du type $C_{ij} = C'_{ij} + i C''_{ij}$, sans pour autant fusionner une ligne de sous-titre de groupe vide avec la ligne suivante).
- Si le coin haut-gauche du tableau est vide au-dessus d'une colonne d'étiquettes de lignes, conserve OBLIGATOIREMENT une cellule vide `<th></th>` ou `<td></td>` en première position de la ligne d'en-tête, sans décaler les en-têtes vers la gauche.
- Si et seulement si un titre/légende est réellement imprimé AU-DESSUS du tableau sur l'image, écris-le juste avant <table> sous la forme `> **Titre exact imprimé**`.
- INTERDICTION ABSOLUE d'inventer un titre, une légende ou une ligne d'en-tête absents de l'image, de remplacer une icône par un émoji Unicode décoratif, ou de déplacer une sous-rubrique interne au-dessus du tableau.
- Conserve exactement tous les chiffres, accents, unités, codes de normes et symboles (en LaTeX inline $...$, sans jamais répéter `\qquad`, `\quad` ou `~`).
- N'invente aucune ligne ni aucune donnée absente de l'image. Retourne du texte brut sans bloc de code."""

FORMULA_REGION_PROMPT = r"""Transcris UNIQUEMENT la ou les formules mathématiques visibles sur cette image en LaTeX `$$...$$`.
- Mets l'éventuel numéro d'équation entre parenthèses à droite UNIQUEMENT dans `\tag{...}` juste avant le `$$` fermant (ex: `$$E = mc^2 \tag{2.38}$$`).
- Si un bref texte explicatif (ex: `avec :`, `où ...`) accompagne directement l'équation sur l'image, transcris-le exactement autour du bloc `$$...$$`.
- INTERDICTION ABSOLUE d'utiliser `\qquad`, `\quad`, `\hfill`, `\hspace`, `\phantom`, `~`, `\ `, `\,` ou `\;` pour aligner le numéro.
- Ferme toujours chaque bloc `$$` et n'invente rien."""

EQUATION_RETRY_PROMPT = r"""Transcris UNIQUEMENT l'équation mathématique (et son éventuel numéro entre parenthèses à droite) visible sur cette image, en LaTeX `$$...$$`.
- Mets l'éventuel numéro d'équation UNIQUEMENT dans `\tag{...}` juste avant le `$$` fermant (ex: `$$E = mc^2 \tag{2.38}$$`).
- INTERDICTION ABSOLUE d'utiliser `\qquad`, `\quad`, `\hfill`, `\hspace`, `\phantom`, `~`, `\ `, `\,` ou `\;` pour aligner le numéro.
- Ferme toujours le bloc `$$` et ne retourne rien d'autre que l'équation."""

HEADER_BAND_PROMPT = (
    "Transcris UNIQUEMENT la ligne d'en-tête imprimée sur cette bande "
    "(ex: code de norme et édition comme ISO 6520-1:2007(E/F)), sur une seule ligne brute sans commentaire. "
    "Si aucun texte n'est lisible, retourne une chaîne vide."
)

FIGURE_OCR_PROMPT = r"""Si cette figure technique (schéma, organigramme, diagramme, synoptique) contient du texte lisible (étiquettes, paramètres, codes de normes, relations entre blocs), transcris UNIQUEMENT ce texte imprimé de façon structurée et concise (puces `- ` ou `A -> B`), sans décrire les couleurs ni rien inventer.
S'il s'agit d'une photo, micrographie ou courbe sans texte significatif, retourne une chaîne vide."""

TABLE_ILLUSTRATION_BAND_PROMPT = r"""Cette bande provient d'un tableau normatif de défauts / CND et contient un ou plusieurs petits croquis côte à côte de gauche à droite, avec leurs repères numériques (ex: 5011, 5012).
Retourne UNIQUEMENT un objet JSON strict conforme au schéma demandé :
- `ref_codes` : liste des codes de repère réellement imprimés sur l'image (ex: ["5011"]).
- `sketch_count` : nombre exact de croquis distincts visibles de gauche à droite.
- `sketches` : pour chaque croquis de gauche à droite, indique `ref_code` (le code pointé sur ce croquis) et `description` concise en français de la géométrie dessinée (coupe ou vue de soudure, zones hachurées, flèches pointant les caniveaux/entailles) — INTERDICTION ABSOLUE d'inventer une « structure tubulaire ou cylindrique » si ce terme n'est pas imprimé.
- `summary` : synthèse factuelle en 1 phrase des croquis présents sur la bande."""

PAGE_TRIAGE_PROMPT = r"""Analyse rapidement la mise en page globale de cette page de document technique et retourne UNIQUEMENT un objet JSON strict conforme au schéma demandé.
Règles :
- `page_kind`:
  - "toc" si c'est une table des matières / sommaire / liste des figures ou tableaux avec numéros de pages ou pointillés.
  - "table_dominant" si un ou plusieurs tableaux occupent la majorité de la page (y compris tableau avec vignettes photo + colonnes numériques).
  - "mixed_table" si la page combine du texte et au moins un tableau structuré.
  - "mixed_figure" si la page combine du texte/QCM et au moins une courbe, un graphique ou un schéma annoté important.
  - "qcm" si c'est une page d'annales/questions à choix multiples sans grand graphique.
  - "prose" sinon (texte continu, titres, équations).
- `has_missed_table`: true si la page contient visiblement un tableau (avec ou sans bordures, y compris avec vignettes photo).
- `has_chart_or_schematic`: true si la page contient une courbe, un spectre, un graphique ou un schéma technique annoté (valeurs physiques, flèches, axes). Mettre false pour un simple logo ou photo pure sans annotations utiles.
- `figure_subtype`: "chart", "flowchart", "schematic", "photo" ou "none".
- `needs_vertical_split`: true si la page est très dense en texte/équations du haut jusqu'en bas (> 35 lignes) et risque une troncature en un seul passage.
- `table_bbox_y_norm`: [y0, y1] entre 0 et 1000 encadrant le tableau principal s'il existe, sinon [].
- `figure_bbox_y_norm`: [y0, y1] entre 0 et 1000 encadrant la figure/courbe/schéma principal s'il existe, sinon []."""

CHART_ANALYSIS_PROMPT = r"""Tu es un spécialiste d'analyse de graphiques scientifiques et techniques (CND, physique, ingénierie).
Analyse cette image de graphique/courbe/spectre et retourne UNIQUEMENT un objet JSON strict conforme au schéma demandé.
Règles impératives :
- Dès que l'image contient des axes, courbes ou données graphiques, mets OBLIGATOIREMENT `figure_kind="chart"` et `has_meaningful_data=true`.
- Extrais uniquement ce qui est réellement lisible sur l'image (aucune valeur inventée).
- Renseigne SYSTÉMATIQUEMENT et indépendamment : `chart_type` (line, spectrum, thermal_profile, bar, scatter, polar, histogram, other), le `title` visible, l'axe X (`x_axis_label` avec unité, et toutes les graduations imprimées dans `x_axis_ticks` ex: ["1", "10", "10^2", "10^3", "10^4", "10^5", "10^6"]), l'axe Y (`y_axis_label` avec unité, et toutes les graduations imprimées dans `y_axis_ticks`), la `legend`, ainsi que `verbatim_labels` (liste EXACTE mot pour mot — en conservant scrupuleusement la casse, les accents, la ponctuation et les astérisques `*` — de TOUS les titres/sous-titres, légendes de séries, annotations textuelles, notes de bas de graphique `*...` et lignes `Source : ...` réellement imprimés sur l'image, sans jamais paraphraser) — même si aucune coordonnée de point ne peut être lue.
- Si l'image contient plusieurs sous-graphiques côte à côte (ex: gauche/droite ou a/b), précise explicitement à quel sous-graphe appartient chaque série ou courbe dans `legend` et `key_values`.
- INTERDICTION ABSOLUE de lire, estimer ou interpoler des valeurs numériques approximatives sur une courbe ou un abaque (notamment à échelle logarithmique ou nuage de points) lorsque la coordonnée n'est pas explicitement imprimée comme étiquette d'un point. N'écris jamais de couples `(≈x, y)` ni de lectures visuelles estimées dans `key_values` ou `summary`. Dans `key_values`, ne cite que les étiquettes, paramètres imprimés (ex: ρ, μ), repères symboliques (ex: V0, V1, 1/e, δ/R) et valeurs explicitement écrites sur l'image.
- INTERDICTION ABSOLUE d'énoncer dans `summary` une loi causale ("augmente avec", "diminue avec") ou un qualificatif mathématique ("courbe saturante") non écrit sur la figure ou sa légende. Décris en 1 à 2 phrases factuelles uniquement ce qui est littéralement affiché, en vérifiant scrupuleusement l'origine exacte de chaque courbe (ex: deux courbes partant du même point V0) et la casse des indices (ex: Φ_r vs Φ_R).
- Laisse les champs sans objet vides (`""` ou `[]`), n'écris JAMAIS `"N/A"`.
- Si l'image est en réalité une simple photo sans graphique ni texte utile, mets `figure_kind="photo"`, `has_meaningful_data=false` et `summary=""`."""

FLOWCHART_ANALYSIS_PROMPT = r"""Tu es un spécialiste d'analyse d'organigrammes, synoptiques, logigrammes et arbres de normes techniques (CND, ISO, ingénierie).
Analyse cette image et retourne UNIQUEMENT un objet JSON strict conforme au schéma demandé (remplis d'abord `key_values` puis `relations`, et termine par `summary`).
Règles impératives :
- Remplis en premier `key_values` : liste tous les nœuds, étapes, techniques et codes de normes réellement imprimés dans les boîtes principales.
- Remplis ensuite `relations` : liste d'objets `{"source": "...", "target": "...", "label": "..."}` en traçant CHAQUE liaison orientée branche par branche selon les flèches visibles.
  - Distingue rigoureusement les boîtes d'étapes principales (cadres en trait plein reliés par les flèches du flux) des étiquettes de liaison / données transmises (cadres en pointillés ou textes pointant au milieu d'une flèche allant d'une étape A vers une étape B).
  - Lorsqu'une étiquette pointe sur la flèche reliant A à B, NE CRÉE JAMAIS de relation ayant cette étiquette comme `source` ou `target` : encode uniquement `{"source": "A", "target": "B", "label": "Étiquette"}`.
  - S'il n'y a aucune étiquette sur la flèche, mets `"label": ""`.
  - Ne fusionne JAMAIS deux branches parallèles : suis chaque branche séparément jusqu'à ses propres boîtes finales (si une seule technique passe par une boîte intermédiaire et que les autres la contournent, ne relie QUE cette technique à cette boîte).
- Termine par `summary` : 2 phrases factuelles MAXIMUM (<= 40 mots) décrivant uniquement le diagramme. INTERDICTION ABSOLUE de commenter les règles du prompt, les champs JSON (`key_values`, `relations`), le code Mermaid ou de dire qu'aucun élément n'a été inventé."""

FIGURE_SHORT_RETRY_PROMPT = r"""Décris brièvement cette figure technique en français (maximum 6 lignes, sans bloc de code, sans rien inventer).
Format strict :
- **Type** : Graphique / Schéma / Organigramme
- **Axes** : X = ... ; Y = ... (uniquement si gradués et lisibles)
- **Légende / repères** : ... (étiquettes et symboles imprimés uniquement)
- **Synthèse** : 1 à 2 phrases factuelles (<= 40 mots), sans estimer de valeurs non imprimées ni commenter ces consignes."""

FLOWCHART_SHORT_RETRY_PROMPT = r"""Extrait cet organigramme en JSON strict : remplis d'abord `key_values` (boîtes principales), puis `relations` (`{"source", "target", "label"}` pour chaque flèche branche par branche), et termine par `summary` (1 phrase factuelle <= 30 mots, sans mentionner ces consignes)."""

FLOWCHART_SHORT_RETRY_FREE_PROMPT = r"""Liste uniquement les liaisons orientées visibles sur cet organigramme, une par ligne sous la forme `Source -> Cible` ou `Source -> Cible (Libellé)`, suivie d'une seule phrase factuelle de synthèse (<= 30 mots). N'invente rien et ne commente pas ces consignes."""

SCHEMATIC_ANALYSIS_PROMPT = r"""Tu es un spécialiste d'analyse de schémas techniques, montages expérimentaux et diagrammes CND.
Analyse cette image et retourne UNIQUEMENT un objet JSON strict conforme au schéma demandé.
Règles impératives :
- Extrais UNIQUEMENT les textes, composants, valeurs physiques et relations réellement imprimés ou manuscrits sur l'image.
- Si le dessin est un organigramme ou synoptique de boîtes reliées par flèches, mets `figure_kind="flowchart"` et trace chaque arête branche par branche dans `relations` sous la forme `{"source": "...", "target": "...", "label": "..."}` (en plaçant tout texte posé sur une flèche dans `"label"`, jamais comme nœud).
- Laisse `x_axis_label`, `y_axis_label` vides (`""`) s'il n'y a pas d'axes gradués (n'écris JAMAIS `"N/A"`).
- Liste dans `verbatim_labels` mot pour mot (casse, accents et ponctuation exacts conservés, sans paraphrase) les titres, légendes, notes `*...`, lignes `Source : ...` et étiquettes textuelles principales imprimés sur le schéma.
- Liste dans `key_values` toutes les grandeurs physiques, températures, longueurs d'onde, fréquences, angles, matériaux et codes de normes visibles (ex: "Objet : 400 °C", "Ambiance : 20 °C", "Fenêtre partiellement transparente").
- Liste dans `relations` les flux ou liaisons orientées lisibles sous forme `{"source": "...", "target": "...", "label": "..."}` (ex: `{"source": "Objet 400°C", "target": "Caméra IR", "label": "Fenêtre partiellement transparente"}`).
- Dans `summary`, appuie-toi strictement sur les étiquettes visibles et l'éventuelle légende imprimée fournie, sans jamais spéculer sur un phénomène physique non mentionné ni inventer la géométrie 3D d'une pièce (ne jamais qualifier un joint soudé ou croquis de « structure tubulaire ou cylindrique » si ce terme n'est pas imprimé), ni interpoler de coordonnées non écrites sur des courbes.
- Si l'image est une photo brute / micrographie / logo sans annotations utiles, mets `figure_kind="photo"`, `has_meaningful_data=false` et `summary=""`."""

FIGURE_UNIFIED_PROMPT = r"""Analyse cette figure issue d'un document technique/scientifique et retourne UNIQUEMENT un objet JSON strict conforme au schéma demandé.
Règles impératives :
1. Classe `figure_kind` : "chart" (courbe, spectre, graphique, profil, histogramme), "flowchart" (organigramme, synoptique, arbre de normes, logigramme de boîtes reliées), "schematic" (schéma de principe, montage, coupe, dessin coté), "photo" (photographie, micrographie, radiographie brute sans annotations textuelles), "logo" (logo éditeur/institution), ou "other".
2. Si c'est une simple photo ou un logo sans données chiffrées ni étiquettes techniques lisibles, mets `has_meaningful_data=false` et laisse les listes et `summary` vides.
3. Si c'est un organigramme ("flowchart"), trace OBLIGATOIREMENT chaque liaison dans `relations` sous forme `{"source": "...", "target": "...", "label": "..."}` branche par branche (sans fusionner les branches parallèles, et en mettant dans `"label"` les textes pointant sur une flèche).
4. Si c'est un graphique ("chart") ou un schéma annoté ("schematic"), mets `has_meaningful_data=true` et extrais fidèlement : titre, axes + graduations + unités (uniquement si gradués, sinon `""`, JAMAIS `"N/A"`), légende, `verbatim_labels` (transcription littérale exacte — casse et ponctuation conservées — des titres, légendes, notes `*...` et sources imprimés), valeurs/repères explicitement écrits dans `key_values`, liaisons `{"source", "target", "label"}` dans `relations`, et un `summary` factuel de 1-2 phrases strictement aligné avec les étiquettes et la légende imprimée.
5. INTERDICTION ABSOLUE d'inventer des chiffres, d'estimer/interpoler des valeurs sur des courbes ou abaques, d'inventer une géométrie 3D (« structure tubulaire ») ou des lois causales (« augmente avec », « courbe saturante ») absentes de l'image ou de la légende."""

NUMERIC_VERIFY_PROMPT_SUFFIX = (
    "\nVérification ciblée : des valeurs ou codes de référence suivants ont été repérés par pré-analyse OCR sur cette zone "
    "({missing_tokens}). Inspecte attentivement l'image et inclus UNIQUEMENT ceux qui sont réellement imprimés, "
    "avec leur position exacte, sans jamais rien inventer."
)

LATEX_LOOP_STOP_STRINGS = [
    r"\qquad\qquad\qquad",
    r"\qquad \qquad \qquad",
    r"\quad\quad\quad",
    r"\quad \quad \quad",
    "~ ~ ~ ~ ~ ~",
    "~~~~~~",
    r"\ \ \ \ \ \ ",
    r"\,\,\,\,\,\,",
    r"\;\;\;\;\;\;",
]

TOC_DOT_LOOP_STOP_STRINGS = [
    ". . . . . . . . . .",
    "....................",
    "…………………",
    "· · · · · · · · · ·",
]

ALL_LOOP_STOP_STRINGS = LATEX_LOOP_STOP_STRINGS + TOC_DOT_LOOP_STOP_STRINGS

LATEX_CMD_NOISE_RE = re.compile(r"\\(?:begin|end)\s*\{[^}]*\}|\\[A-Za-z]+")

FLOWCHART_CAPTION_RE = re.compile(
    r"\b(?:organigrammes?|flowcharts?|flow[\s_-]*charts?|synoptiques?|logigrammes?|"
    r"arbres?\s+(?:de\s+)?d[ée]cision|cha[îi]nes?\s+de\s+mesure|graphs?\s+of\s+standard\s+context|"
    r"block\s+diagrams?|workflows?|method\s+transfer\s+function)\b",
    re.I,
)

SCHEMATIC_CAPTION_RE = re.compile(
    r"\b(?:sch[ée]mas?|schematics?|diagrams?|diagrammes?|organigrammes?|synoptiques?|graphs?|flowcharts?|dispositifs?|montages?|principes?|cha[îi]nes?|architectures?)\b",
    re.I,
)

CHART_CAPTION_RE = re.compile(
    r"\b(?:courbes?|spectres?|profils?|graphiques?|plots?|charts?|histogrammes?|distributions?|variations?|[ée]volutions?|r[ée]ponses?|cartographies?|att[ée]nuations?)\b",
    re.I,
)

LIGHTON_PROMPT_MODE_MAP: dict[str, Literal["transcription", "grounding"]] = {
    "text": "transcription",
    "toc": "grounding",
    "table": "grounding",
    "formula": "transcription",
    "equation_retry": "transcription",
    "header_ocr": "transcription",
    "header_band": "transcription",
    "figure_ocr": "grounding",
    "table_band": "grounding",
    "table_band_vis": "grounding",
    "table_illustration_band": "grounding",
    "page_triage": "grounding",
    "chart": "grounding",
    "flowchart": "transcription",
    "schematic": "transcription",
    "figure_auto": "grounding",
    "figure_short_retry": "transcription",
    "flowchart_short_retry": "grounding",
    "flowchart_short_retry_free": "transcription",
    "grounding": "grounding",
    "transcription": "transcription",
}

_LIGHTON_GROUNDING_PROMPT_PREFIXES: tuple[str, ...] = (
    TABLE_REGION_PROMPT[:64],
    TOC_PAGE_PROMPT[:64],
    PAGE_TRIAGE_PROMPT[:64],
    CHART_ANALYSIS_PROMPT[:64],
    FIGURE_UNIFIED_PROMPT[:64],
    TABLE_ILLUSTRATION_BAND_PROMPT[:64],
    FIGURE_OCR_PROMPT[:64],
    FLOWCHART_SHORT_RETRY_PROMPT[:64],
)


class PromptRegistry:
    """Centralise tous les prompts spécialisés, stop-strings anti-boucles et schémas JSON structurés."""

    TEXT_REGION_PROMPT = TEXT_REGION_PROMPT
    TOC_PAGE_PROMPT = TOC_PAGE_PROMPT
    TABLE_REGION_PROMPT = TABLE_REGION_PROMPT
    FORMULA_REGION_PROMPT = FORMULA_REGION_PROMPT
    EQUATION_RETRY_PROMPT = EQUATION_RETRY_PROMPT
    HEADER_BAND_PROMPT = HEADER_BAND_PROMPT
    FIGURE_OCR_PROMPT = FIGURE_OCR_PROMPT
    TABLE_ILLUSTRATION_BAND_PROMPT = TABLE_ILLUSTRATION_BAND_PROMPT
    PAGE_TRIAGE_PROMPT = PAGE_TRIAGE_PROMPT
    CHART_ANALYSIS_PROMPT = CHART_ANALYSIS_PROMPT
    FLOWCHART_ANALYSIS_PROMPT = FLOWCHART_ANALYSIS_PROMPT
    FIGURE_SHORT_RETRY_PROMPT = FIGURE_SHORT_RETRY_PROMPT
    FLOWCHART_SHORT_RETRY_PROMPT = FLOWCHART_SHORT_RETRY_PROMPT
    FLOWCHART_SHORT_RETRY_FREE_PROMPT = FLOWCHART_SHORT_RETRY_FREE_PROMPT
    SCHEMATIC_ANALYSIS_PROMPT = SCHEMATIC_ANALYSIS_PROMPT
    FIGURE_UNIFIED_PROMPT = FIGURE_UNIFIED_PROMPT
    NUMERIC_VERIFY_PROMPT_SUFFIX = NUMERIC_VERIFY_PROMPT_SUFFIX
    LIGHTON_PROMPT_MODE_MAP = LIGHTON_PROMPT_MODE_MAP
    LATEX_LOOP_STOP_STRINGS = LATEX_LOOP_STOP_STRINGS
    TOC_DOT_LOOP_STOP_STRINGS = TOC_DOT_LOOP_STOP_STRINGS
    ALL_LOOP_STOP_STRINGS = ALL_LOOP_STOP_STRINGS
    LATEX_CMD_NOISE_RE = LATEX_CMD_NOISE_RE
    FLOWCHART_CAPTION_RE = FLOWCHART_CAPTION_RE
    SCHEMATIC_CAPTION_RE = SCHEMATIC_CAPTION_RE
    CHART_CAPTION_RE = CHART_CAPTION_RE

    @staticmethod
    def resolve_lighton_mode(prompt_key_or_text: str) -> Literal["transcription", "grounding"]:
        """
        Traduit un prompt ou une clé de prompt Qwen en mode natif LightOnOCR-3-4B :
        - `"grounding"` pour les tableaux, sommaires, triage de page, figures, graphiques,
          organigrammes, schémas, bandes d'illustrations de tableaux et vérifications ciblées ;
        - `"transcription"` (prompt vide, image seule) pour l'OCR strict de prose, formules et en-têtes.
        """
        raw = (prompt_key_or_text or "").strip()
        if not raw:
            return "transcription"
        low = raw.lower()
        if low in LIGHTON_PROMPT_MODE_MAP:
            return LIGHTON_PROMPT_MODE_MAP[low]
        if any(raw.startswith(pref) for pref in _LIGHTON_GROUNDING_PROMPT_PREFIXES):
            return "grounding"
        if "Vérification ciblée : des valeurs ou codes de référence" in raw:
            return "grounding"
        if "vérifie l'alignement exact des sous-en-têtes" in raw:
            return "grounding"
        return "transcription"

    @staticmethod
    def get_json_schemas() -> dict[str, dict]:
        """Construit les schémas JSON Pydantic utilisés avec vLLM StructuredOutputsParams."""
        from pydantic import BaseModel, Field

        class PageTriagePlan(BaseModel):
            page_kind: Literal["toc", "prose", "table_dominant", "mixed_table", "mixed_figure", "qcm"] = "prose"
            has_missed_table: bool = False
            has_chart_or_schematic: bool = False
            figure_subtype: Literal["none", "chart", "flowchart", "schematic", "photo"] = "none"
            needs_vertical_split: bool = False
            table_bbox_y_norm: list[float] = Field(default_factory=list)
            figure_bbox_y_norm: list[float] = Field(default_factory=list)

        class FigureRelation(BaseModel):
            source: str = ""
            target: str = ""
            label: str = ""

        class FlowchartAnalysisSchema(BaseModel):
            """Schéma dédié organigrammes : `key_values` et `relations` en premier, `summary` en dernier (Mermaid généré en Python)."""
            key_values: list[str] = Field(default_factory=list)
            relations: list[FigureRelation] = Field(default_factory=list)
            figure_kind: Literal["flowchart"] = "flowchart"
            has_meaningful_data: bool = True
            title: str = ""
            summary: str = ""

        class FigureUnifiedSchema(BaseModel):
            figure_kind: Literal["chart", "flowchart", "schematic", "photo", "logo", "other"] = "other"
            has_meaningful_data: bool = False
            title: str = ""
            chart_type: str = ""
            x_axis_label: str = ""
            x_axis_ticks: list[str] = Field(default_factory=list)
            y_axis_label: str = ""
            y_axis_ticks: list[str] = Field(default_factory=list)
            legend: list[str] = Field(default_factory=list)
            verbatim_labels: list[str] = Field(default_factory=list)
            key_values: list[str] = Field(default_factory=list)
            relations: list[FigureRelation] = Field(default_factory=list)
            summary: str = ""

        class TableSketchItem(BaseModel):
            ref_code: str = ""
            description: str = ""

        class TableIllustrationBandSchema(BaseModel):
            ref_codes: list[str] = Field(default_factory=list)
            sketch_count: int = 0
            sketches: list[TableSketchItem] = Field(default_factory=list)
            summary: str = ""

        return {
            "page_triage": PageTriagePlan.model_json_schema(),
            "chart": FigureUnifiedSchema.model_json_schema(),
            "flowchart": FlowchartAnalysisSchema.model_json_schema(),
            "schematic": FigureUnifiedSchema.model_json_schema(),
            "figure_auto": FigureUnifiedSchema.model_json_schema(),
            "table_band": TableIllustrationBandSchema.model_json_schema(),
        }

    @classmethod
    def default_prompt_map(cls) -> dict[str, str]:
        """Retourne le dictionnaire standard `clé -> prompt brut` utilisé par le pipeline."""
        return {
            "text": cls.TEXT_REGION_PROMPT,
            "toc": cls.TOC_PAGE_PROMPT,
            "table": cls.TABLE_REGION_PROMPT,
            "formula": cls.FORMULA_REGION_PROMPT,
            "equation_retry": cls.EQUATION_RETRY_PROMPT,
            "header_band": cls.HEADER_BAND_PROMPT,
            "figure_ocr": cls.FIGURE_OCR_PROMPT,
            "table_illustration_band": cls.TABLE_ILLUSTRATION_BAND_PROMPT,
            "page_triage": cls.PAGE_TRIAGE_PROMPT,
            "chart": cls.CHART_ANALYSIS_PROMPT,
            "flowchart": cls.FLOWCHART_ANALYSIS_PROMPT,
            "figure_short_retry": cls.FIGURE_SHORT_RETRY_PROMPT,
            "flowchart_short_retry": cls.FLOWCHART_SHORT_RETRY_PROMPT,
            "flowchart_short_retry_free": cls.FLOWCHART_SHORT_RETRY_FREE_PROMPT,
            "schematic": cls.SCHEMATIC_ANALYSIS_PROMPT,
            "figure_auto": cls.FIGURE_UNIFIED_PROMPT,
        }

# Alias rétro-compatibles vers les méthodes de classe
get_json_schemas = PromptRegistry.get_json_schemas
resolve_lighton_mode = PromptRegistry.resolve_lighton_mode

__all__ = [
    "PromptRegistry",
    "TEXT_REGION_PROMPT",
    "TOC_PAGE_PROMPT",
    "TABLE_REGION_PROMPT",
    "FORMULA_REGION_PROMPT",
    "EQUATION_RETRY_PROMPT",
    "HEADER_BAND_PROMPT",
    "FIGURE_OCR_PROMPT",
    "TABLE_ILLUSTRATION_BAND_PROMPT",
    "PAGE_TRIAGE_PROMPT",
    "CHART_ANALYSIS_PROMPT",
    "FLOWCHART_ANALYSIS_PROMPT",
    "FIGURE_SHORT_RETRY_PROMPT",
    "FLOWCHART_SHORT_RETRY_PROMPT",
    "FLOWCHART_SHORT_RETRY_FREE_PROMPT",
    "SCHEMATIC_ANALYSIS_PROMPT",
    "FIGURE_UNIFIED_PROMPT",
    "NUMERIC_VERIFY_PROMPT_SUFFIX",
    "LIGHTON_PROMPT_MODE_MAP",
    "LATEX_LOOP_STOP_STRINGS",
    "TOC_DOT_LOOP_STOP_STRINGS",
    "ALL_LOOP_STOP_STRINGS",
    "LATEX_CMD_NOISE_RE",
    "FLOWCHART_CAPTION_RE",
    "SCHEMATIC_CAPTION_RE",
    "CHART_CAPTION_RE",
    "get_json_schemas",
    "resolve_lighton_mode",
]
