"""pdf2md_extractor: PDF to Markdown with LightOnOCR-3-4B full-page reading and Docling components
(table path, repairs, DocumentRecord).

Modules CPU (testés hors ligne) :
- `text_layer` : couche texte native PyMuPDF + fiabilité (couche OCR invisible, police cassée, accord VLM) ;
- `anchoring` : recalage orthographique pleine page sur la couche native ;
- `coverage` : rattrapage sans GPU des blocs natifs omis par la sortie VLM ;
- `headings` : numérotation des titres rétablie depuis la couche native ;
- `postprocess` : chaîne complète, désactivable étape par étape (A/B) ;
- `tiling` : découpage adaptatif pleine page à résolution utile + recollage des recouvrements ;
- `routing` : politique de routage page/région et choix du modèle (LightOn vs modèle à consignes) ;
- `tables_policy` : HTML canonique à spans + vue RAG, arbitrage VLM / grille native ;
- `qa` : contrôles qualité (réparations tracées, jamais bloquantes) ;
- `manifest` : identité exacte d'un run (code, modèle, réglages) ;
- `engine` : appel vLLM sûr (sorties rattachées par request_id, purge des orphelines, graines fixes) ;
- `table_merge` : arbitrage tableau lu sur crop / tableau pleine page ;
- `table_pass` : régions Docling -> crops 300 DPI -> chaîne `components/tables.py` ;
- `figure_policy` : imprimé dans le texte, généré balisé `<description>` ;
- `markdown_tables`, `equations`, `norms` : tableaux pipe réparés, `\tag{n}`, normes réinsérées ;
- `repair` : relecture en bandes des pages tronquées / en boucle ;
- `structure` : DocumentRecord (builder `components/document_builder.py`, hard gates) ;
- `post_steps`, `pipeline` : enchaînement partagé par le pipeline et le banc fr-bench ;
- `components/` : composants Docling, nettoyage, tableaux, figures, prompts et builder.

Modules GPU : `modal_app` (pipeline sur Modal), `eval/frbench_gpu.py --mode pipeline`.
"""

__version__ = "1.0.0"
