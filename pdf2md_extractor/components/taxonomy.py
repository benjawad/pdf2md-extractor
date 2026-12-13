"""Taxonomie CND, regex normatives ISO/EN/NF, labels Docling et slugification déterministe."""

import hashlib
import re
import unicodedata

MAX_DOC_ID_LEN = 50

NORM_EXTRACT_RE = re.compile(
    r"\b("
    r"NF\s*(?:EN\s*|ISO\s*|CEI\s*|IEC\s*)+[A-Z0-9]{1,3}\s*\d{2,5}(?:[.-]\d+)*"
    r"|NF\s+[A-Z]{1,3}\s*\d{2,5}(?:[.-]\d+)*"
    r"|(?:prEN|Pr\s*EN|Pr\s*ENV|ENV)\s*(?:ISO\s*|CEI\s*|IEC\s*)?\d{3,5}(?:[.-]\d+)*"
    r"|FD\s*(?:CR|ISO|EN)\s*\d{3,5}(?:[.-]\d+)*"
    r"|FD\s+[A-Z]{1,3}\s*\d{2,5}(?:[.-]\d+)*"
    r"|XP\s*(?:ENV|ISO|EN)?\s*[A-Z]{1,3}\s*\d{2,5}(?:[.-]\d+)*"
    r"|CEN(?:\s*/\s*(?:TS|TR))?\s*\d{3,5}(?:[.-]\d+)*"
    r"|EN\s*(?:ISO\s*|CEI\s*|IEC\s*)?\d{3,5}(?:[.-]\d+)*"
    r"|ISO(?:\s*/\s*(?:TS|TR|DIS|PAS|CEI|IEC)|\s+(?:CEI|IEC))?\s*\d{3,5}(?:[.-]\d+)*"
    r"|(?:CEI|IEC)\s*\d{3,5}(?:[.-]\d+)*"
    r"|ASTM\s*[A-Z]\s*\d{2,5}(?:[M.-]\d+)?"
    r"|ASME(?:\s+(?:article|section|BPVC|code)[\w\s.,-]{0,20})?"
    r"|DIN\s*\d{4,5}(?:\s+Teil\s+\d+)?"
    r"|MIL[\s-]+[A-Z]{1,4}[\s-]+\d{3,6}[A-Z]?"
    r"|A\s+\d{2}-\d{3}(?:-\d+)?"
    r"|[A-Z]\s*0[459][.-]\d{3}(?:[.-]\d+)*"
    r"|[DE]\s*\d{3,4}-\d{2}"
    r")\b"
)

STRICT_NORM_RE = re.compile(
    r"\b("
    r"NF\s*(?:EN\s*|ISO\s*)?[A-Z]\s*\d{2}[.-]\d{3}"
    r"|NF\s*EN\s*\d{3,5}(?:-\d+)?"
    r"|(?:prEN|EN)\s*\d{3,5}(?:-\d+)?"
    r"|DIN\s*\d{4,5}"
    r"|ISO(?:\s*/\s*(?:TS|TR|DIS))?\s*\d{3,5}"
    r"|XP\s+[A-Z]\s*\d{2}[.-]\d{3}"
    r"|ASME"
    r"|ASTM"
    r")\b"
)

COPYRIGHT_YEAR_ISO_RE = re.compile(
    r"(?:©|\bcopyright\b)\s*(?:ISO|IEC|CEI|CEN|AFNOR|EN)\s*(?:19|20)\d{2}\b",
    re.I,
)

COL_START_NORM_RE = re.compile(
    r"^\*{0,2}(?:NF|prEN|Pr\s*ENV|ENV|EN|ISO|FD\s*CR|FD|XP|CEN|ASTM|ASME|DIN|MIL|[A-Z]\s*0[459][.-]\d{3})\b",
    re.I,
)

PUBLISHER_FOOTER_LINE_RE = re.compile(
    r"^(?:"
    r".*toute\s+reproduction\s+sans\s+autorisation\s+du\s+centre\s+fran[cç]ais.*"
    r"|.*©\s*techniques\s+de\s+l['’]ing[ée]nieur.*"
    r"|doc\.\s*[a-z]{1,3}\s*\d[\d\s–-]*"
    r"|annales\s+officielles\s+de\s+la\s+certification\s+cofrend(?:\s+\d+)?"
    r"|(?:\d{1,3}\s+)?©\s*(?:ISO|IEC|CEI|CEN|AFNOR)\s*\d{4}.*"
    r"|.*all\s+rights\s+reserved.*"
    r"|.*tous\s+droits\s+r[ée]serv[ée]s.*"
    r"|.*reproduction\s+et\s+rediffusion.*interdites.*"
    r"|.*downloaded\s+from\s+(?:the\s+)?normsplash\.com.*"
    r"|afnor\s+le\s+\d{2}/\d{2}/\d{4}.*"
    r")$",
    re.I,
)

SUBSTANTIVE_BOTTOM_CONTENT_RE = re.compile(
    r"(?:^\s*[—–\-•*]\s+\S|\bISBN\b|\bISSN\b|\bDistribution\s*:|\bTTC\b|€|\bwww\.[a-z0-9.-]+|https?://)",
    re.I,
)

# Garde-fou CND/notes pour les marges extrêmes : empêche la suppression de notes, légendes, sources ou normes.
CND_PROTECTED_MARGIN_LINE_RE = re.compile(
    r"^\s*(?:"
    r"Notes?\b|Remarques?\b|N\.?\s*B\.?\b|Avertissement\b|Attention\b"
    r"|Figures?\b|Figs?\.|Tableaux?\b|Tables?\b|Tabellen?\b"
    r"|Sources?\b|Champ\s*:|Lecture\s*:|L[ée]gende\s*:"
    r"|(?:NF\s+)?(?:EN\s+)?(?:ISO|IEC|CEI|CEN|ASTM|ASME|DIN|COFREND)(?:/[A-Z]+)?[\s-]+\d"
    r"|\*\s*\S|†\s*\S|\(\d{1,2}\)\s+\S|\d{1,2}\)\s+[A-ZÀ-Ÿ]"
    r")",
    re.I,
)

BAD_COVER_TITLE_RE = re.compile(
    r"(?:"
    r"POUR\s+OBTENIR\s+LE\s+GRADE"
    r"|GRADE\s+DE\s+DOCTEUR"
    r"|\bTH[ÈE]SE\b"
    r"|SP[ÉE]CIALIT[ÉE]"
    r"|UNIVERSIT[ÉE]"
    r"|[ÉE]COLE\s+DOCTORALE"
    r"|PR[ÉE]SENT[ÉE]E?\s+(?:À|A|PAR)\b"
    r"|SOUTENUE\s+LE\b"
    r"|N[°o]\s*D['’]ORDRE"
    r"|HAL\s+Id\b"
    r"|To\s+cite\s+this\s+version"
    r"|EUROPEAN\s+STANDARD"
    r"|NORME\s+EUROP[ÉE]ENNE"
    r"|EUROP[ÄA]ISCHE\s+NORM"
    r"|NORME\s+FRAN[ÇC]AISE"
    r"|ENGLISH\s+VERSION"
    r"|VERSION\s+FRAN[ÇC]AISE"
    r"|DEUTSCHE\s+FASSUNG"
    r"|^\s*ICS\s*[:\d]"
    r"|^\s*Supersedes\b"
    r"|^\s*Indice\s+de\s+classement\b"
    r"|^\s*Ref\.\s*No\."
    r"|Ce\s+document\s+est\s+[àa]\s+usage\s+exclusif"
    r"|COMMITTEE\s+FOR\s+STANDARDIZATION"
    r"|COMIT[ÉE]\s+EUROP[ÉE]EN\s+DE\s+NORMALISATION"
    r"|^\s*AO[ÛU]T\s+\d{4}\s*$"
    r"|^\s*(?:NF\s+)?(?:EN\s+)?ISO(?:/[A-Z]+)?\s+\d"
    r"|^\s*(?:Pour|Client)\s*:\s*"
    r"|\bAFNOR\b"
    r")",
    re.I,
)

# Titres génériques de sections préliminaires à ne jamais promouvoir en titre principal du document
GENERIC_SECTION_TITLE_RE = re.compile(
    r"^(?:"
    r"(?:european\s+)?foreword|avant-propos|vorwort"
    r"|introduction|einleitung"
    r"|contents|sommaire|inhalt|table\s+des\s+mati[èe]res"
    r"|endorsement\s+notice|notice\s+d['’]ent[ée]rinement"
    r"|(?:part|partie)\s+\d+\s*(?::.{0,45})?"
    r"|scope|bibliography|bibliographie"
    r"|annex(?:e)?\s+[a-z0-9]+.*"
    r")$",
    re.I,
)

CHAPTER_ROOT_RE = re.compile(
    r"^(?:chapitre|chapter|partie|part|annexes?|annex|appendix)\s+(?:[IVXLCDM]+\b|\d+\b|[A-Z](?=\s|$|[:–—.(]))",
    re.I,
)

TOP_UNNUMBERED_H1_RE = re.compile(
    r"^(?:"
    r"introduction(?:\s+g[ée]n[ée]rale)?"
    r"|conclusion(?:\s+g[ée]n[ée]rale)?(?:\s+et\s+perspectives)?"
    r"|bibliographie|bibliography"
    r"|r[ée]f[ée]rences?(?:\s+bibliographiques?)?"
    r"|normalisation(?:\s+et\s+r[ée]glementation)?"
    r"|normes?(?:\s+d['’]application\s+(?:g[ée]n[ée]rale|sp[ée]cifique))?"
    r"|organisme"
    r"|r[ée]glementation"
    r"|annexes?"
    r"|ouvrages?"
    r"|revues?"
    r"|logiciels?(?:\s*\(publications?\))?"
    r"|pour\s+en\s+savoir\s+plus"
    r"|notations?(?:\s+et\s+symboles)?"
    r"|glossaire"
    r"|r[ée]sum[ée]"
    r"|abstract"
    r"|remerciements?"
    r"|foreword|european\s+foreword|avant-propos|vorwort|einleitung|endorsement\s+notice|notice\s+d['’]ent[ée]rinement"
    r"|scope|normative\s+references|terms\s+and\s+definitions"
    r"|table\s+des\s+mati[èe]res"
    r"|les\s+collections\s+de\s+r[ée]f[ée]rence"
    r"|les\s+cahiers\s+techniques"
    r"|les\s+annales\s+officielles"
    r"|mes\s+coordonn[ée]es"
    r"|bon\s+de\s+commande"
    r")\b",
    re.I,
)

EXACT_BIBLIO_H1_RE = re.compile(
    r"^(?:#+\s*)?(?:\d+\.?\s+)?(?:"
    r"bibliographie|bibliography"
    r"|r[ée]f[ée]rences?\s+bibliographiques?"
    r"|r[ée]f[ée]rences?"
    r"|ouvrages?(?:\s+et\s+revues?)?"
    r"|revues?"
    r"|logiciels?\s*\(publications?\)"
    r")\s*:?\s*$",
    re.I,
)

SEC_NUM_TOKEN = r"(?:(?:[IVX]{1,5}|A\d+|[A-Z]|\d+)(?:\.\d+)+|\d+|[IVX]{1,5})"

SEC_HEADING_RE = re.compile(
    rf"^(#{{1,6}})\s+({SEC_NUM_TOKEN})\.?\s+(.+)$",
    re.MULTILINE,
)

UNHASHED_MULTI_SEC_RE = re.compile(
    r"^(?:>+\s*)?(?:[-*•]\s*)?(?:\*\*)?((?:[IVX]{1,5}|A\d+|[A-Z]|\d+)(?:\.\d+){1,5})\.?\s+([A-ZÉÈÊÀÂÎÔÛÇ][^\n*]{2,110}?)(?:\*\*)?$",
    re.MULTILINE,
)

UNHASHED_CHAPTER_RE = re.compile(
    r"^(?:>+\s*)?(?:\*\*)?((?:Chapitre|Chapter|Partie|Part|Annexes?|Annex|Anhang|Appendix)\s+(?:[IVXLCDM]+\b|\d+\b|[A-Z](?=\s|$|[:–—.(]))(?:\s*[:–—.-]\s*[^\n*]{1,100})?)(?:\*\*)?$",
    re.MULTILINE | re.IGNORECASE,
)

_REF_ID_PAT = r"(?:[IVX]{1,5}[.-]\d+(?:\.\d+)*[a-z]?|[A-Z]\.\d+(?:\.\d+)*[a-z]?|[A-Z]?\d+(?:\.\d+)*[a-z]?)"

FIG_REF_RE = re.compile(rf"\b(?:Figures?|Figs?\.)\s*({_REF_ID_PAT})\b", re.I)

TAB_REF_RE = re.compile(rf"\b(?:Tableaux?|Tables?|Tabellen?|Tabs?\.)\s*({_REF_ID_PAT})\b", re.I)

WORD_RE = re.compile(r"[A-Za-zÀ-ÿ0-9]{2,}")

CND_METHOD_PATTERNS_NORM: dict[str, re.Pattern] = {
    "VT": re.compile(
        r"\b(?:examen\s+visuel|controle\s+visuel|visuel\s+(?:gnv|ind)|controle\s+optique|procedes?\s+optiques?|endoscopi\w*|endoscopes?|holographi\w*|interferometri\w*|visual\s+(?:testing|inspection|examination))\b"
    ),
    "PT": re.compile(
        r"\b(?:ressuage|reveleteur|revelateur|emulsifiant|liquid\s+penetrant|penetrant\s+(?:testing|examination|inspection)|essai[s]?\s+par\s+penetrant|produits?\s+penetrants?|penetrant)\b"
    ),
    "MT": re.compile(
        r"\b(?:magnet?oscopi\w*|magneoscopi\w*|examen\s+magnetoscopique|flux\s+de\s+fuite|perte\s+de\s+flux|magnetograph\w*|metalloscope|demagnetis\w*|magnetic\s+particle|magnetic\s+flux\s+leakage)\b"
    ),
    "ET": re.compile(
        r"\b(?:courants?\s+de\s+foucault|effet\s+de\s+peau|lift[- ]off|bobine\w*\s+differentielle\w*|bobines?\s+encerclantes?|eddy[- ]current|electromagnetic\s*\(eddy\s+current\))\b"
    ),
    "RT": re.compile(
        r"\b(?:radiographi\w*|radiologi\w*\s+industrielle|gammagraphi\w*|radioscopi\w*|tomographi\w*|neutronographi\w*|rayons?\s*[xγ]|tubes?\s+radiogenes?|radioprotection|negatoscopes?|iqi|durchstrahlungsaufnahmen|x[- ]ray|gamma[- ]ray)\b"
    ),
    "UT": re.compile(
        r"\b(?:ultrason\w*|palpeur\w*|traducteurs?\s+ultrasonores?|impedance\s+acoustique|ondes?\s+de\s+(?:lamb|rayleigh)|ondes?\s+guidees?|methode\s+avg|tofd|time\s+of\s+flight\s+diffraction|phased[- ]array|multi[- ]?elements?|a-scan|b-scan|c-scan|echogramme|pulse[- ]echo)\b"
    ),
    "IRT": re.compile(r"\b(?:thermographi\w*|infrarouge|infrared\s+thermography)\b"),
    "AE": re.compile(r"\b(?:emission\s+acoustique|acoustic\s+emission|capteurs?\s+ea)\b"),
    "LT": re.compile(
        r"\b(?:controle\w*\s+d['’ ]etancheite|essais?\s+d['’ ]etancheite|verification\s+de\s+l['’ ]etancheite|"
        r"detection\s+de\s+fuites?|recherche\s+de\s+fuites?|taux\s+de\s+fuite|spectrometri\w*\s+de\s+masse\s+a\s+l['’ ]helium|"
        r"fuite[s]?\s+d['’ ]helium|leak\s+testing|leak\s+detection|leak\s+detector|leakage\s+test\w*|"
        r"tracer\s+gas|helium\s+leak|leak\s+tester|leak\s+indicator|mass\s+spectrometer\s+leak)\b"
    ),
}

PT_FALSE_POSITIVE_RE = re.compile(
    r"\b(?:pouvoirs?|rayonnements?|rayons?|plus|tres|peu|moins|fortement)\s+penetrants?\b"
)

CND_CONTEXT_NORM_RE = re.compile(
    r"\b(?:certification|cofrend|ressuage|ultrasons?|radiographi\w*|magnetoscopi\w*|courants?\s+de\s+foucault|cnd|essais?\s+non\s+destructifs?|non-destructive\s+testing|ndt)\b"
)

NON_TECH_PROMO_RE = re.compile(
    r"\b(?:inscrivez-vous|pour\s+vous\s+inscrire|en\s+vous\s+inscrivant|newsletter|mes\s+coordonnees|bon\s+de\s+commande|a\s+retourner\s+a|conditions\s+generales|collections?\s+de\s+reference|pour\s+en\s+savoir\s+plus)\b"
    r"|https?://|www\.[a-z0-9.-]+|\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b"
)

_CND_ACRONYM_SET = {"VT", "PT", "MT", "ET", "RT", "UT", "AE", "LT", "IRT"}

_ISO_9712_ACRONYM_MAP = {"AT": "AE", "TT": "IRT", "ST": "ST"}

_ISO_9712_ALL_PAT = r"(?:VT|PT|MT|ET|RT|UT|AE|LT|IRT|AT|TT|ST)"

_ISO_9712_LIST_RE = re.compile(
    rf"\b{_ISO_9712_ALL_PAT}(?:\s*(?:[,;/|&]|\bet\b|\band\b|\bou\b|\bor\b)\s*{_ISO_9712_ALL_PAT})+\b"
)

_ISO_9712_TOKEN_RE = re.compile(rf"\b({_ISO_9712_ALL_PAT})\b")

_CND_PARENS_ACR_RE = re.compile(r"\(\s*(VT|PT|MT|ET|RT|UT|AE|LT|IRT)(?:\s*[,;/]\s*(VT|PT|MT|ET|RT|UT|AE|LT|IRT))*\s*\)")

_CND_SLASH_ACR_RE = re.compile(r"\b(VT|PT|MT|ET|RT|UT|AE|LT|IRT)\s*/\s*(VT|PT|MT|ET|RT|UT|AE|LT|IRT)\b")

_CND_STAND_ACR_RE = re.compile(r"\b(VT|PT|MT|ET|RT|UT|AE|LT|IRT)\b")

FR_STOPWORDS_RE = re.compile(
    r"\b(?:les|des|dans|pour|par|sur|avec|une|sont|cette|plus|aux|qui|que|est|pas|comme|mais|ou|donc)\b",
    re.I,
)

ACCENTED_CHARS = set("àâäéèêëîïôöùûüÿçÀÂÄÉÈÊËÎÏÔÖÙÛÜŸÇ")

LATEX_SPACING_LOOP_RE = re.compile(
    r"(?:\\q?quad\s*){3,}"
    r"|(?:\\hfill\s*){2,}"
    r"|(?:\\hspace\s*\{[^}]*\}\s*){2,}"
    r"|(?:\\[,;:! ]\s*|~\s*){6,}"
)

FORM_DOT_LOOP_RE = re.compile(r"(?:\.\s+){22,}|\.{45,}")

TABLE_LABELS = {"table"}

PICTURE_LABELS = {"picture"}

TOC_LABELS = {"document_index"}

FORMULA_LABELS = {"formula"}

NUMERIC_TOKEN_RE = re.compile(r"(?<![A-Za-zÀ-ÿ])\d+(?:[.,]\d+)?(?![A-Za-zÀ-ÿ])")

DOCLING_CHART_CLASSES = {
    "bar_chart", "line_chart", "pie_chart", "scatter_plot", "box_plot",
    "stacked_bar_chart", "area_chart", "radar_chart", "histogram", "plot", "chart",
}

DOCLING_FLOWCHART_CLASSES = {
    "flow_chart", "flowchart", "block_diagram", "architecture_diagram",
}

DOCLING_SCHEMATIC_CLASSES = {
    "engineering_drawing", "electrical_schematic", "chemistry_structure",
    "diagram", "schematic", "cad_drawing", "map", "graph",
}

DOCLING_PHOTO_CLASSES = {
    "natural_image", "photo", "photograph", "logo", "signature", "stamp", "icon",
    "remote_sensing", "microscopy", "medical_imaging", "portrait",
}

ROMAN_MAP = {
    "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5,
    "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10,
    "XI": 11, "XII": 12, "XIII": 13, "XIV": 14, "XV": 15,
}

class CNDTaxonomy:
    """Regroupe les expressions régulières métier CND, la normalisation d'accents et la slugification."""

    @staticmethod
    def strip_accents(text: str) -> str:
        text = (
            text.replace("\ufb00", "ff")
            .replace("\ufb01", "fi")
            .replace("\ufb02", "fl")
            .replace("\ufb03", "ffi")
            .replace("\ufb04", "ffl")
        )
        return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")

    @staticmethod
    def slugify_doc_id(raw_name: str, max_len: int = MAX_DOC_ID_LEN) -> str:
        """Produit un doc_id sûr pour Windows/Linux (<= 50 caractères, ASCII propre, déterministe)."""
        ascii_str = strip_accents(raw_name)
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", ascii_str).strip("_")
        slug = re.sub(r"_+", "_", slug)
        if not slug:
            slug = "doc"
        if len(slug) <= max_len:
            return slug
        short_hash = hashlib.sha1(raw_name.encode("utf-8")).hexdigest()[:6]
        budget = max_len - 7
        cut = slug[:budget].rstrip("_-")
        if "_" in cut and len(cut) > 16:
            word_cut = cut.rsplit("_", 1)[0]
            if len(word_cut) >= 16:
                cut = word_cut
        return f"{cut}_{short_hash}"

    @staticmethod
    def is_probable_running_footer(text: str, *, protect_cnd_margins: bool = True) -> bool:
        """Identifie un pied de page courant (folio isolé, copyright, filigrane éditeur) sans rejeter le corps de texte."""
        lines = [ln.strip().strip("\ufeff").strip() for ln in (text or "").splitlines() if ln.strip()]
        if not lines:
            return False
        joined = " ".join(lines)
        if SUBSTANTIVE_BOTTOM_CONTENT_RE.search(joined):
            return False
        if protect_cnd_margins and any(
            CND_PROTECTED_MARGIN_LINE_RE.match(ln) and not PUBLISHER_FOOTER_LINE_RE.match(ln)
            for ln in lines
        ):
            return False
        if all(
            PUBLISHER_FOOTER_LINE_RE.match(ln)
            or bool(re.fullmatch(r"(?:\d{1,3}|[ivxlcdm]{1,6})", ln, flags=re.I))
            or bool(re.fullmatch(r"(?:\d{1,3}|[ivxlcdm]{1,6})\s+(?:©|ISO|IEC|CEN|AFNOR)\b.*", ln, flags=re.I))
            for ln in lines
        ):
            return True
        return False

# Alias rétro-compatibles vers les méthodes de classe
strip_accents = CNDTaxonomy.strip_accents
slugify_doc_id = CNDTaxonomy.slugify_doc_id
is_probable_running_footer = CNDTaxonomy.is_probable_running_footer

__all__ = [
    "CNDTaxonomy",
    "MAX_DOC_ID_LEN",
    "NORM_EXTRACT_RE",
    "STRICT_NORM_RE",
    "COPYRIGHT_YEAR_ISO_RE",
    "COL_START_NORM_RE",
    "PUBLISHER_FOOTER_LINE_RE",
    "SUBSTANTIVE_BOTTOM_CONTENT_RE",
    "CND_PROTECTED_MARGIN_LINE_RE",
    "BAD_COVER_TITLE_RE",
    "GENERIC_SECTION_TITLE_RE",
    "CHAPTER_ROOT_RE",
    "TOP_UNNUMBERED_H1_RE",
    "EXACT_BIBLIO_H1_RE",
    "SEC_NUM_TOKEN",
    "SEC_HEADING_RE",
    "UNHASHED_MULTI_SEC_RE",
    "UNHASHED_CHAPTER_RE",
    "_REF_ID_PAT",
    "FIG_REF_RE",
    "TAB_REF_RE",
    "WORD_RE",
    "CND_METHOD_PATTERNS_NORM",
    "PT_FALSE_POSITIVE_RE",
    "CND_CONTEXT_NORM_RE",
    "NON_TECH_PROMO_RE",
    "_CND_ACRONYM_SET",
    "_ISO_9712_ACRONYM_MAP",
    "_ISO_9712_ALL_PAT",
    "_ISO_9712_LIST_RE",
    "_ISO_9712_TOKEN_RE",
    "_CND_PARENS_ACR_RE",
    "_CND_SLASH_ACR_RE",
    "_CND_STAND_ACR_RE",
    "FR_STOPWORDS_RE",
    "ACCENTED_CHARS",
    "LATEX_SPACING_LOOP_RE",
    "FORM_DOT_LOOP_RE",
    "TABLE_LABELS",
    "PICTURE_LABELS",
    "TOC_LABELS",
    "FORMULA_LABELS",
    "NUMERIC_TOKEN_RE",
    "DOCLING_CHART_CLASSES",
    "DOCLING_FLOWCHART_CLASSES",
    "DOCLING_SCHEMATIC_CLASSES",
    "DOCLING_PHOTO_CLASSES",
    "ROMAN_MAP",
    "strip_accents",
    "slugify_doc_id",
    "is_probable_running_footer",
]
