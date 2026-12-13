"""Contrôles qualité : alertes typées au lieu de préfixes de chaîne.

Bug constaté (corpus CND) : le document passe en QUARANTINE avec pour seules
« erreurs bloquantes » deux lignes « Tableau p.3 réaligné sur la grille native PyMuPDF ». C'est une
réparation réussie (correctif C2), pas un échec. Cause : `document_builder.py` classe les alertes par
préfixe de texte (« Texte de figure », « Commentaire OCR écarté ») ;
tout nouveau message non listé devient bloquant. Ici chaque alerte porte un niveau explicite.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum


class Severity(str, Enum):
    INFO = "info"  # réparation effectuée, décision tracée
    WARN = "warn"  # à relire, n'empêche pas l'indexation
    BLOCK = "block"  # contenu faux ou manquant : quarantaine


@dataclass
class Alert:
    code: str
    severity: Severity
    page: int | None
    message: str
    data: dict = field(default_factory=dict)


@dataclass
class QAReport:
    status: str
    blocking: list[dict]
    warnings: list[dict]
    repairs: list[dict]
    gates: dict[str, bool]
    stats: dict = field(default_factory=dict)


# Codes connus -> niveau par défaut. Un code inconnu est un WARN (jamais bloquant par accident).
DEFAULT_SEVERITY: dict[str, Severity] = {
    # réparations (INFO)
    "table_native_realign": Severity.INFO,
    "text_layer_anchor": Severity.INFO,
    "native_coverage_rescue": Severity.INFO,
    "heading_numbering": Severity.INFO,
    "fullpage_rescue": Severity.INFO,
    "ocr_comment_dropped": Severity.INFO,
    # réparations du pipeline (tableau relu sur crop, normes réinsérées, relecture)
    "table_crop_reread": Severity.INFO,
    "norms_rescued": Severity.INFO,
    "page_reread": Severity.INFO,
    # à relire (WARN)
    "figure_text_incomplete": Severity.WARN,
    "table_rows_missing": Severity.WARN,
    "native_layer_unreliable": Severity.WARN,
    # contenu généré mais balisé comme tel (<description>) : tracé, pas à relire
    "estimated_chart_values": Severity.INFO,
    "generated_synthesis": Severity.INFO,
    # échecs (BLOCK)
    "truncation": Severity.BLOCK,
    "repetition_loop": Severity.BLOCK,
    "blank_page_output": Severity.BLOCK,
    "content_mismatch_native": Severity.BLOCK,  # contamination entre pages (gate 14)
    "latex_unbalanced": Severity.BLOCK,
    "normative_code_lost": Severity.BLOCK,
}


class QACollector:
    def __init__(self) -> None:
        self.alerts: list[Alert] = []

    def add(self, code: str, message: str, *, page: int | None = None, severity: Severity | None = None, **data) -> None:
        sev = severity or DEFAULT_SEVERITY.get(code, Severity.WARN)
        self.alerts.append(Alert(code, sev, page, message, data))

    def report(self, *, gates: dict[str, bool] | None = None, stats: dict | None = None) -> QAReport:
        gates = gates or {}
        blocking = [asdict(a) for a in self.alerts if a.severity == Severity.BLOCK]
        warnings = [asdict(a) for a in self.alerts if a.severity == Severity.WARN]
        repairs = [asdict(a) for a in self.alerts if a.severity == Severity.INFO]
        failed_gates = [g for g, ok in gates.items() if not ok]
        if blocking or failed_gates:
            status = "QUARANTINE"
        elif warnings:
            status = "WARN"
        elif repairs:
            status = "PASS_WITH_REPAIRS"
        else:
            status = "PASS"
        for b in blocking + warnings + repairs:
            b["severity"] = b["severity"].value if isinstance(b["severity"], Severity) else b["severity"]
        return QAReport(status, blocking, warnings, repairs, gates, stats or {})


def classify_legacy_alert(message: str) -> tuple[str, Severity]:
    """Traduit un message `vlm_alerts` du builder en code typé."""
    m = message.strip()
    rules = [
        ("Tableau p.", "réaligné", "table_native_realign"),
        ("Texte de figure", "", "figure_text_incomplete"),
        ("Commentaire OCR écarté", "", "ocr_comment_dropped"),
        ("HARD GATE troncature", "", "truncation"),
        ("HARD GATE légende de tableau orpheline", "", "table_rows_missing"),
    ]
    for prefix, contains, code in rules:
        if m.startswith(prefix) and (not contains or contains in m):
            return code, DEFAULT_SEVERITY.get(code, Severity.WARN)
    return "unknown", Severity.WARN


__all__ = ["Severity", "Alert", "QAReport", "QACollector", "DEFAULT_SEVERITY", "classify_legacy_alert"]
