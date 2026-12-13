"""Identité exacte d'un run : version du code, modèle(s), réglages, empreinte des sources.

Constats :
- fr-bench : le run `f4ee1b57fdae` est étiqueté « Qwen3.5-9B » dans metrics.json alors que ses 721
  documents ont été produits par LightOnOCR-3-4B (le libellé vient de la config au moment de l'éval) ;
- CND : plusieurs versions du code écrivaient le même champ `extractor` (version de schéma figée) :
  impossible de savoir quel code a produit un JSON.

Le manifeste est calculé une fois au démarrage du worker, écrit dans chaque document et chaque run, et
sert de préfixe aux clés de cache VLM (`SafeVLMEngine.identity`).
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


def source_digest(package_dir: Path, patterns: tuple[str, ...] = ("*.py",)) -> str:
    """SHA-256 du contenu des sources (ordre trié) : change dès qu'une ligne de code change."""
    h = hashlib.sha256()
    for pat in patterns:
        for p in sorted(package_dir.rglob(pat)):
            if "__pycache__" in p.parts:
                continue
            h.update(p.relative_to(package_dir).as_posix().encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


@dataclass
class RunManifest:
    pipeline: str
    pipeline_version: str
    text_model: str
    figure_model: str | None
    settings: dict = field(default_factory=dict)
    code_digest: str = ""
    created_utc: str = field(default_factory=lambda: _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"))

    @property
    def label(self) -> str:
        """Libellé lisible et non ambigu (à écrire dans `extractor` de chaque document)."""
        fig = f"+{self.figure_model}" if self.figure_model else ""
        return f"{self.pipeline}-{self.pipeline_version}[{self.code_digest}]:{self.text_model}{fig}"

    @property
    def identity(self) -> str:
        """Empreinte stable (hors date) pour les clés de cache."""
        payload = {k: v for k, v in asdict(self).items() if k != "created_utc"}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]

    def to_json(self) -> str:
        return json.dumps({**asdict(self), "label": self.label, "identity": self.identity}, ensure_ascii=False, indent=2)

    @classmethod
    def build(
        cls,
        *,
        pipeline: str = "pdf2md_extractor",
        pipeline_version: str,
        text_model: str,
        figure_model: str | None,
        settings: dict,
        package_dirs: list[Path],
    ) -> "RunManifest":
        digest = hashlib.sha256("".join(source_digest(d) for d in package_dirs).encode()).hexdigest()[:12]
        return cls(pipeline, pipeline_version, text_model, figure_model, dict(sorted(settings.items())), digest)


__all__ = ["RunManifest", "source_digest"]
