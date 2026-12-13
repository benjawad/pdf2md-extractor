"""Configuration centrale, constantes et construction paresseuse de l'image/volumes Modal."""
from dataclasses import dataclass

APP_NAME = "pdf2md-extractor"
# Version du schéma JSON des documents produits (indépendante du code).
SCHEMA_VERSION = "1"

# ==================== QWEN3.5-9B (commenté à part) ====================
# MODEL_ID = "Qwen/Qwen3.5-9B"
# DEFAULT_MAX_MODEL_LEN = 12288
# DEFAULT_MAX_DIM = 2400

# ==================== LIGHTONOCR-3-4B (actif) ====================
MODEL_ID = "lightonai/LightOnOCR-3-4B"
DEFAULT_MAX_MODEL_LEN = 16384
DEFAULT_MAX_DIM = 2048


def is_lighton_model(model_id: str | None = None) -> bool:
    """Retourne True si le modèle actif appartient à la famille LightOnOCR."""
    mid = (MODEL_ID if model_id is None else model_id) or ""
    return "lightonocr" in mid.lower()


@dataclass(frozen=True)
class ExtractorConfig:
    """Paramètres immuables d'exécution du pipeline hybride Docling + VLM (LightOnOCR-3-4B / Qwen3.5-9B)."""

    app_name: str = APP_NAME
    model_id: str = MODEL_ID
    schema_version: str = SCHEMA_VERSION
    gpu: str = "L40S"
    timeout: int = 3600
    scaledown_window: int = 300
    max_num_seqs: int = 32
    max_model_len: int = DEFAULT_MAX_MODEL_LEN
    gpu_memory_utilization_pct: int = 90
    enforce_eager: bool = False
    dpi: int = 300
    max_dim: int = DEFAULT_MAX_DIM
    max_pixels: int | None = None
    hf_cache_volume: str = "hf-cache"
    vllm_cache_volume: str = "vllm-cache"
    results_volume: str = "ocr-results"
    # Modes natifs LightOnOCR-3-4B (pont depuis les prompts Qwen)
    lighton_ocr_mode: str = "transcription"
    lighton_table_mode: str = "grounding"
    lighton_toc_mode: str = "grounding"
    lighton_figure_mode: str = "grounding"
    lighton_triage_mode: str = "grounding"
    lighton_fullpage_mode: str = "transcription"
    lighton_temperature: float = 0.0
    lighton_top_p: float = 1.0
    # Feature flags indépendants pour tests A/B résolution / processeur (ex: 1540 px / 2560 px)
    lighton_max_dim_override: int | None = None
    mm_processor_kwargs: tuple[tuple[str, object], ...] | None = None
    # Feature flags des composants (tests A/B)
    enable_canonical_table_ir: bool = True
    enable_verbatim_figure_labels: bool = True
    enable_table_in_text_prompt: bool = True
    enable_picture_table_recovery: bool = True
    enable_vector_grid_table_recovery: bool = True
    enable_body_coverage_audit: bool = True
    enable_cnd_margin_protection: bool = True
    enable_monopage_margin_preservation: bool = True
    enable_fullpage_fast_path: bool = True
    # Garde-fou de lisibilité du Fast-Path pleine page. Une page native dense (>= N mots PyMuPDF)
    # dont la hauteur médiane de mot, une fois rendue (min(dpi/72, max_dim/grand_côté) px/pt), est < seuil
    # reste en crops Docling (meilleure résolution par colonne). Calibré hors ligne sur fr-bench :
    # +14 tests `tiny_text`, 0 perte `multicolumn`. 0.0 désactive le garde-fou.
    fullpage_min_glyph_px: float = 20.0
    fullpage_glyph_guard_min_words: int = 600
    # Rattrapage des régions Docling omises par la lecture pleine page (légendes, encadrés).
    # Une région texte native dont < `fullpage_rescue_max_coverage` des trigrammes de mots PyMuPDF se
    # retrouvent dans la sortie pleine page est relue en crop puis insérée à sa place de lecture,
    # si elle passe 3 filtres (précision vs couche native >= 0,5 ; <= 80 % de mots déjà présents ; pas de HTML).
    # A/B fr-bench (dev slice 460 tests, run a8d0562eb845_rescue) : 76,09 -> 77,83 % (+8 nets), précision vs couche
    # native inchangée (0,738 -> 0,739). Activé par défaut.
    enable_fullpage_coverage_rescue: bool = True
    fullpage_rescue_max_coverage: float = 0.5
    fullpage_rescue_max_crops_per_page: int = 12

    def build_modal_image(self, *, include_local_source: bool = True):
        """Construit l'image Modal CUDA 12.8 + vLLM + Docling (monte le package sans rebuild Docker)."""
        import modal

        img = (
            modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
            .entrypoint([])
            .apt_install("libgl1", "libglib2.0-0")
            .uv_pip_install(
                "vllm>=0.17.0",
                "transformers>=5.5.4",
                "pydantic>=2.7",
                "docling",
                "rapidocr-onnxruntime",
                "pypdfium2",
                "pymupdf",
                "pillow",
                "beautifulsoup4",
                "qwen-vl-utils",
                "huggingface-hub",
                "tqdm",
            )
            .env(
                {
                    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                    "HF_XET_HIGH_PERFORMANCE": "1",
                    "HF_HOME": "/root/.cache/huggingface",
                    "VLLM_CACHE_ROOT": "/root/.cache/vllm",
                    "TORCHINDUCTOR_CACHE_DIR": "/root/.cache/vllm/inductor",
                }
            )
        )
        if include_local_source:
            img = img.add_local_python_source("pdf2md_extractor")
        return img

    def build_modal_volumes(self):
        """Retourne les trois volumes Modal persistants (HF, vLLM, résultats/cache)."""
        import modal

        return (
            modal.Volume.from_name(self.hf_cache_volume, create_if_missing=True),
            modal.Volume.from_name(self.vllm_cache_volume, create_if_missing=True),
            modal.Volume.from_name(self.results_volume, create_if_missing=True),
        )


DEFAULT_CONFIG = ExtractorConfig()

_MODAL_OBJECTS_CACHE: dict[str, object] = {}


def _ensure_modal_objects() -> dict[str, object]:
    if not _MODAL_OBJECTS_CACHE:
        hf_c, vllm_c, res_v = DEFAULT_CONFIG.build_modal_volumes()
        _MODAL_OBJECTS_CACHE["image"] = DEFAULT_CONFIG.build_modal_image(include_local_source=True)
        _MODAL_OBJECTS_CACHE["hf_cache"] = hf_c
        _MODAL_OBJECTS_CACHE["vllm_cache"] = vllm_c
        _MODAL_OBJECTS_CACHE["results_vol"] = res_v
    return _MODAL_OBJECTS_CACHE


def __getattr__(name: str):
    if name in ("image", "hf_cache", "vllm_cache", "results_vol"):
        obj = _ensure_modal_objects()[name]
        globals()[name] = obj
        return obj
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "APP_NAME",
    "MODEL_ID",
    "DEFAULT_MAX_MODEL_LEN",
    "DEFAULT_MAX_DIM",
    "SCHEMA_VERSION",
    "is_lighton_model",
    "ExtractorConfig",
    "DEFAULT_CONFIG",
    "image",
    "hf_cache",
    "vllm_cache",
    "results_vol",
]
