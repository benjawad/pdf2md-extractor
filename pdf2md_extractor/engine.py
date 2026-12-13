"""Appel vLLM sûr et reproductible.

Trois défauts constatés dans les runs précédents sont traités à la racine :

1. Décalage des sorties (F1, −26 tests fr-bench) : `_generate_cached` associait les sorties par
   position (`zip`). Après une annulation Modal, une requête orpheline restait dans le moteur et toutes
   les réponses d'un lot glissaient d'un cran. Purger les orphelines et couper l'excédent ne suffit pas :
   cela suppose encore que l'ordre est bon. Ici chaque requête reçoit un identifiant explicite ; les sorties
   sont rattachées par `request_id`, jamais par position, et toute sortie inconnue est rejetée.
2. Bruit de ré-inférence (15 des 16 pertes hors tiny_text, similarité 0,77–0,99) : les retries
   à température > 0 n'avaient pas de graine. Ici chaque requête porte une graine dérivée de son contenu
   (`seed = hash(image, prompt, tentative)`) : un retry donne le même texte d'un run à l'autre.
3. Cache : la clé inclut l'image, le prompt, les paramètres d'échantillonnage ET l'identité du modèle
   et du pipeline (manifeste), pour qu'un changement de modèle n'emprunte jamais une réponse d'un autre.

Le module est importable sans vLLM (tests CPU avec un moteur factice).
"""
from __future__ import annotations

import hashlib
import io
import itertools
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


class _EngineLike(Protocol):  # sous-ensemble de vllm.LLMEngine utilisé ici
    def add_request(self, request_id: str, prompt: Any, params: Any) -> None: ...
    def has_unfinished_requests(self) -> bool: ...
    def step(self) -> list: ...
    def abort_request(self, request_id: str | list[str]) -> None: ...


@dataclass
class VLMRequest:
    """Une requête VLM : image PIL + prompt déjà formaté + paramètres d'échantillonnage."""

    image: Any
    prompt: str
    max_tokens: int = 4096
    temperature: float = 0.0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    stop: list[str] | None = None
    attempt: int = 0  # 0 = passe 1 ; 1, 2 = retries
    tag: str = ""  # kind de la région, pour le cache et les journaux
    request_id: str = field(default="", repr=False)


@dataclass
class VLMResult:
    request_id: str
    text: str
    finish_reason: str | None
    from_cache: bool = False


def image_digest(img: Any) -> str:
    """SHA-256 des pixels PNG (déterministe, indépendant du nom de fichier)."""
    if img is None:
        return "none"
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def derive_seed(img_hash: str, prompt: str, attempt: int) -> int:
    h = hashlib.sha256(f"{img_hash}|{prompt}|{attempt}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


class SafeVLMEngine:
    """
    Enveloppe autour de `vllm.LLM` :
    - `run(requests)` renvoie une liste de `VLMResult` alignée sur `requests` par identifiant ;
    - purge les requêtes orphelines avant chaque lot ;
    - graine déterministe par requête ; cache disque optionnel (`cache.get/put`).
    """

    def __init__(
        self,
        llm: Any,
        *,
        sampling_factory: Callable[..., Any] | None = None,
        cache: Any = None,
        identity: str = "",
        log: Callable[[str], None] = print,
    ) -> None:
        self.llm = llm
        self.cache = cache
        self.identity = identity  # ex. manifeste « pdf2md_extractor 10.0.0 / LightOnOCR-3-4B / dpi=300… »
        self.log = log
        self._lock = threading.Lock()
        self._ids = itertools.count(1)  # atomique : run() peut être appelé depuis plusieurs threads
        self._sampling_factory = sampling_factory or self._default_sampling

    # ------------------------------------------------------------------ sampling
    @staticmethod
    def _default_sampling(**kw):  # pragma: no cover - nécessite vLLM
        from vllm import SamplingParams

        return SamplingParams(**kw)

    def _params_for(self, req: VLMRequest, img_hash: str):
        kw: dict[str, Any] = {
            "temperature": req.temperature,
            "top_p": req.top_p,
            "max_tokens": req.max_tokens,
            "repetition_penalty": req.repetition_penalty,
            "seed": derive_seed(img_hash, req.prompt, req.attempt),
        }
        if req.stop:
            kw["stop"] = list(req.stop)
        return self._sampling_factory(**kw)

    def cache_key(self, req: VLMRequest, img_hash: str) -> str:
        raw = "|".join(
            [
                self.identity,
                img_hash,
                req.prompt,
                f"{req.max_tokens}/{req.temperature}/{req.top_p}/{req.repetition_penalty}/{req.attempt}",
                ",".join(req.stop or []),
                req.tag,
            ]
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    # ------------------------------------------------------------------ moteur
    def _engine(self) -> _EngineLike | None:
        return getattr(self.llm, "llm_engine", None)

    def drain_orphans(self) -> int:
        """Annule puis vide les requêtes restées dans le moteur (generate interrompu, input Modal annulé)."""
        eng = self._engine()
        if eng is None or not hasattr(eng, "has_unfinished_requests"):
            return 0
        drained = 0
        steps = 0
        while eng.has_unfinished_requests() and steps < 100_000:
            for o in eng.step() or []:
                if getattr(o, "finished", False):
                    drained += 1
            steps += 1
        if drained or steps:
            self.log(f"[VLM][WARN] {drained} requête(s) orpheline(s) purgée(s) avant le lot ({steps} steps)")
        return drained

    def _next_id(self) -> str:
        return f"me-{next(self._ids):09d}"

    def run(self, requests: list[VLMRequest]) -> list[VLMResult]:
        """Exécute un lot ; résultat aligné sur `requests` (par identifiant, jamais par position)."""
        if not requests:
            return []
        results: dict[str, VLMResult] = {}
        pending: list[tuple[VLMRequest, str, str]] = []  # (req, img_hash, cache_key)
        for req in requests:
            req.request_id = req.request_id or self._next_id()
            h = image_digest(req.image)
            key = self.cache_key(req, h)
            hit = self.cache.get(key) if self.cache is not None else None
            if hit is not None:
                results[req.request_id] = VLMResult(req.request_id, hit["text"], hit.get("finish_reason"), True)
            else:
                pending.append((req, h, key))

        if pending:
            with self._lock:
                self.drain_orphans()
                outs = self._generate([(r, h) for r, h, _ in pending])
            by_id = {o.request_id: o for o in outs}
            unknown = set(by_id) - {r.request_id for r, _, _ in pending}
            if unknown:
                self.log(f"[VLM][ALERT] {len(unknown)} sortie(s) sans requête correspondante écartée(s) : {sorted(unknown)[:5]}")
            for req, _h, key in pending:
                o = by_id.get(req.request_id)
                if o is None:
                    raise RuntimeError(f"vLLM : aucune sortie pour la requête {req.request_id} ({req.tag}) — lot refusé")
                comp = o.outputs[0]
                res = VLMResult(req.request_id, comp.text, getattr(comp, "finish_reason", None))
                results[req.request_id] = res
                if self.cache is not None and res.finish_reason != "abort":
                    self.cache.put(key, {"text": res.text, "finish_reason": res.finish_reason})
        return [results[r.request_id] for r in requests]

    def _generate(self, items: list[tuple[VLMRequest, str]]) -> list:
        """
        Soumission avec identifiants explicites. Avec un moteur exposant `add_request` (vLLM), on pilote
        la boucle `step()` nous-mêmes ; sinon on retombe sur `llm.generate` puis on ré-étiquette les
        sorties dans l'ordre (cas des moteurs factices sans identifiants).
        """
        eng = self._engine()
        if eng is not None and hasattr(eng, "add_request") and hasattr(eng, "step"):
            for req, h in items:
                prompt = {"prompt": req.prompt, "multi_modal_data": {"image": req.image}}
                eng.add_request(req.request_id, prompt, self._params_for(req, h))
            finished: list = []
            wanted = {req.request_id for req, _ in items}
            try:
                while eng.has_unfinished_requests():
                    for o in eng.step() or []:
                        if getattr(o, "finished", False):
                            finished.append(o)
            except BaseException:
                # Interruption (annulation Modal…) : on retire NOS requêtes du moteur avant de propager.
                try:
                    eng.abort_request(sorted(wanted))
                except Exception:
                    pass
                raise
            return finished
        # Repli : API haut niveau sans identifiants -> on vérifie strictement le nombre.
        reqs = [{"prompt": r.prompt, "multi_modal_data": {"image": r.image}} for r, _ in items]
        params = [self._params_for(r, h) for r, h in items]
        outs = list(self.llm.generate(reqs, params, use_tqdm=False))
        if len(outs) != len(items):
            raise RuntimeError(f"vLLM generate : {len(outs)} sorties pour {len(items)} requêtes (lot refusé)")
        for o, (r, _h) in zip(outs, items):
            try:
                o.request_id = r.request_id
            except Exception:
                pass
        return outs


class DiskJSONCache:
    """Cache disque minimal clé -> JSON (une entrée par fichier, écriture atomique)."""

    def __init__(self, root) -> None:
        from pathlib import Path

        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str):
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        import json

        p = self._path(key)
        if not p.is_file():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def put(self, key: str, value: dict) -> None:
        import json
        import os
        import tempfile

        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(value, fh, ensure_ascii=False)
        os.replace(tmp, p)


__all__ = ["VLMRequest", "VLMResult", "SafeVLMEngine", "DiskJSONCache", "image_digest", "derive_seed"]
