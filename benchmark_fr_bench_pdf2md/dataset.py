"""Shared helpers for the fr-bench-pdf2md dataset: download, page keys and stratified sampling."""
from __future__ import annotations

import hashlib
from pathlib import Path


def page_key(rel_dir: str, pdf_name: str) -> str:
    digest = hashlib.sha256(f"{rel_dir}/{pdf_name}".encode("utf-8")).hexdigest()[:20]
    return f"frbench_{digest}"


def stratified_sample(pages_meta: list[dict], limit: int) -> list[dict]:
    """Échantillonne `limit` pages de façon équilibrée à travers toutes les catégories."""
    if limit >= len(pages_meta):
        return pages_meta
    by_cat: dict[str, list[dict]] = {}
    for pm in pages_meta:
        by_cat.setdefault(pm["primary_category"], []).append(pm)
    cats = sorted(by_cat)
    selected: list[dict] = []
    cursors = {c: 0 for c in cats}
    while len(selected) < limit:
        progressed = False
        for c in cats:
            if len(selected) >= limit:
                break
            idx = cursors[c]
            if idx < len(by_cat[c]):
                selected.append(by_cat[c][idx])
                cursors[c] += 1
                progressed = True
        if not progressed:
            break
    return selected


def ensure_dataset(data_dir: Path, repo_id: str = "pulsia/fr-bench-pdf2md") -> Path:
    """Télécharge `pulsia/fr-bench-pdf2md` dans `data_dir` si absent."""
    pdfs_dir = data_dir / "pdfs"
    if pdfs_dir.is_dir() and any(pdfs_dir.rglob("*.jsonl")):
        return data_dir
    from huggingface_hub import snapshot_download

    print(f"Téléchargement du dataset HuggingFace `{repo_id}` dans {data_dir}…", flush=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(data_dir),
        token=False,
    )
    return data_dir


