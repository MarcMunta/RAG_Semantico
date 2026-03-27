from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

PROJECT_ROOT = Path(__file__).resolve().parent
DOCUMENTS_DIR = PROJECT_ROOT / "documentos"
INDEX_DIR = PROJECT_ROOT / "index"
DEFAULT_CHUNK_SIZE = 450
DEFAULT_CHUNK_OVERLAP = 80
DEFAULT_TOP_K = 3
MIN_TOP_K = 1
MAX_TOP_K = 5


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    label: str
    model_name: str
    document_prefix: str = ""
    query_prefix: str = ""


@dataclass(frozen=True)
class DocumentRecord:
    source: str
    text: str


@dataclass(frozen=True)
class ChunkRecord:
    source: str
    chunk_id: str
    text: str
    start_char: int
    end_char: int


@dataclass(frozen=True)
class SearchResult:
    rank: int
    source: str
    chunk_id: str
    text: str
    score: float
    similarity_percent: float
    start_char: int
    end_char: int


MODEL_SPECS: dict[str, ModelSpec] = {
    "mini_lm": ModelSpec(
        alias="mini_lm",
        label="MiniLM multilingüe",
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ),
    "e5_small": ModelSpec(
        alias="e5_small",
        label="E5 multilingüe small",
        model_name="intfloat/multilingual-e5-small",
        document_prefix="passage: ",
        query_prefix="query: ",
    ),
}


def import_faiss():
    try:
        import faiss  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "FAISS no está instalado. Ejecuta `pip install -r requirements.txt` antes de indexar."
        ) from exc
    return faiss


def import_sentence_transformer():
    try:
        from sentence_transformers import SentenceTransformer
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "sentence-transformers no está instalado. Ejecuta `pip install -r requirements.txt` antes de generar embeddings."
        ) from exc
    return SentenceTransformer


def ensure_runtime_directories() -> None:
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)


def get_model_spec(alias: str) -> ModelSpec:
    if alias not in MODEL_SPECS:
        raise KeyError(f"Modelo desconocido: {alias}")
    return MODEL_SPECS[alias]


def list_model_specs() -> list[ModelSpec]:
    return list(MODEL_SPECS.values())


def load_documents(directory: Path | None = None) -> list[DocumentRecord]:
    documents_dir = directory or DOCUMENTS_DIR
    if not documents_dir.exists():
        return []

    records: list[DocumentRecord] = []
    for path in sorted(documents_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            records.append(DocumentRecord(source=path.name, text=text))
    return records


def _paragraph_matches(text: str) -> list[tuple[str, int, int]]:
    matches: list[tuple[str, int, int]] = []
    for match in re.finditer(r"\S[\s\S]*?(?=\n\s*\n|\Z)", text):
        raw = match.group(0)
        leading = len(raw) - len(raw.lstrip())
        trailing = len(raw) - len(raw.rstrip())
        start = match.start() + leading
        end = match.end() - trailing
        clean = text[start:end]
        if clean.strip():
            matches.append((clean, start, end))
    return matches


def _combine_paragraphs(paragraphs: Sequence[tuple[str, int, int]], start_idx: int, end_idx: int, source: str) -> ChunkRecord:
    start_char = paragraphs[start_idx][1]
    end_char = paragraphs[end_idx][2]
    text = "\n\n".join(block for block, _, _ in paragraphs[start_idx : end_idx + 1]).strip()
    return ChunkRecord(
        source=source,
        chunk_id=f"{Path(source).stem}-{start_idx + 1:03d}-{end_idx + 1:03d}",
        text=text,
        start_char=start_char,
        end_char=end_char,
    )


def chunk_document(document: DocumentRecord, chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP) -> list[ChunkRecord]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap debe ser menor que chunk_size")

    paragraphs = _paragraph_matches(document.text)
    if not paragraphs:
        return []

    chunks: list[ChunkRecord] = []
    start_idx = 0

    while start_idx < len(paragraphs):
        end_idx = start_idx
        current_len = len(paragraphs[start_idx][0])

        while end_idx + 1 < len(paragraphs):
            next_len = current_len + 2 + len(paragraphs[end_idx + 1][0])
            if next_len > chunk_size and end_idx > start_idx:
                break
            if next_len > chunk_size and end_idx == start_idx:
                end_idx += 1
                current_len = next_len
                break
            end_idx += 1
            current_len = next_len

        chunk = _combine_paragraphs(paragraphs, start_idx, end_idx, document.source)
        chunks.append(chunk)

        if end_idx >= len(paragraphs) - 1:
            break

        next_start_char = max(chunk.end_char - chunk_overlap, chunk.start_char + 1)
        candidate_idx = start_idx + 1
        for idx in range(start_idx + 1, len(paragraphs)):
            if paragraphs[idx][2] > next_start_char:
                candidate_idx = idx
                break
        start_idx = candidate_idx

    return chunks


def chunk_documents(
    documents: Sequence[DocumentRecord],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict]:
    all_chunks: list[dict] = []
    for document in documents:
        for chunk in chunk_document(document, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            all_chunks.append(asdict(chunk))
    return all_chunks


def prepare_texts_for_embeddings(texts: Sequence[str], model_alias: str, query_mode: bool) -> list[str]:
    spec = get_model_spec(model_alias)
    prefix = spec.query_prefix if query_mode else spec.document_prefix
    return [f"{prefix}{text}" if prefix else text for text in texts]


@lru_cache(maxsize=None)
def get_embedder(model_alias: str):
    spec = get_model_spec(model_alias)
    SentenceTransformer = import_sentence_transformer()
    try:
        from huggingface_hub.utils import disable_progress_bars

        disable_progress_bars()
    except Exception:
        pass
    try:
        from transformers.utils import logging as transformers_logging

        transformers_logging.set_verbosity_error()
    except Exception:
        pass
    return SentenceTransformer(spec.model_name)


def encode_texts(
    texts: Sequence[str],
    model_alias: str,
    *,
    query_mode: bool,
    encoder=None,
) -> np.ndarray:
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)

    model = encoder or get_embedder(model_alias)
    prepared = prepare_texts_for_embeddings(texts, model_alias=model_alias, query_mode=query_mode)
    vectors = model.encode(
        prepared,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def build_faiss_index(embeddings: np.ndarray):
    if embeddings.size == 0:
        raise ValueError("No se puede construir un índice sin embeddings")
    faiss = import_faiss()
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(np.ascontiguousarray(embeddings))
    return index


def model_index_dir(model_alias: str) -> Path:
    return INDEX_DIR / model_alias


def save_index_artifacts(model_alias: str, index, chunks: Sequence[dict], meta: dict) -> dict[str, Path]:
    ensure_runtime_directories()
    faiss = import_faiss()
    destination = model_index_dir(model_alias)
    destination.mkdir(parents=True, exist_ok=True)

    index_path = destination / "faiss.index"
    chunks_path = destination / "chunks.json"
    meta_path = destination / "meta.json"

    faiss.write_index(index, str(index_path))
    chunks_path.write_text(json.dumps(list(chunks), ensure_ascii=False, indent=2), encoding="utf-8")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"index_path": index_path, "chunks_path": chunks_path, "meta_path": meta_path}


def save_manifest(manifest: dict, manifest_path: Path | None = None) -> Path:
    ensure_runtime_directories()
    path = manifest_path or INDEX_DIR / "manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_manifest(manifest_path: Path | None = None) -> dict:
    path = manifest_path or INDEX_DIR / "manifest.json"
    if not path.exists():
        return {"models": [], "chunk_config": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def get_built_models() -> list[dict]:
    manifest = load_manifest()
    return manifest.get("models", [])


@lru_cache(maxsize=None)
def load_index_bundle(model_alias: str):
    faiss = import_faiss()
    destination = model_index_dir(model_alias)
    index_path = destination / "faiss.index"
    chunks_path = destination / "chunks.json"
    meta_path = destination / "meta.json"

    if not index_path.exists() or not chunks_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"No existe el índice para `{model_alias}`. Ejecuta `python build_index.py --all-models`."
        )

    index = faiss.read_index(str(index_path))
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return index, chunks, meta


def score_to_similarity_percent(score: float) -> float:
    return round(max(0.0, min(1.0, score)) * 100.0, 2)


def clamp_top_k(top_k: int) -> int:
    return max(MIN_TOP_K, min(MAX_TOP_K, top_k))


def search_index(question: str, model_alias: str, top_k: int = DEFAULT_TOP_K, *, encoder=None) -> list[dict]:
    if not question.strip():
        return []

    index, chunks, _meta = load_index_bundle(model_alias)
    query_vector = encode_texts([question], model_alias=model_alias, query_mode=True, encoder=encoder)
    top_k = clamp_top_k(top_k)
    scores, indices = index.search(np.ascontiguousarray(query_vector), top_k)

    results: list[dict] = []
    for rank, (score, chunk_idx) in enumerate(zip(scores[0], indices[0]), start=1):
        if chunk_idx < 0 or chunk_idx >= len(chunks):
            continue
        chunk = chunks[chunk_idx]
        result = SearchResult(
            rank=rank,
            source=chunk["source"],
            chunk_id=chunk["chunk_id"],
            text=chunk["text"],
            score=round(float(score), 4),
            similarity_percent=score_to_similarity_percent(float(score)),
            start_char=chunk["start_char"],
            end_char=chunk["end_char"],
        )
        results.append(asdict(result))
    return results


def build_context(retrieved_chunks: Sequence[dict]) -> str:
    if not retrieved_chunks:
        return "No se ha recuperado contexto."

    context_blocks = []
    for chunk in retrieved_chunks:
        context_blocks.append(
            (
                f"[Fuente: {chunk['source']} | Chunk: {chunk['chunk_id']} | "
                f"Similitud: {chunk['score']:.4f}]\n{chunk['text']}"
            )
        )
    return "\n\n".join(context_blocks)


def build_prompt(question: str, retrieved_chunks: Sequence[dict]) -> str:
    context = build_context(retrieved_chunks)
    return (
        "Responde usando solo la información del contexto. "
        "Si el contexto no basta, dilo explícitamente.\n\n"
        f"Contexto:\n{context}\n\n"
        f"Pregunta:\n{question.strip()}\n\n"
        "Respuesta:"
    )


def summarise_comparison(comparison_results: Sequence[dict]) -> str:
    if not comparison_results:
        return ""

    ranked = sorted(
        comparison_results,
        key=lambda item: item["results"][0]["score"] if item["results"] else -math.inf,
        reverse=True,
    )
    winner = ranked[0]
    if len(ranked) == 1 or not winner["results"]:
        return "Solo hay un modelo indexado, así que no hay comparación disponible."

    top_chunk = winner["results"][0]
    runner_up = ranked[1]
    if runner_up["results"] and runner_up["results"][0]["source"] == top_chunk["source"]:
        return (
            f"Los dos modelos coinciden en la fuente principal ({top_chunk['source']}), "
            f"pero {winner['label']} obtiene una similitud más alta ({top_chunk['score']:.4f})."
        )
    return (
        f"{winner['label']} parece ajustar mejor la consulta porque coloca primero "
        f"`{top_chunk['source']}` con similitud {top_chunk['score']:.4f}."
    )


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()
