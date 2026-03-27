from __future__ import annotations

import argparse
from pathlib import Path

import rag_faiss_utils as rag


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Construye el índice semántico FAISS para uno o varios modelos de embeddings."
    )
    parser.add_argument(
        "--model",
        choices=sorted(rag.MODEL_SPECS.keys()),
        help="Alias del modelo que se quiere indexar.",
    )
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Construye el índice para todos los modelos configurados.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=rag.DEFAULT_CHUNK_SIZE,
        help=f"Tamaño máximo del chunk en caracteres (default: {rag.DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=rag.DEFAULT_CHUNK_OVERLAP,
        help=f"Solape aproximado entre chunks en caracteres (default: {rag.DEFAULT_CHUNK_OVERLAP}).",
    )
    return parser.parse_args()


def resolve_models(args: argparse.Namespace) -> list[str]:
    if args.model:
        return [args.model]
    return list(rag.MODEL_SPECS.keys())


def main() -> None:
    args = parse_args()
    models_to_build = resolve_models(args)

    print("=== BLOQUE 3Bis | Construcción del índice FAISS ===")
    print(f"Carpeta del proyecto: {Path(__file__).resolve().parent}")
    print(f"Chunk size: {args.chunk_size} | Chunk overlap: {args.chunk_overlap}")
    print()

    documents = rag.load_documents()
    if not documents:
        raise SystemExit("No se han encontrado documentos en la carpeta `documentos/`.")

    print(f"[1/4] Documentos cargados: {len(documents)}")
    for document in documents:
        print(f"  - {document.source} ({len(document.text)} caracteres)")

    chunks = rag.chunk_documents(
        documents,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    print(f"[2/4] Chunks generados: {len(chunks)}")

    manifest = {
        "project": "RAG semántico con FAISS",
        "built_at": rag.utc_timestamp(),
        "chunk_config": {
            "chunk_size": args.chunk_size,
            "chunk_overlap": args.chunk_overlap,
        },
        "documents": [document.source for document in documents],
        "models": [],
    }

    for position, alias in enumerate(models_to_build, start=1):
        spec = rag.get_model_spec(alias)
        print()
        print(f"[3.{position}] Generando embeddings con {spec.label} ({spec.model_name})")
        embeddings = rag.encode_texts([chunk["text"] for chunk in chunks], alias, query_mode=False)
        index = rag.build_faiss_index(embeddings)
        meta = {
            "alias": spec.alias,
            "label": spec.label,
            "model_name": spec.model_name,
            "document_prefix": spec.document_prefix,
            "query_prefix": spec.query_prefix,
            "built_at": rag.utc_timestamp(),
            "document_count": len(documents),
            "chunk_count": len(chunks),
            "embedding_dimension": int(embeddings.shape[1]),
            "chunk_size": args.chunk_size,
            "chunk_overlap": args.chunk_overlap,
        }
        paths = rag.save_index_artifacts(alias, index, chunks, meta)
        manifest["models"].append(
            {
                "alias": spec.alias,
                "label": spec.label,
                "model_name": spec.model_name,
                "index_path": str(paths["index_path"].relative_to(rag.PROJECT_ROOT)),
                "chunks_path": str(paths["chunks_path"].relative_to(rag.PROJECT_ROOT)),
                "meta_path": str(paths["meta_path"].relative_to(rag.PROJECT_ROOT)),
            }
        )
        print(f"      Índice guardado en: {paths['index_path']}")

    manifest_path = rag.save_manifest(manifest)
    rag.load_index_bundle.cache_clear()

    print()
    print("[4/4] Construcción completada")
    print(f"Manifest guardado en: {manifest_path}")
    print("Modelos indexados:")
    for model in manifest["models"]:
        print(f"  - {model['alias']} -> {model['model_name']}")


if __name__ == "__main__":
    main()
