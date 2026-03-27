from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

import app_faiss
import rag_faiss_utils as rag


class SemanticFakeEncoder:
    def encode(self, texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False):
        vectors = []
        for text in texts:
            lowered = text.lower()
            vector = np.array(
                [
                    3.0 if any(token in lowered for token in ("router", "reinicio", "resetear", "reset")) else 0.0,
                    2.5 if any(token in lowered for token in ("ram", "bios", "hardware")) else 0.0,
                    2.0 if any(token in lowered for token in ("servidor", "service", "systemctl")) else 0.0,
                    len(lowered) / 500.0,
                ],
                dtype=np.float32,
            )
            norm = np.linalg.norm(vector)
            if normalize_embeddings and norm > 0:
                vector = vector / norm
            vectors.append(vector)
        return np.vstack(vectors)


class RagFaissUnitTests(unittest.TestCase):
    def test_chunk_document_generates_overlap(self):
        text = (
            "Primer párrafo sobre redes y routers.\n\n"
            "Segundo párrafo sobre reinicio de router y conectividad.\n\n"
            "Tercer párrafo sobre pruebas posteriores y verificación.\n\n"
            "Cuarto párrafo para forzar más de un chunk."
        )
        document = rag.DocumentRecord(source="red.txt", text=text)

        chunks = rag.chunk_document(document, chunk_size=90, chunk_overlap=25)

        self.assertGreaterEqual(len(chunks), 2)
        self.assertLess(chunks[1].start_char, chunks[0].end_char)

    def test_prompt_builder_contains_context_and_question(self):
        retrieved_chunks = [
            {
                "source": "red.txt",
                "chunk_id": "red-001",
                "text": "Protocolo de reinicio del router.",
                "score": 0.9876,
                "similarity_percent": 98.76,
                "start_char": 0,
                "end_char": 40,
            }
        ]

        prompt = rag.build_prompt("¿Cómo reseteo el router?", retrieved_chunks)

        self.assertIn("Responde usando solo la información del contexto", prompt)
        self.assertIn("Protocolo de reinicio del router.", prompt)
        self.assertIn("¿Cómo reseteo el router?", prompt)

    def test_save_load_and_search_index_bundle(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            original_index_dir = rag.INDEX_DIR
            rag.INDEX_DIR = Path(tmp_dir)
            rag.load_index_bundle.cache_clear()
            try:
                chunks = [
                    {
                        "source": "red.txt",
                        "chunk_id": "red-001",
                        "text": "Procedimiento de reinicio del router.",
                        "start_char": 0,
                        "end_char": 40,
                    },
                    {
                        "source": "hardware.txt",
                        "chunk_id": "hardware-001",
                        "text": "Ampliación de memoria RAM.",
                        "start_char": 0,
                        "end_char": 28,
                    },
                ]
                encoder = SemanticFakeEncoder()
                embeddings = rag.encode_texts(
                    [chunk["text"] for chunk in chunks],
                    "mini_lm",
                    query_mode=False,
                    encoder=encoder,
                )
                index = rag.build_faiss_index(embeddings)
                rag.save_index_artifacts(
                    "mini_lm",
                    index,
                    chunks,
                    {"label": "MiniLM", "chunk_count": len(chunks)},
                )

                results = rag.search_index(
                    "¿Cómo reseteo el router?",
                    model_alias="mini_lm",
                    top_k=2,
                    encoder=encoder,
                )

                self.assertEqual(results[0]["source"], "red.txt")
                self.assertGreater(results[0]["score"], results[1]["score"])
            finally:
                rag.INDEX_DIR = original_index_dir
                rag.load_index_bundle.cache_clear()


class CliAppTests(unittest.TestCase):
    def test_execute_query_without_indexes_shows_hint(self):
        with patch.object(app_faiss, "available_models", return_value=[]):
            payload = app_faiss.execute_query(
                question="¿Cómo reseteo el router?",
                selected_model="mini_lm",
                top_k=3,
                compare_enabled=False,
                use_llm=False,
            )

        self.assertFalse(payload["index_ready"])
        self.assertIn("python build_index.py --all-models", payload["llm_status"]["message"])

    def test_execute_query_with_results_and_comparison(self):
        built_models = [
            {
                "alias": "mini_lm",
                "label": "MiniLM multilingüe",
                "model_name": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            },
            {
                "alias": "e5_small",
                "label": "E5 multilingüe small",
                "model_name": "intfloat/multilingual-e5-small",
            },
        ]
        fake_results = [
            {
                "rank": 1,
                "source": "red.txt",
                "chunk_id": "red-001",
                "text": "Procedimiento de reinicio del router.",
                "score": 0.9911,
                "similarity_percent": 99.11,
                "start_char": 0,
                "end_char": 40,
            }
        ]

        def search_side_effect(question, model_alias, top_k, encoder=None):
            score = 0.9911 if model_alias == "mini_lm" else 0.9750
            result = dict(fake_results[0])
            result["score"] = score
            result["similarity_percent"] = round(score * 100, 2)
            return [result]

        with (
            patch.object(app_faiss, "available_models", return_value=built_models),
            patch.object(app_faiss.rag, "search_index", side_effect=search_side_effect),
            patch.object(app_faiss.rag, "build_prompt", return_value="Prompt de prueba"),
        ):
            payload = app_faiss.execute_query(
                question="¿Cómo reseteo el router?",
                selected_model="mini_lm",
                top_k=3,
                compare_enabled=True,
                use_llm=False,
            )

        self.assertEqual(payload["selected_model"], "mini_lm")
        self.assertEqual(payload["retrieved_chunks"][0]["source"], "red.txt")
        self.assertEqual(len(payload["comparison_results"]), 2)
        self.assertIn("--no-llm", payload["llm_status"]["message"])

    def test_format_output_contains_chunks_and_comparison(self):
        payload = {
            "question": "¿Cómo reseteo el router?",
            "selected_model": "mini_lm",
            "top_k": 3,
            "built_models": [
                {"alias": "mini_lm", "label": "MiniLM multilingüe"},
                {"alias": "e5_small", "label": "E5 multilingüe small"},
            ],
            "lm_studio_base_url": "http://127.0.0.1:1234/v1",
            "lm_studio_model": "local-model",
            "llm_status": {"state": "info", "message": "Generación desactivada con `--no-llm`."},
            "answer": None,
            "retrieved_chunks": [
                {
                    "rank": 1,
                    "source": "red.txt",
                    "chunk_id": "red-001",
                    "text": "Procedimiento de reinicio del router.",
                    "score": 0.9911,
                    "similarity_percent": 99.11,
                    "start_char": 0,
                    "end_char": 40,
                }
            ],
            "comparison_results": [
                {
                    "alias": "mini_lm",
                    "label": "MiniLM multilingüe",
                    "model_name": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                    "is_selected": True,
                    "results": [
                        {
                            "rank": 1,
                            "source": "red.txt",
                            "chunk_id": "red-001",
                            "score": 0.9911,
                            "similarity_percent": 99.11,
                        }
                    ],
                }
            ],
            "comparison_observation": "MiniLM recupera bien la fuente principal.",
            "prompt_preview": "Prompt de prueba",
        }

        output = app_faiss.format_output(payload, show_prompt=True)

        self.assertIn("RAG semántico con FAISS | Terminal", output)
        self.assertIn("[Chunks recuperados]", output)
        self.assertIn("[Comparativa de modelos]", output)
        self.assertIn("[Prompt]", output)

    def test_list_models_prints_built_models(self):
        built_models = [
            {
                "alias": "mini_lm",
                "label": "MiniLM multilingüe",
                "model_name": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            }
        ]
        stream = io.StringIO()
        with patch.object(app_faiss, "available_models", return_value=built_models):
            with redirect_stdout(stream):
                exit_code = app_faiss.main(["--list-models"])

        output = stream.getvalue()
        self.assertEqual(exit_code, 0)
        self.assertIn("mini_lm", output)
        self.assertIn("MiniLM multilingüe", output)


if __name__ == "__main__":
    unittest.main()
