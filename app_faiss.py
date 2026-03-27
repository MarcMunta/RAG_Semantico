from __future__ import annotations

import argparse
import os
import sys
import textwrap
from typing import Any, Sequence

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import rag_faiss_utils as rag

LM_STUDIO_BASE_URL = os.getenv("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234/v1")
LM_STUDIO_MODEL = os.getenv("LM_STUDIO_MODEL", "local-model")
LM_STUDIO_API_KEY = os.getenv("LM_STUDIO_API_KEY", "lm-studio")
LM_STUDIO_TIMEOUT = float(os.getenv("LM_STUDIO_TIMEOUT", "12"))
TERMINAL_WIDTH = 108


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Consulta un RAG semántico con FAISS desde terminal."
    )
    parser.add_argument(
        "--question",
        "-q",
        help="Pregunta que se quiere lanzar contra el sistema.",
    )
    parser.add_argument(
        "--model",
        choices=sorted(rag.MODEL_SPECS.keys()),
        help="Alias del modelo de embeddings principal.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=rag.DEFAULT_TOP_K,
        help=f"Número de chunks a recuperar (default: {rag.DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compara todos los modelos indexados con la misma pregunta.",
    )
    parser.add_argument(
        "--show-prompt",
        action="store_true",
        help="Muestra el prompt completo que se enviaría al LLM.",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Desactiva la llamada a LM Studio y muestra solo la recuperación.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Fuerza el modo interactivo aunque no se haya dado una pregunta por CLI.",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Lista los modelos indexados y termina.",
    )
    return parser.parse_args(argv)


def available_models() -> list[dict]:
    return rag.get_built_models()


def resolve_selected_model(requested_model: str | None, built_models: Sequence[dict]) -> str:
    if not built_models:
        return requested_model or ""
    available_aliases = {item["alias"] for item in built_models}
    if requested_model and requested_model in available_aliases:
        return requested_model
    return built_models[0]["alias"]


def generate_answer(prompt: str) -> tuple[str | None, dict[str, str]]:
    from openai import OpenAI

    client = OpenAI(
        base_url=LM_STUDIO_BASE_URL,
        api_key=LM_STUDIO_API_KEY,
        timeout=LM_STUDIO_TIMEOUT,
    )
    try:
        response = client.chat.completions.create(
            model=LM_STUDIO_MODEL,
            temperature=0.2,
            messages=[
                {
                    "role": "system",
                    "content": "Eres un asistente docente. Responde solo con base en el contexto recibido.",
                },
                {"role": "user", "content": prompt},
            ],
        )
    except Exception as exc:  # pragma: no cover - depende de LM Studio local
        return None, {
            "state": "warning",
            "message": (
                "No se ha podido contactar con LM Studio. "
                f"La recuperación sí funciona, pero la generación final no está disponible. Error: {exc}"
            ),
        }

    content = response.choices[0].message.content if response.choices else ""
    return content or "", {
        "state": "ok",
        "message": f"Respuesta generada correctamente con LM Studio (`{LM_STUDIO_MODEL}`).",
    }


def build_comparison_payload(question: str, top_k: int, selected_model: str, compare_enabled: bool) -> tuple[list[dict], str]:
    if not compare_enabled:
        return [], ""

    comparison_results: list[dict[str, Any]] = []
    for model_info in available_models():
        model_alias = model_info["alias"]
        results = rag.search_index(question, model_alias=model_alias, top_k=top_k)
        comparison_results.append(
            {
                "alias": model_alias,
                "label": model_info["label"],
                "model_name": model_info["model_name"],
                "is_selected": model_alias == selected_model,
                "results": results,
            }
        )
    return comparison_results, rag.summarise_comparison(comparison_results)


def execute_query(
    *,
    question: str,
    selected_model: str | None,
    top_k: int,
    compare_enabled: bool,
    use_llm: bool,
) -> dict[str, Any]:
    built_models = available_models()
    resolved_model = resolve_selected_model(selected_model, built_models)
    top_k = rag.clamp_top_k(top_k)

    payload: dict[str, Any] = {
        "answer": None,
        "question": question.strip(),
        "top_k": top_k,
        "selected_model": resolved_model,
        "retrieved_chunks": [],
        "comparison_results": [],
        "comparison_observation": "",
        "llm_status": {
            "state": "info",
            "message": "La aplicación de terminal está lista para consultar el RAG.",
        },
        "prompt_preview": "",
        "built_models": built_models,
        "compare_enabled": compare_enabled,
        "index_ready": bool(built_models),
        "suggested_command": "python build_index.py --all-models",
        "lm_studio_base_url": LM_STUDIO_BASE_URL,
        "lm_studio_model": LM_STUDIO_MODEL,
    }

    if not built_models:
        payload["llm_status"] = {
            "state": "warning",
            "message": "Todavía no existe ningún índice. Ejecuta `python build_index.py --all-models`.",
        }
        return payload

    if not payload["question"]:
        payload["llm_status"] = {
            "state": "warning",
            "message": "Escribe una pregunta antes de consultar el sistema.",
        }
        return payload

    try:
        payload["retrieved_chunks"] = rag.search_index(
            payload["question"],
            model_alias=resolved_model,
            top_k=top_k,
        )
    except FileNotFoundError as exc:
        payload["llm_status"] = {"state": "warning", "message": str(exc)}
        return payload

    payload["prompt_preview"] = rag.build_prompt(payload["question"], payload["retrieved_chunks"])

    if use_llm:
        answer, llm_status = generate_answer(payload["prompt_preview"])
        payload["answer"] = answer
        payload["llm_status"] = llm_status
    else:
        payload["llm_status"] = {
            "state": "info",
            "message": "Generación desactivada con `--no-llm`. Se muestra solo la recuperación semántica.",
        }

    comparison_results, observation = build_comparison_payload(
        question=payload["question"],
        top_k=top_k,
        selected_model=resolved_model,
        compare_enabled=compare_enabled,
    )
    payload["comparison_results"] = comparison_results
    payload["comparison_observation"] = observation
    return payload


def wrap_block(text: str, *, indent: int = 2, width: int = TERMINAL_WIDTH) -> str:
    block_indent = " " * indent
    lines = []
    for raw_line in text.splitlines():
        if not raw_line.strip():
            lines.append("")
            continue
        lines.append(
            textwrap.fill(
                raw_line,
                width=width,
                initial_indent=block_indent,
                subsequent_indent=block_indent,
                replace_whitespace=False,
            )
        )
    return "\n".join(lines)


def format_chunk(chunk: dict) -> str:
    header = (
        f"[#{chunk['rank']}] {chunk['source']} | {chunk['chunk_id']} | "
        f"score={chunk['score']:.4f} | similitud={chunk['similarity_percent']:.2f}% | "
        f"chars={chunk['start_char']}-{chunk['end_char']}"
    )
    return f"{header}\n{wrap_block(chunk['text'])}"


def format_comparison(comparison_results: Sequence[dict]) -> str:
    blocks: list[str] = []
    for model in comparison_results:
        title = f"- {model['label']} ({model['alias']})"
        if model["is_selected"]:
            title += " [modelo principal]"
        lines = [title, f"  {model['model_name']}"]
        for chunk in model["results"]:
            lines.append(
                f"  #{chunk['rank']} {chunk['source']} | {chunk['chunk_id']} | "
                f"score={chunk['score']:.4f} | similitud={chunk['similarity_percent']:.2f}%"
            )
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def format_output(payload: dict[str, Any], *, show_prompt: bool = False) -> str:
    built_model_labels = ", ".join(f"{item['label']} ({item['alias']})" for item in payload["built_models"]) or "ninguno"
    sections = [
        "=" * TERMINAL_WIDTH,
        "RAG semántico con FAISS | Terminal",
        "=" * TERMINAL_WIDTH,
        f"Pregunta          : {payload['question'] or '(sin pregunta)'}",
        f"Modelo principal  : {payload['selected_model'] or '(sin índice)'}",
        f"Top-k             : {payload['top_k']}",
        f"Modelos indexados : {built_model_labels}",
        f"LM Studio URL     : {payload['lm_studio_base_url']}",
        f"LM Studio model   : {payload['lm_studio_model']}",
        f"Estado LLM        : [{payload['llm_status']['state']}] {payload['llm_status']['message']}",
        "",
        "[Respuesta final]",
    ]

    if payload["answer"]:
        sections.append(wrap_block(payload["answer"], indent=2))
    else:
        sections.append("  No hay respuesta generativa disponible.")

    sections.extend(["", "[Chunks recuperados]"])
    if payload["retrieved_chunks"]:
        sections.append("\n\n".join(format_chunk(chunk) for chunk in payload["retrieved_chunks"]))
    else:
        sections.append("  No se han recuperado fragmentos.")

    if payload["comparison_results"]:
        sections.extend(
            [
                "",
                "[Comparativa de modelos]",
                format_comparison(payload["comparison_results"]),
                "",
                f"Observación: {payload['comparison_observation']}",
            ]
        )

    if show_prompt:
        sections.extend(["", "[Prompt]", payload["prompt_preview"] or "  No se ha generado prompt."])

    return "\n".join(sections).rstrip() + "\n"


def print_model_list() -> int:
    built_models = available_models()
    if not built_models:
        print("No hay índices construidos todavía. Ejecuta `python build_index.py --all-models`.")
        return 1

    print("Modelos indexados:")
    for item in built_models:
        print(f"  - {item['alias']}: {item['label']} -> {item['model_name']}")
    return 0


def interactive_loop(args: argparse.Namespace) -> int:
    built_models = available_models()
    if not built_models:
        print("No hay índices disponibles. Ejecuta `python build_index.py --all-models` antes de entrar en modo interactivo.")
        return 1

    selected_model = resolve_selected_model(args.model, built_models)
    print("=" * TERMINAL_WIDTH)
    print("RAG semántico con FAISS | modo interactivo")
    print("=" * TERMINAL_WIDTH)
    print("Modelos disponibles:")
    for model in built_models:
        marker = " <- activo" if model["alias"] == selected_model else ""
        print(f"  - {model['alias']}: {model['label']}{marker}")
    print(f"Top-k actual: {rag.clamp_top_k(args.top_k)}")
    print("Escribe una pregunta y pulsa Enter. Escribe `salir` para terminar.")
    print()

    while True:
        try:
            question = input("Pregunta> ").strip()
        except EOFError:
            print()
            break

        if not question or question.lower() in {"salir", "exit", "quit"}:
            break

        payload = execute_query(
            question=question,
            selected_model=selected_model,
            top_k=args.top_k,
            compare_enabled=args.compare,
            use_llm=not args.no_llm,
        )
        print()
        print(format_output(payload, show_prompt=args.show_prompt))

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    if args.list_models:
        return print_model_list()

    if args.interactive or not args.question:
        return interactive_loop(args)

    payload = execute_query(
        question=args.question,
        selected_model=args.model,
        top_k=args.top_k,
        compare_enabled=args.compare,
        use_llm=not args.no_llm,
    )
    sys.stdout.write(format_output(payload, show_prompt=args.show_prompt))
    return 0 if payload["index_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
