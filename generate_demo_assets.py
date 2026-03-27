from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import rag_faiss_utils as rag

PROJECT_ROOT = Path(__file__).resolve().parent
ASSETS_DIR = PROJECT_ROOT / "assets"
QUERIES = {
    "literal_router": "¿Cómo reseteo el router?",
    "sinonimos_router": "¿Qué hago si el router se queda bloqueado y necesito reiniciarlo?",
    "hardware_ram": "¿Cómo amplío la RAM del equipo?",
}


def pick_font(size: int):
    candidates = [
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/Consolas.ttf",
        "C:/Windows/Fonts/cour.ttf",
    ]
    for path in candidates:
        font_path = Path(path)
        if font_path.exists():
            return ImageFont.truetype(str(font_path), size=size)
    return ImageFont.load_default()


def render_text_image(title: str, body: str, output_path: Path, width: int = 1480) -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    title_font = pick_font(28)
    body_font = pick_font(18)
    line_height = 28

    wrapped_lines = []
    for raw_line in body.splitlines():
        if not raw_line:
            wrapped_lines.append("")
            continue
        wrapped_lines.extend(textwrap.wrap(raw_line, width=112, replace_whitespace=False) or [""])

    height = 140 + (len(wrapped_lines) * line_height)
    image = Image.new("RGB", (width, height), "#101826")
    draw = ImageDraw.Draw(image)

    draw.rounded_rectangle((28, 24, width - 28, height - 24), radius=24, fill="#0f172a", outline="#334155", width=2)
    draw.text((56, 52), title, font=title_font, fill="#f8fafc")

    y = 104
    for line in wrapped_lines:
        draw.text((56, y), line, font=body_font, fill="#cbd5e1")
        y += line_height

    image.save(output_path)


def run_command(command: list[str]) -> str:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    process = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=True,
    )
    combined = process.stdout.strip()
    stderr_lines = [
        line
        for line in process.stderr.splitlines()
        if "You are sending unauthenticated requests to the HF Hub" not in line
    ]
    stderr = "\n".join(stderr_lines).strip()
    if stderr:
        combined = f"{combined}\n\n[stderr]\n{stderr}".strip()
    return combined


def save_command_capture(stem: str, title: str, command: list[str]) -> str:
    output = run_command(command)
    text_path = ASSETS_DIR / f"{stem}.txt"
    png_path = ASSETS_DIR / f"{stem}.png"
    text_path.write_text(output + "\n", encoding="utf-8")
    render_text_image(title, output, png_path)
    return output


def run_retrieval_benchmark() -> dict:
    benchmark: dict[str, dict] = {}
    for key, question in QUERIES.items():
        benchmark[key] = {"question": question, "models": {}}
        for alias in rag.MODEL_SPECS:
            results = rag.search_index(question, alias, top_k=5)
            benchmark[key]["models"][alias] = {
                "label": rag.get_model_spec(alias).label,
                "results": results,
            }
    return benchmark


def benchmark_to_markdown(benchmark: dict) -> str:
    lines = [
        "# Resumen de pruebas",
        "",
        "| Caso | Modelo | Top-1 | Score | Top-3 fuentes |",
        "|------|--------|-------|-------|----------------|",
    ]
    for case_key, payload in benchmark.items():
        for model_payload in payload["models"].values():
            results = model_payload["results"]
            top_one = results[0] if results else {"source": "-", "score": 0.0}
            top_three = ", ".join(item["source"] for item in results[:3]) if results else "-"
            lines.append(
                f"| {case_key} | {model_payload['label']} | {top_one['source']} | {top_one['score']:.4f} | {top_three} |"
            )
    return "\n".join(lines)


def benchmark_to_text(benchmark: dict) -> str:
    blocks = []
    for case_key, payload in benchmark.items():
        blocks.append(f"[{case_key}] {payload['question']}")
        for model_payload in payload["models"].values():
            blocks.append(f"  - {model_payload['label']}:")
            for result in model_payload["results"][:3]:
                blocks.append(
                    f"      #{result['rank']} {result['source']} | score={result['score']:.4f} | chunk={result['chunk_id']}"
                )
        blocks.append("")
    return "\n".join(blocks).strip()


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    save_command_capture(
        "build_index_output",
        "Salida real de build_index.py",
        [sys.executable, "build_index.py", "--all-models"],
    )
    save_command_capture(
        "tests_output",
        "Salida real de unittest",
        [sys.executable, "-m", "unittest", "tests.test_rag_faiss", "-v"],
    )
    save_command_capture(
        "cli_literal_query",
        "Consulta CLI | caso literal",
        [
            sys.executable,
            "app_faiss.py",
            "--question",
            QUERIES["literal_router"],
            "--model",
            "mini_lm",
            "--top-k",
            "3",
            "--no-llm",
        ],
    )
    save_command_capture(
        "cli_compare_query",
        "Consulta CLI | comparación de modelos",
        [
            sys.executable,
            "app_faiss.py",
            "--question",
            QUERIES["sinonimos_router"],
            "--model",
            "e5_small",
            "--top-k",
            "3",
            "--compare",
            "--no-llm",
        ],
    )
    save_command_capture(
        "cli_topk_query",
        "Consulta CLI | sinónimos y top-k 5",
        [
            sys.executable,
            "app_faiss.py",
            "--question",
            QUERIES["sinonimos_router"],
            "--model",
            "e5_small",
            "--top-k",
            "5",
            "--compare",
            "--no-llm",
        ],
    )

    os.environ["HF_HUB_OFFLINE"] = "1"
    benchmark = run_retrieval_benchmark()
    (ASSETS_DIR / "benchmark_results.json").write_text(
        json.dumps(benchmark, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    benchmark_md = benchmark_to_markdown(benchmark)
    (ASSETS_DIR / "benchmark_results.md").write_text(benchmark_md + "\n", encoding="utf-8")
    render_text_image(
        "Resumen automático de consultas",
        benchmark_to_text(benchmark),
        ASSETS_DIR / "benchmark_summary.png",
    )

    print("Assets generados:")
    for file_name in [
        "build_index_output.png",
        "tests_output.png",
        "cli_literal_query.png",
        "cli_compare_query.png",
        "cli_topk_query.png",
        "benchmark_summary.png",
    ]:
        print(f"  - {ASSETS_DIR / file_name}")


if __name__ == "__main__":
    main()
