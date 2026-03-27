from flask import Flask, request, jsonify
import requests
from rag_utils import cargar_documentos, recuperar_contexto

# =========================
# CONFIGURACIÓN LM STUDIO
# =========================

LM_STUDIO_URL = "http://localhost:1234/v1/chat/completions"

HEADERS = {
    "Content-Type": "application/json"
}

# =========================
# CARGAR DOCUMENTOS
# =========================

documentos = cargar_documentos()

# =========================
# CREAR APP
# =========================

app = Flask(__name__)

DEBUG_MODE = True  # Cambiar a False en producción


# =========================
# FUNCIÓN PARA LLAMAR A LM STUDIO
# =========================

def llamar_modelo(prompt, temperature=0.3):
    data = {
        "model": "local-model",
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": temperature,
        "max_tokens": 400
    }

    response = requests.post(
        LM_STUDIO_URL,
        headers=HEADERS,
        json=data
    )

    return response.json()["choices"][0]["message"]["content"]


# =========================
# ENDPOINT PRINCIPAL
# =========================

@app.route("/chat", methods=["POST"])
def chat():

    data = request.json
    user_input = data.get("message", "").strip()

    if not user_input:
        return jsonify({"response": "Escribe un mensaje válido."})

    # =========================
    # RESPUESTA SIN RAG
    # =========================

    prompt_simple = f"""
    Eres un técnico de soporte informático.
    Responde de forma clara.

    Pregunta:
    {user_input}
    """

    respuesta_simple = llamar_modelo(prompt_simple)

    # =========================
    # RESPUESTA CON RAG
    # =========================

    contexto, docs_usados = recuperar_contexto(user_input, documentos)

    prompt_rag = f"""
    Usa SOLO la siguiente información para responder.

    CONTEXTO:
    {contexto}

    Pregunta:
    {user_input}
    """

    respuesta_rag = llamar_modelo(prompt_rag)

    # =========================
    # DEBUG
    # =========================

    resultado = {
        "respuesta_sin_rag": respuesta_simple,
        "respuesta_con_rag": respuesta_rag,
        "documentos_usados": docs_usados
    }

    if DEBUG_MODE:
        resultado["prompt_rag"] = prompt_rag

    return jsonify(resultado)


# =========================
# MAIN
# =========================

if __name__ == "__main__":
    app.run(debug=True)