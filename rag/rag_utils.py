import os

# =========================
# CARGA DE DOCUMENTOS
# =========================

def cargar_documentos(ruta="documentos"):
    documentos = []


    

    for archivo in os.listdir(ruta):
        if archivo.endswith(".txt"):
            with open(os.path.join(ruta, archivo), "r", encoding="utf-8") as f:
                contenido = f.read()
                documentos.append({
                    "nombre": archivo,
                    "contenido": contenido
                })

    return documentos


# =========================
# RECUPERACIÓN CON RANKING
# =========================

def recuperar_contexto(pregunta, documentos, top_k=2):
    palabras = pregunta.lower().split()
    resultados = []

    for doc in documentos:
        texto = doc["contenido"].lower()
        coincidencias = sum(1 for p in palabras if p in texto)

        if coincidencias > 0:
            resultados.append((coincidencias, doc))

    # Ordenar por número de coincidencias
    resultados.sort(key=lambda x: x[0], reverse=True)

    # Seleccionar los mejores
    mejores = resultados[:top_k]

    contexto = "\n\n".join([doc["contenido"] for _, doc in mejores])
    usados = [doc["nombre"] for _, doc in mejores]

    return contexto, usados