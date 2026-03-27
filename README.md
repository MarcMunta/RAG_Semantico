# RAG semántico con FAISS, terminal y LM Studio

Este proyecto implementa el salto desde un RAG básico por palabras a un RAG semántico real. La idea central es sencilla:

> El modelo no busca documentos.  
> El sistema sí.

Y la calidad de esa búsqueda condiciona gran parte de la calidad de la respuesta final.

La entrega está planteada para clase y, siguiendo el requisito final, toda la interacción principal se hace **por terminal**. No hay formulario web ni interfaz Flask: el punto de entrada es un cliente CLI que consulta el índice, muestra los chunks recuperados, enseña sus similitudes y, si LM Studio está disponible, genera la respuesta final.

Además del código, este `README` incluye:

- explicación conceptual del cambio de RAG léxico a RAG semántico;
- arquitectura del sistema;
- comandos de uso;
- pruebas ejecutadas;
- resultados observables;
- y capturas reales de comprobación generadas desde la salida de consola.

## 1. Del RAG por palabras al RAG semántico

En un RAG básico por palabras, la recuperación depende de coincidencias literales. Ese enfoque es didácticamente útil, pero se rompe con facilidad cuando:

- el usuario usa sinónimos;
- reformula la misma idea con otras palabras;
- el documento correcto no comparte el mismo vocabulario exacto;
- o hay ruido documental con términos solapados.

Ejemplo típico:

- pregunta del usuario: `¿Cómo reseteo el router?`
- documento relevante: `Procedimiento de reinicio del router`

Si el recuperador depende demasiado de las palabras exactas, puede fallar aunque el documento correcto esté delante.

La conclusión técnica es clara:

> coincidencia léxica no equivale a similitud de significado.

Por eso esta práctica cambia el criterio de recuperación. Ya no preguntamos:

- `¿Qué documentos contienen estas palabras?`

sino:

- `¿Qué fragmentos expresan algo parecido a esta consulta?`

## 2. Qué cambia con embeddings

Un embedding es una representación numérica de un texto. No codifica solo tokens aislados, sino una aproximación de su significado.

Gracias a eso:

- dos textos distintos pueden quedar cerca si hablan de lo mismo;
- dos textos con palabras parecidas pueden quedar lejos si en realidad tratan temas diferentes.

En este proyecto:

- los documentos se trocean en chunks;
- cada chunk se convierte en vector;
- la pregunta del usuario también se convierte en vector;
- y FAISS busca los vecinos más cercanos.

## 3. Qué aporta FAISS

FAISS es una librería de búsqueda vectorial. No responde preguntas ni genera lenguaje natural. Su trabajo es recuperar rápido los vectores más cercanos a la consulta.

En esta práctica FAISS mejora:

- la eficiencia;
- la velocidad;
- la reutilización del índice;
- y la escalabilidad del sistema.

La separación de responsabilidades es importante:

- **FAISS** recupera.
- **El LLM** redacta.
- **El backend** coordina.

## 4. Arquitectura conceptual

![Diagrama de arquitectura](assets/architecture.svg)

Flujo general:

1. documentos fuente;
2. chunking;
3. embeddings;
4. índice FAISS;
5. embedding de la consulta;
6. recuperación `top-k`;
7. construcción de prompt;
8. LM Studio opcional para la respuesta final.

## 5. Fase offline y fase online

### 5.1 Fase offline

Antes de consultar nada, el sistema:

1. carga documentos;
2. los divide en chunks;
3. genera embeddings;
4. crea un índice FAISS por modelo;
5. guarda índice y metadatos en disco.

### 5.2 Fase online

Cuando llega una pregunta:

1. se vectoriza la consulta;
2. se buscan los vecinos más cercanos;
3. se recuperan los `top-k` chunks;
4. se construye el prompt;
5. opcionalmente se llama al LLM local;
6. se imprime la salida completa por terminal.

## 6. El papel del chunking

En este proyecto el chunking es por párrafos y usa por defecto:

- `chunk_size = 450`
- `chunk_overlap = 80`

Esto no es un detalle menor.

Si el chunk es demasiado pequeño:

- se pierde contexto;
- se rompen ideas;
- el LLM recibe evidencia fragmentada.

Si es demasiado grande:

- entra ruido;
- baja la precisión;
- se desperdicia ventana de contexto.

En RAG, el chunking es parte del diseño de inteligencia del sistema.

## 7. Estructura del proyecto

```text
RAG_Semantico/
├── app_faiss.py
├── build_index.py
├── rag_faiss_utils.py
├── generate_demo_assets.py
├── README.md
├── requirements.txt
├── documentos/
│   ├── hardware.txt
│   ├── red.txt
│   └── servidores.txt
├── index/
│   ├── manifest.json
│   ├── e5_small/
│   │   ├── faiss.index
│   │   ├── chunks.json
│   │   └── meta.json
│   └── mini_lm/
│       ├── faiss.index
│       ├── chunks.json
│       └── meta.json
├── tests/
│   └── test_rag_faiss.py
├── assets/
│   ├── architecture.svg
│   ├── build_index_output.png
│   ├── tests_output.png
│   ├── cli_literal_query.png
│   ├── cli_compare_query.png
│   ├── cli_topk_query.png
│   └── benchmark_summary.png
└── rag/
    └── ...
```

La carpeta [`rag/`](rag) se conserva como referencia del enfoque anterior, más cercano al RAG por palabras.

## 8. Responsabilidad de cada archivo

### `build_index.py`

Construye el índice semántico offline. Se encarga de:

- leer documentos;
- trocearlos;
- generar embeddings;
- construir FAISS;
- guardar índices y manifiesto.

### `rag_faiss_utils.py`

Contiene la lógica reutilizable del sistema:

- carga documental;
- chunking;
- embeddings;
- guardado y carga del índice;
- recuperación `top-k`;
- prompt builder;
- y funciones auxiliares de similitud y comparación.

### `app_faiss.py`

Es el cliente **de terminal** del proyecto. Permite:

- lanzar una pregunta puntual;
- trabajar en modo interactivo;
- elegir modelo;
- cambiar `top-k`;
- comparar modelos;
- mostrar chunks y similitudes;
- y activar o desactivar la llamada al LLM con `--no-llm`.

### `generate_demo_assets.py`

Ejecuta comandos reales y convierte sus salidas en capturas PNG para la entrega. Genera:

- build de índices;
- salida de tests;
- consultas CLI;
- y resumen automático de benchmark.

### `tests/test_rag_faiss.py`

Pruebas unitarias y funcionales sobre:

- chunking;
- prompt builder;
- persistencia del índice;
- consulta CLI;
- formateo de salida;
- y listado de modelos.

## 9. Modelos de embeddings comparados

Se comparan dos modelos reales:

1. `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
2. `intfloat/multilingual-e5-small`

Para E5 se aplican los prefijos recomendados:

- documentos: `passage: `
- consultas: `query: `

Los embeddings se normalizan y el índice usa `FAISS IndexFlatIP`, de modo que el score devuelto se interpreta como similitud coseno.

## 10. Instalación

En PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Dependencias principales:

- `faiss-cpu`
- `sentence-transformers`
- `numpy`
- `openai`
- `Pillow`

Si la consola de Windows mostrase mal las tildes, conviene usar:

```powershell
chcp 65001
```

## 11. Construcción del índice

Construcción completa:

```powershell
python build_index.py --all-models
```

Construcción de un único modelo:

```powershell
python build_index.py --model mini_lm --chunk-size 450 --chunk-overlap 80
python build_index.py --model e5_small --chunk-size 450 --chunk-overlap 80
```

Salida real del proceso de indexación:

![Salida real de build_index.py](assets/build_index_output.png)

## 12. Uso por terminal

### 12.1 Consultar una pregunta puntual

```powershell
python app_faiss.py --question "¿Cómo reseteo el router?" --model mini_lm --top-k 3 --no-llm
```

### 12.2 Comparar modelos en una misma consulta

```powershell
python app_faiss.py --question "¿Qué hago si el router se queda bloqueado y necesito reiniciarlo?" --model e5_small --top-k 3 --compare --no-llm
```

### 12.3 Analizar el efecto de `top-k`

```powershell
python app_faiss.py --question "¿Qué hago si el router se queda bloqueado y necesito reiniciarlo?" --model e5_small --top-k 5 --compare --no-llm
```

### 12.4 Ver modelos construidos

```powershell
python app_faiss.py --list-models
```

### 12.5 Modo interactivo

```powershell
python app_faiss.py --interactive --model e5_small --top-k 3 --compare --no-llm
```

### 12.6 Activar LM Studio

Por defecto la app usa:

```powershell
$env:LM_STUDIO_BASE_URL="http://127.0.0.1:1234/v1"
$env:LM_STUDIO_MODEL="local-model"
$env:LM_STUDIO_API_KEY="lm-studio"
$env:LM_STUDIO_TIMEOUT="12"
```

Si LM Studio no está levantado, la app no se rompe: sigue mostrando los chunks recuperados y deja claro que la parte generativa no está disponible.

## 13. Prompt usado

El prompt que se construye para el LLM es este:

```text
Responde usando solo la información del contexto. Si el contexto no basta, dilo explícitamente.

Contexto:
{fragmentos_recuperados}

Pregunta:
{pregunta_usuario}

Respuesta:
```

La idea didáctica es que el LLM no responda desde conocimiento general, sino desde evidencia recuperada.

## 14. Capturas reales de comprobación

### 14.1 Consulta literal

Caso: `¿Cómo reseteo el router?`

![Consulta CLI literal](assets/cli_literal_query.png)

### 14.2 Consulta con comparación de modelos

Caso: `¿Qué hago si el router se queda bloqueado y necesito reiniciarlo?` con `top-k=3`

![Consulta CLI con comparación](assets/cli_compare_query.png)

### 14.3 Consulta con sinónimos y top-k 5

Mismo caso anterior, aumentando `top-k` para observar la entrada de ruido.

![Consulta CLI con top-k 5](assets/cli_topk_query.png)

### 14.4 Salida real de pruebas

![Salida real de unittest](assets/tests_output.png)

### 14.5 Resumen automático de benchmark

![Resumen automático de benchmark](assets/benchmark_summary.png)

## 15. Pruebas ejecutadas

Comandos usados:

```powershell
python -m py_compile rag_faiss_utils.py build_index.py app_faiss.py generate_demo_assets.py
python -m unittest tests.test_rag_faiss -v
python build_index.py --all-models
python generate_demo_assets.py
```

Los tests cubren:

- chunking con overlap;
- construcción de prompt;
- persistencia del índice;
- búsqueda top-k;
- consulta CLI sin índices;
- consulta CLI con comparación;
- y salida formateada en terminal.

## 16. Resultados observables

Resumen real de casos medidos sobre la colección de ejemplo:

| Caso | Pregunta | Modelo | Top-1 recuperado | Score top-1 | Lectura rápida |
|------|----------|--------|------------------|-------------|----------------|
| `literal_router` | `¿Cómo reseteo el router?` | MiniLM | `red.txt / red-002-003` | `0.7205` | Recupera el chunk correcto. |
| `literal_router` | `¿Cómo reseteo el router?` | E5 small | `red.txt / red-002-003` | `0.9007` | Recupera el mismo chunk con score más alto. |
| `sinonimos_router` | `¿Qué hago si el router se queda bloqueado y necesito reiniciarlo?` | MiniLM | `red.txt / red-002-003` | `0.7171` | Mantiene la fuente correcta aunque cambie la formulación. |
| `sinonimos_router` | `¿Qué hago si el router se queda bloqueado y necesito reiniciarlo?` | E5 small | `red.txt / red-004-005` | `0.8842` | Sigue recuperando `red.txt` y puntúa más alto. |
| `hardware_ram` | `¿Cómo amplío la RAM del equipo?` | MiniLM | `hardware.txt / hardware-001-002` | `0.7379` | Recuperación correcta sobre hardware. |
| `hardware_ram` | `¿Cómo amplío la RAM del equipo?` | E5 small | `hardware.txt / hardware-001-002` | `0.9067` | Recuperación correcta con mayor score. |

## 17. Qué se observa al cambiar `top-k`

Con la consulta de sinónimos:

- `top-1` devuelve el fragmento más fuerte, pero puede dejar fuera matices útiles.
- `top-3` mantiene solo chunks de `red.txt`, así que añade contexto sin meter demasiado ruido.
- `top-5` introduce ruido en ambos modelos: aparece `hardware.txt` porque comparte vocabulario de reinicio, restablecimiento y soporte técnico.

Esto es exactamente lo que se quería enseñar en la práctica:

> aumentar `top-k` no siempre mejora la respuesta; a veces contamina el contexto.

## 18. Comparación entre los dos modelos

Con esta colección concreta se aprecia una tendencia clara:

- los dos modelos recuperan la fuente correcta en los casos relevantes;
- `E5 multilingüe small` ofrece scores más altos y más compactos;
- `MiniLM` sigue funcionando bien, pero separa más los resultados;
- cuando `top-k` sube, ambos pueden dejar entrar ruido.

Conclusión prudente:

> en esta práctica E5 parece más robusto ante reformulaciones, pero el mejor modelo de embeddings siempre depende del dominio, del chunking y del tipo de consulta.

## 19. Comparación con el RAG por palabras

| Aspecto | RAG por palabras | RAG con FAISS |
|---------|------------------|---------------|
| Tipo de búsqueda | Léxica | Semántica |
| Tolera sinónimos | No | Sí, mejor |
| Robustez | Baja | Media / Alta |
| Complejidad | Baja | Media |
| Escalabilidad | Limitada | Alta |
| Valor didáctico inicial | Muy alto | Alto |

FAISS no hace más inteligente al LLM. Lo que mejora es la selección del contexto.

## 20. Problemas frecuentes

Cuando un RAG falla, el problema no siempre es del LLM. En esta práctica los fallos más probables son:

- no haber generado el índice antes de consultar;
- rutas incorrectas a documentos o al directorio `index/`;
- chunking mal ajustado;
- embedding model poco adecuado;
- `top-k` demasiado alto y, por tanto, demasiado ruido;
- LM Studio apagado o mal configurado.

También se observa una nota menor en este entorno:

- `faiss` emite avisos de SWIG al correr tests con Python 3.14, pero no impide que las pruebas pasen ni afecta al comportamiento del proyecto.

## 21. Reto final cubierto

La práctica pedía entregar un sistema que:

- devuelva los chunks usados junto con la respuesta;
- muestre distancias o similitudes;
- permita elegir `top-k`;
- compare dos modelos de embeddings.

Todo eso queda implementado en la versión de terminal.

## 22. Reflexión final

El salto a FAISS no consiste en "usar una librería nueva". Consiste en cambiar el lugar donde está parte de la inteligencia del sistema.

En un RAG semántico la calidad final depende de varias piezas coordinadas:

- chunking;
- embeddings;
- índice vectorial;
- recuperación `top-k`;
- prompt final;
- y, solo al final, el LLM.

Por eso, ante las preguntas del bloque, la respuesta más útil sería esta:

- un gran modelo con mala recuperación puede responder mal;
- un modelo más modesto con buena recuperación puede comportarse muy bien;
- y cuando el sistema falla, muchas veces conviene evaluar primero el recuperador antes que el LLM.

Ese es el cambio real entre un RAG por palabras y un RAG semántico.
