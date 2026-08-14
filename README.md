# RAG Medical Assistant

Asistente de preguntas y respuestas para consultas administrativas de un
consultorio médico, construido con Retrieval-Augmented Generation (RAG). El
proyecto muestra un pipeline modular, una base de conocimiento con identidad
estable, evaluación semántica versionada y validaciones reproducibles.

> El asistente responde información administrativa. No realiza diagnósticos ni
> reemplaza la atención de un profesional de la salud.

## Objetivo

Este repositorio presenta, con foco de portfolio, el recorrido completo desde un
prototipo de notebook hasta una aplicación CLI verificable:

- carga y validación de conocimiento estructurado;
- embeddings multilingües y retrieval vectorial con Chroma;
- generación condicionada por contexto con FLAN-T5;
- componentes inyectables y imports diferidos;
- tests deterministas completamente offline;
- smoke tests reales y benchmark semántico en GitHub Actions;
- experimentos documentados, incluidos resultados negativos.

El alcance actual es deliberado: es una aplicación CLI local. No incluye API
HTTP/FastAPI, Docker, persistencia del índice ni despliegue.

## Arquitectura

```text
main.py
  └── src.cli
        └── MedicalRAGChatbot              # fachada y composición concreta
              ├── knowledge_base.py        # CSV, validación y documentos
              └── RAGService               # orquestación
                    ├── ChromaRetriever     # embeddings + búsqueda Top-K
                    └── FlanT5Generator     # prompt + generación

config.py                                  # defaults inmutables
evaluation.py                              # evaluación histórica de embeddings
evaluation_dataset.py                      # dataset semántico versionado
semantic_benchmark.py                      # benchmark estructurado sobre dev
experiments/semantic_reranking/            # harness experimental, no productivo
```

### Responsabilidades

| Módulo | Responsabilidad |
|---|---|
| `src/config.py` | Define `RAGConfig`, una dataclass inmutable con rutas, modelos, colección, `top_k` y parámetros actuales. |
| `src/knowledge_base.py` | Carga y valida el CSV, normaliza aliases y construye documentos, IDs internos y metadata. |
| `src/retrieval.py` | Carga Sentence Transformers y Chroma de forma diferida, aplica prefijos E5, normaliza embeddings y recupera Top-K con distancia coseno. |
| `src/generation.py` | Carga Torch/Transformers de forma diferida, construye el prompt literal, tokeniza, ejecuta FLAN-T5 y decodifica la respuesta. |
| `src/service.py` | Rechaza consultas vacías y coordina retrieval, contexto y generación mediante dependencias inyectables. |
| `src/chatbot.py` | Compone el sistema y conserva `MedicalRAGChatbot` como fachada compatible. |
| `src/cli.py` | Implementa el chat interactivo y permite inyectar entrada, salida y fábrica para tests. |
| `src/evaluation.py` | Compara modelos de embeddings sin cargar el generador y conserva las métricas históricas. |
| `src/evaluation_dataset.py` | Carga y valida los casos semánticos versionados. |
| `src/semantic_benchmark.py` | Ejecuta el benchmark reproducible, calcula rankings, métricas y hash del corpus, y guarda CSV o JSON. |

`import src` no carga Torch, Transformers, Chroma ni Sentence Transformers. Las
integraciones pesadas se importan al construir sus componentes; esto evita
efectos laterales, permite tests offline y facilita reutilizar el servicio desde
otra interfaz en el futuro.

## Flujo de una consulta

1. `main.py` delega en la CLI y usa `DEFAULT_RAG_CONFIG`.
2. `knowledge_base.py` valida las 20 FAQs y conserva su orden.
3. Cada FAQ se transforma exactamente en:

   ```text
   Pregunta frecuente: {question}
   Respuesta: {answer}
   ```

4. Para E5, solo el texto enviado al embedder recibe el prefijo `passage: `.
5. Chroma indexa los 20 documentos con IDs internos `doc_0` a `doc_19` y
   similitud coseno.
6. La consulta recibe el prefijo `query: ` y se convierte en un embedding
   normalizado.
7. Chroma devuelve hasta `top_k` documentos, metadata y distancias.
8. `RAGService` conserva el orden recuperado y forma el contexto.
9. FLAN-T5 tokeniza con truncado y `max_length=512`; genera con
   `max_new_tokens=100`, `do_sample=False` y `num_beams=4` dentro de
   `torch.inference_mode()`.
10. La respuesta se decodifica con `skip_special_tokens=True` y se limpian los
    espacios finales.

## Base de conocimiento e identidad

La fuente productiva está en `data/knowledge_base.csv` y usa este esquema:

```text
faq_id,intent,category,question,aliases,answer
```

- `faq_id` es la identidad semántica permanente de cada FAQ.
- `intent` y `category` son vocabularios controlados usados como metadata.
- `question` y `answer` conservan el contenido canónico.
- `aliases` es un array JSON. Actualmente todos valen `[]`.
- Los aliases no participan todavía en embeddings ni retrieval.
- `doc_N` sigue siendo la clave interna de Chroma; no es la identidad de la FAQ.

El benchmark y la metadata consumen directamente `faq_id`: el texto de la
pregunta ya no es la autoridad de identidad. Se mantienen
`pregunta_original` y `respuesta_original` para compatibilidad observable.

Los siguientes hashes fijan el corpus actual:

| Contrato | SHA-256 |
|---|---|
| Corpus lógico ordenado (`faq_id`, pregunta y respuesta) | `b3009176f1fea729704e38722d47cdb6d861adcec0e07f80180f151c4adbc17c` |
| Documentos enviados al pipeline | `c53e213a7bdc6a8c24245ce6d9e31a4f999400d953f2fde4cec4c1643607678d` |
| Passages E5 | `dc8c9396a06da7bf10c3ff3ed330a3a4d5945112e12a2d21d99736ae5a84ea17` |

## Tecnologías y defaults

- Python, Pandas y Pytest
- Sentence Transformers y Hugging Face Transformers
- Chroma
- PyTorch
- GitHub Actions

Configuración actual:

| Componente | Valor |
|---|---|
| Embeddings | `intfloat/multilingual-e5-small` |
| Generación | `google/flan-t5-small` |
| Top-K productivo | `3` |
| Espacio de Chroma | coseno |
| Colección | `medical_office_knowledge` |

## Instalación

GitHub Actions valida el proyecto con Python 3.11. Desde la raíz:

```bash
python -m venv .venv
```

Activación en Linux/macOS:

```bash
source .venv/bin/activate
```

Activación en PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Dependencias de ejecución:

```bash
python -m pip install -r requirements.txt
```

Dependencias de tests offline:

```bash
python -m pip install -r requirements-dev.txt
```

Las dependencias de los experimentos de reranking están aisladas y no son
necesarias para usar el RAG:

```bash
python -m pip install -r requirements-experiments.txt
```

La primera ejecución real puede descargar modelos desde Hugging Face y tardar
varios minutos. Las siguientes pueden reutilizar la caché local.

## Ejecución

Iniciar la CLI:

```bash
python main.py
```

Los comandos `salir`, `exit` y `quit` cierran la conversación sin distinguir
mayúsculas. Las consultas vacías se ignoran y un error se informa sin cerrar el
bucle.

## Tests y CI

La suite contiene **304 tests deterministas**. Usa dobles para embeddings,
Chroma, tokenizer, generación, Torch y adaptadores experimentales; no descarga
modelos, no contacta Hugging Face y no necesita GPU.

Bash:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  python -m pytest
```

PowerShell:

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:HF_DATASETS_OFFLINE = "1"
python -m pytest
```

Validación de sintaxis:

```bash
python -m compileall main.py src tests experiments scripts
```

El workflow `.github/workflows/validate.yml` ejecuta, en este orden:

1. tests deterministas;
2. instalación de dependencias runtime;
3. compilación;
4. smoke real de retrieval;
5. smoke real del RAG end-to-end;
6. benchmark semántico únicamente sobre `dev`;
7. validación, resumen y publicación del artifact JSON del baseline.

Los smoke tests reales pueden descargar E5, el embedding MiniLM histórico y
FLAN-T5. GitHub Actions no descarga ni ejecuta los rerankers experimentales.

## Evaluación semántica

El dataset versionado está en
`data/evaluation/semantic_retrieval_cases.csv`. Se mantiene separado de la base
productiva y contiene metadata de intención, grupo de confusión, respondibilidad
y split. El split `dev` se usa para medir cambios; el split reservado no se usó
para seleccionar parámetros, modelos o aliases.

Ejecutar el baseline real sobre `dev`:

```bash
python -m src.semantic_benchmark \
  --model intfloat/multilingual-e5-small \
  --max-top-k 10 \
  --split dev \
  --output artifacts/semantic-retrieval/benchmark-dev.json
```

Validar y resumir el JSON:

```bash
python scripts/summarize_semantic_benchmark.py \
  artifacts/semantic-retrieval/benchmark-dev.json \
  --expected-model intfloat/multilingual-e5-small \
  --expected-split dev \
  --expected-top-k 10
```

Baseline actual, con 11 casos `dev` y corpus hash `b3009176…17c`:

| Métrica | Resultado |
|---|---:|
| Recall@1 | 0.545455 |
| Recall@3 | 0.818182 |
| Recall@5 | 1.000000 |
| Recall@10 | 1.000000 |
| MRR@10 | 0.707576 |
| Misses@10 | 0 |

El benchmark guarda resultados por caso y el ranking completo. El corpus es
pequeño y el benchmark no demuestra calidad general; sirve como contrato de
regresión para este proyecto.

### Evaluación histórica

`src/evaluation.py` conserva la comparación histórica de embeddings y devuelve
dos DataFrames: `details`, con hit, distancia y posición esperada por consulta;
y `summary`, con `hit_rate`, `hits`, `total` y `mean_expected_rank` por modelo y
corte.

El notebook `notebooks/embedding_experiments.ipynb` registró este snapshot
histórico sobre diez consultas manuales:

| Modelo | Top-1 | Top-3 | Top-5 | Posición media esperada |
|---|---:|---:|---:|---:|
| MiniLM multilingual | 80% | 80% | 100% | 1.8 |
| multilingual-E5-small | 80% | 90% | 100% | 1.4 |

Estas métricas históricas usan una evaluación distinta del benchmark versionado
y no deben compararse como si fueran el mismo conjunto.

## Experimentos de reranking

Se implementó un harness experimental aislado para comparar
`Chroma Top-10 → reranker` sobre `dev`. No modifica `ChromaRetriever`,
`RAGService`, generación ni el comportamiento productivo.

| Sistema | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | Cancelación/reprogramación Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| Chroma baseline | 0.545455 | 0.818182 | 1.000000 | 1.000000 | 0.707576 | 2/6 |
| MiniLM cross-encoder | 0.636364 | 0.909091 | 0.909091 | 1.000000 | 0.772727 | 3/6 |
| GTE multilingual | 0.272727 | 0.636364 | 0.727273 | 1.000000 | 0.508081 | 3/6 |

- **MiniLM fue rechazado:** mejoró Recall@1 y MRR, pero degradó Recall@5 y no
  alcanzó el objetivo del grupo crítico.
- **GTE fue rechazado:** degradó Recall@1, Recall@3, Recall@5 y MRR, con
  regresiones graves.
- No se combinaron modelos, no se agregó routing especial y no se usó el split
  reservado para decidir.

Informes reproducibles:

- `docs/experiments/semantic-reranking-minilm-dev.md`
- `docs/experiments/semantic-reranking-gte-dev.md`
- `docs/experiments/semantic-reranking-summary.md`

Los JSON locales de experimentos están ignorados por Git. La línea de reranking
queda cerrada y no forma parte del pipeline productivo.

## Limitaciones conocidas

- La distinción semántica entre cancelación y reprogramación sigue siendo débil:
  el baseline acierta 2/6 casos del grupo en Top-1.
- No existe política de rechazo por baja confianza ni umbral calibrado; una
  recuperación técnicamente válida puede aportar contexto insuficiente.
- El corpus solo contiene 20 FAQs administrativas y el split `dev` tiene 11
  casos; no hay intervalos de confianza ni evidencia de generalización.
- `ChromaRetriever` usa `EphemeralClient`, por lo que reconstruye el índice en
  cada proceso.
- No hay citas, verificación factual de la respuesta generada ni observabilidad.
- Los modelos de runtime no están fijados a revisiones inmutables; resultados y
  tiempos pueden variar entre versiones.
- Las métricas históricas conservan comportamientos caracterizados: rangos `NaN`
  se excluyen de `mean_expected_rank` y los cortes Top-K colapsados en corpus
  pequeños pueden duplicar agregados.
- La configuración aún no usa variables de entorno.
- No existen API, Docker, autenticación, rate limiting ni despliegue productivo.

## Future work

Si el proyecto se retomara, los siguientes pasos deberían medirse de uno en uno
y solo sobre `dev`:

1. redactar aliases equilibrados para las 20 FAQs, con revisión semántica y sin
   copiar consultas de evaluación;
2. comparar el baseline `question + answer` con una representación
   `question + aliases + answer`;
3. evaluar después `question + aliases` o embeddings separados para intención y
   respuesta, sin mezclar cambios experimentales;
4. calibrar una política explícita de rechazo cuando el contexto no sea
   suficiente;
5. solo tras estabilizar calidad, considerar API, Docker y despliegue.

Ninguno de estos puntos está implementado en la versión actual.

## Origen y autor

El proyecto nació como trabajo práctico de una formación en Ciencia de Datos e
Inteligencia Artificial y fue reorganizado como una aplicación RAG modular,
testeable y auditable.

**Moisés Lobayza**
