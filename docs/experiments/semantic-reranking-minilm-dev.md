# Experimento de reranking semántico con MiniLM — dev

**Estado: rechazado para integración en el pipeline productivo.**

## Resumen técnico

El 28 de julio de 2026 se evaluó un CrossEncoder MiniLM para reordenar los
diez primeros candidatos recuperados por Chroma:

```text
consulta → Chroma Top-10 → MiniLM CrossEncoder → ranking final
```

Sobre 11 casos respondibles del split `dev`, el reranking mejoró Recall@1 de
0.545455 a 0.636364 y MRR@10 de 0.707576 a 0.772727. Sin embargo:

- Recall@5 retrocedió de 1.000000 a 0.909091;
- el grupo cancelación/reprogramación solo mejoró de 2/6 a 3/6 en Top-1,
  por debajo del objetivo de al menos 5/6;
- se observaron tres regresiones, dos de ellas sobre cancelación de turnos.

Por estas fallas, el modelo queda **rechazado para integración**. Este
resultado caracteriza únicamente este experimento pequeño sobre `dev`; no
demuestra la calidad general del modelo ni permite concluir cómo rendiría
sobre consultas reales o sobre el split `test`.

## Identidad y reproducibilidad

| Elemento | Valor |
|---|---|
| Fecha de ejecución | 2026-07-28 |
| Commit baseline | `dfeed35eab04b1ee4b7155dfae8efe4a1dac4f5a` (`dfeed35`) |
| Commit del harness | `41356fcf51ad17a75203e4aefb2a60f150740146` (`41356fc`) |
| Commit del adaptador | `040b0f1116e0d18793425bdda21c7fbe3e422a53` (`040b0f1`) |
| Commit de dependencias experimentales | `234f92ae87b48f220a002b43a231d2cb31f695c8` (`234f92a`) |
| Corpus SHA-256 | `b3009176f1fea729704e38722d47cdb6d861adcec0e07f80180f151c4adbc17c` |
| Documentos del corpus | 20 |
| Dataset | `data/evaluation/semantic_retrieval_cases.csv`, esquema `1.0` |
| Split | `dev`, exclusivamente |
| Casos evaluados | 11, todos respondibles |
| Embeddings | `intfloat/multilingual-e5-small` |
| Reranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| Revisión del reranker | `1427fd652930e4ba29e8149678df786c240d8825` |
| Dispositivo / backend / dtype | CPU / Torch / `float32` |
| Longitud máxima / batch | 512 / 8 |
| Top-K solicitado / efectivo | 10 / 10 |

El comando ejecutado fue:

```powershell
.\.venv\Scripts\python.exe scripts\run_semantic_reranking.py `
  --embedding-model intfloat/multilingual-e5-small `
  --reranker-model cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 `
  --reranker-revision 1427fd652930e4ba29e8149678df786c240d8825 `
  --device cpu `
  --backend torch `
  --dtype float32 `
  --max-length 512 `
  --batch-size 8 `
  --split dev `
  --output artifacts/semantic-reranking/minilm-dev.json
```

## MiniLM mejora Top-1 y MRR, pero pierde cobertura en Top-5

Las métricas usan como denominador los 11 casos respondibles. Recall@K indica
la proporción cuyo FAQ esperado aparece en las primeras K posiciones. MRR@10
es la media del recíproco de la posición esperada, limitada a las primeras
diez posiciones.

| Métrica | Baseline Chroma | Chroma + MiniLM | Cambio |
|---|---:|---:|---:|
| Recall@1 | 0.545455 | 0.636364 | +0.090909 |
| Recall@3 | 0.818182 | 0.909091 | +0.090909 |
| Recall@5 | 1.000000 | 0.909091 | -0.090909 |
| Recall@10 | 1.000000 | 1.000000 | 0 |
| MRR@10 | 0.707576 | 0.772727 | +0.065152 |
| Misses@10 | 0 | 0 | 0 |

El balance por caso fue:

- 4 casos mejorados;
- 3 casos empeorados;
- 4 casos sin cambio.

La pérdida de Recall@5 proviene de
`sem_appointment_cancellation_002`: el FAQ correcto de cancelación pasa de la
posición 5 a la 6.

## El grupo crítico queda en 3/6 y no alcanza el objetivo

Los seis casos pertenecen a
`appointment_cancellation_rescheduling`. La posición es 1-based. “Top-1”
muestra el FAQ recuperado antes y después del reranking.

| Caso | Consulta | Target | Posición baseline → MiniLM | Top-1 baseline → MiniLM | Top-5 MiniLM | Clasificación |
|---|---|---|---:|---|---|---|
| `sem_appointment_rescheduling_002` | Quiero mover mi turno para otra fecha, ¿cómo puedo hacerlo? | `faq_puedo_reprogramar_mi_turno` | 4 → 1 | `faq_que_datos_necesito_para_pedir_un_turno` → `faq_puedo_reprogramar_mi_turno` | Sí | Mejorado |
| `sem_appointment_rescheduling_003` | ¿Se puede modificar la fecha de una cita que ya reservé? | `faq_puedo_reprogramar_mi_turno` | 1 → 1 | `faq_puedo_reprogramar_mi_turno` → `faq_puedo_reprogramar_mi_turno` | Sí | Sin cambio |
| `sem_appointment_rescheduling_004` | El horario que me asignaron ya no me sirve, ¿puedo cambiarlo? | `faq_puedo_reprogramar_mi_turno` | 2 → 1 | `faq_que_pasa_si_llego_tarde_al_turno` → `faq_puedo_reprogramar_mi_turno` | Sí | Mejorado |
| `sem_appointment_cancellation_002` | Reservé una consulta por error, ¿cómo puedo anularla? | `faq_como_hago_para_cancelar_un_turno` | 5 → 6 | `faq_puedo_ir_acompanado_a_la_consulta` → `faq_como_puedo_sacar_un_turno` | No | Empeorado |
| `sem_appointment_cancellation_003` | Finalmente no podré ir a la cita, ¿por qué medio aviso la cancelación? | `faq_como_hago_para_cancelar_un_turno` | 1 → 2 | `faq_como_hago_para_cancelar_un_turno` → `faq_puedo_ir_acompanado_a_la_consulta` | Sí | Empeorado |
| `sem_appointment_cancellation_004` | Quiero liberar el turno que tengo agendado, ¿qué datos debo enviar? | `faq_como_hago_para_cancelar_un_turno` | 3 → 2 | `faq_que_datos_necesito_para_pedir_un_turno` → `faq_que_datos_necesito_para_pedir_un_turno` | Sí | Mejorado |

El resultado Top-1 del grupo pasa de 2/6 a 3/6. MiniLM deja correctas las tres
consultas de reprogramación, pero ninguna de las tres consultas de cancelación
queda en Top-1.

## Las tres regresiones están identificadas

| Caso | Target | Posición baseline → MiniLM | Nuevo Top-1 | Cambio de reciprocal rank |
|---|---|---:|---|---:|
| `sem_private_care_001` | `faq_puedo_atenderme_de_forma_particular` | 1 → 3 | `faq_puedo_ir_acompanado_a_la_consulta` | -0.666667 |
| `sem_appointment_cancellation_002` | `faq_como_hago_para_cancelar_un_turno` | 5 → 6 | `faq_como_puedo_sacar_un_turno` | -0.033333 |
| `sem_appointment_cancellation_003` | `faq_como_hago_para_cancelar_un_turno` | 1 → 2 | `faq_puedo_ir_acompanado_a_la_consulta` | -0.500000 |

La regresión de atención particular elimina un acierto Top-1 fuera del grupo
crítico. Las otras dos regresiones confirman que la mejora agregada no resuelve
la separación semántica de cancelación.

## La macro media mejora, pero oculta la caída completa en cancelación

Las métricas macro promedian por igual los siete `expected_faq_id`, no por
consulta. El resultado agregado es:

| Métrica macro | Baseline | MiniLM |
|---|---:|---:|
| Recall@1 | 0.666667 | 0.714286 |
| MRR@10 | 0.799206 | 0.817460 |

El detalle por FAQ muestra la asimetría:

| FAQ esperada | Casos | Recall@1 baseline → MiniLM | MRR@10 baseline → MiniLM |
|---|---:|---:|---:|
| `faq_que_datos_necesito_para_pedir_un_turno` | 1 | 0 → 1 | 0.500000 → 1 |
| `faq_puedo_atenderme_de_forma_particular` | 1 | 1 → 0 | 1 → 0.333333 |
| `faq_cuales_son_las_formas_de_pago` | 1 | 1 → 1 | 1 → 1 |
| `faq_debo_llevar_estudios_anteriores` | 1 | 1 → 1 | 1 → 1 |
| `faq_entregan_factura` | 1 | 1 → 1 | 1 → 1 |
| `faq_puedo_reprogramar_mi_turno` | 3 | 0.333333 → 1 | 0.583333 → 1 |
| `faq_como_hago_para_cancelar_un_turno` | 3 | 0.333333 → 0 | 0.511111 → 0.388889 |

## Costo observado en CPU

El tiempo total de pared del comando fue 106.618 segundos. Las descargas se
estimaron a partir de las marcas temporales de la caché local de Hugging Face:
41.672 segundos para MiniLM y 42.786 segundos para E5, 84.458 segundos en
total. Estas descargas preceden las mediciones de inferencia y el artifact
registra `download_time_included: false`.

| Medición | Valor |
|---|---:|
| Snapshot runtime de MiniLM | 492,745,974 bytes (469.919 MiB) |
| Tiempo de carga de MiniLM | 14.6881 s |
| Primera consulta | 0.1819 s |
| Mediana por consulta | 0.1469 s |
| p95 por consulta | 0.1819 s |
| Inferencia total del reranker | 1.6447 s |
| Consultas / pares puntuados | 11 / 110 |
| RSS antes de cargar | 122,499,072 bytes (116.824 MiB) |
| RSS después de cargar | 797,978,624 bytes (761.012 MiB) |
| Pico aproximado de RSS | 1,374,109,696 bytes (1,310.453 MiB) |
| Threads de CPU | 8 |

RSS mide el proceso completo y el pico es aproximado. El p95 se calcula sobre
solo 11 consultas, por lo que no constituye una caracterización robusta de
latencia.

## Versiones efectivas

| Dependencia | Versión |
|---|---|
| Python | 3.12.13 |
| pandas | 3.0.1 |
| ChromaDB | 1.5.9 |
| Sentence Transformers | 5.6.1 |
| Transformers | 5.14.1 |
| Hugging Face Hub | 1.25.1 |
| SentencePiece | 0.2.2 |
| Accelerate | 1.14.0 |
| Torch | 2.13.0 |
| NumPy | 2.3.5 |
| Tokenizers | 0.22.2 |
| Safetensors | 0.8.0 |

## Validación y artifact local

El resultado quedó en:

```text
artifacts/semantic-reranking/minilm-dev.json
```

El JSON no se versiona. Su identidad local es:

| Propiedad | Valor |
|---|---|
| Esquema | `1.1` |
| Tamaño | 142,853 bytes |
| SHA-256 | `eb32bfc7a3ad74d38c0a8c0291fa181e0b1a82983d4fd411d54e921aa5fd2dab` |

La validación comprobó:

- split `dev`, 11 casos y corpus esperado;
- modelo, revisión y Top-K fijados;
- 110 scores finitos y alineados;
- diez candidatos únicos por consulta;
- el mismo conjunto de candidatos antes y después;
- scores ordenados de forma descendente y empates estables;
- métricas agregadas recomputadas desde los resultados por caso;
- coincidencia exacta con el baseline y el hash del corpus esperados.

## Dos criterios fallan y determinan el rechazo

| Criterio | Resultado | Estado |
|---|---:|---|
| Mantener Recall@5 en 1.0 | 0.909091 | Falla |
| Mantener Recall@10 en 1.0 | 1.000000 | Cumple |
| Superar Recall@1 de 0.545455 | 0.636364 | Cumple |
| Superar MRR@10 de 0.707576 | 0.772727 | Cumple |
| Alcanzar al menos 5/6 Top-1 en cancelación/reprogramación | 3/6 | Falla |
| Identificar toda regresión | 3/3 documentadas | Cumple |

## Limitaciones y alcance de la evidencia

- El benchmark contiene solo 11 consultas de desarrollo y siete FAQs target.
- Seis casos pertenecen al mismo grupo de confusión; otras intenciones tienen
  un único ejemplo.
- El split `test` no se abrió ni ejecutó.
- No se evaluaron consultas no respondibles, umbrales de confianza, rechazo,
  búsqueda híbrida ni otros rerankers.
- La revisión del modelo está fijada, pero las versiones de librerías se
  registran como entorno efectivo y no como lockfile reproducible.
- Las descargas se midieron de forma aproximada mediante la caché; la carga y
  la inferencia sí provienen de los cronómetros del adaptador.
- Las métricas son descriptivas para este conjunto y no establecen
  generalización, significancia estadística ni impacto clínico.

## Decisión y siguiente paso

**MiniLM queda rechazado para integración en el pipeline productivo.** La
mejora global no compensa la pérdida de Recall@5, las tres regresiones ni el
resultado insuficiente del grupo crítico. El pipeline existente debe
permanecer sin cambios.

Cualquier evaluación futura de otro reranker deberá realizarse como un
experimento separado sobre el mismo `dev`, conservar los candidatos Chroma y
aplicar los mismos criterios antes de considerar una integración. El split
`test` debe reservarse hasta que exista un candidato seleccionado únicamente
con evidencia de desarrollo.

## Preguntas abiertas

- ¿Otro reranker multilingüe puede mejorar simultáneamente reprogramación y
  cancelación sin degradar Recall@5?
- ¿La base de conocimiento aporta señales suficientes para distinguir
  “cancelar”, “anular” y “liberar” frente a “sacar” o “modificar” un turno?
- ¿El resultado se mantiene al ampliar `dev` con más paráfrasis por intención
  y con consultas no respondibles?
