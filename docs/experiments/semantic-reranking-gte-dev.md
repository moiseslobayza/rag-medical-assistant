# Experimento de reranking semántico con GTE — dev

**Estado: rechazado para integración en el pipeline productivo.**

## Resumen técnico

El 28 de julio de 2026 se evaluó en CPU el reranker
`Alibaba-NLP/gte-multilingual-reranker-base` sobre los diez primeros
candidatos recuperados por Chroma:

```text
consulta → Chroma Top-10 → GTE CrossEncoder → ranking final
```

El benchmark utilizó únicamente los 11 casos respondibles de `dev`. GTE
conservó Recall@10 en 1.000000, pero degradó respecto del baseline:

- Recall@1 de 0.545455 a 0.272727;
- Recall@3 de 0.818182 a 0.636364;
- Recall@5 de 1.000000 a 0.727273;
- MRR@10 de 0.707576 a 0.508081.

El grupo crítico de cancelación/reprogramación pasó de 2/6 a 3/6 en Top-1,
lejos del objetivo de al menos 5/6. Hubo seis regresiones y tres targets
salieron de Top-5.

Este resultado caracteriza un experimento pequeño sobre `dev`. No demuestra
la calidad general del modelo, no evalúa el split `test` y no habilita una
conclusión clínica o productiva.

## Identidad y reproducibilidad

| Elemento | Valor |
|---|---|
| Fecha de ejecución | 2026-07-28, `America/Buenos_Aires` |
| Commit baseline | `dfeed35eab04b1ee4b7155dfae8efe4a1dac4f5a` (`dfeed35`) |
| Commit del harness | `41356fcf51ad17a75203e4aefb2a60f150740146` (`41356fc`) |
| Commit del adaptador GTE | `8e5a502257518320e978307289861336ecead8dc` (`8e5a502`) |
| Fix de caché y código remoto | `7ff799ec1de84bd9bd98fbdec02c786e0bb102b7` (`7ff799e`) |
| Fix de `position_ids` | `1190e5d48b62aa4d5b30769ad78bfc3377d284c3` (`1190e5d`) |
| Corpus SHA-256 | `b3009176f1fea729704e38722d47cdb6d861adcec0e07f80180f151c4adbc17c` |
| Documentos del corpus | 20 |
| Dataset | `data/evaluation/semantic_retrieval_cases.csv`, esquema `1.0` |
| Split | `dev`, exclusivamente |
| Casos evaluados | 11, todos respondibles |
| Embeddings | `intfloat/multilingual-e5-small` |
| Top-K solicitado / efectivo | 10 / 10 |
| Modelo GTE | `Alibaba-NLP/gte-multilingual-reranker-base` |
| Revisión del modelo | `8215cf04918ba6f7b6a62bb44238ce2953d8831c` |
| Repositorio del código remoto | `Alibaba-NLP/new-impl` |
| Revisión del código | `40ced75c3017eb27626c9d4ea981bde21a2662f4` |
| Dispositivo / backend / dtype | CPU / Torch / `float32` |
| Longitud máxima / batch | 512 / 8 |
| Scores | Logits crudos, `identity_raw_logit` |

## Cadena de confianza del código remoto

El adaptador usa `trust_remote_code=True` porque la arquitectura GTE depende
de las clases remotas fijadas en `Alibaba-NLP/new-impl`. Para limitar ese
riesgo, la carga sigue esta secuencia:

1. crea un único directorio de caché aislado por ejecución;
2. descarga por separado modelo y código usando exclusivamente sus SHA;
3. limita cada descarga mediante allowlists explícitas;
4. verifica presencia y SHA-256, registra tamaños e inspecciona el Python
   remoto antes de habilitar el código;
5. ejecuta un preflight de resolución desde el mismo cache root;
6. propaga `code_revision` a `processor_kwargs`, `config_kwargs` y
   `model_kwargs`;
7. construye `CrossEncoder` con red desactivada y
   `local_files_only=True`.

La telemetría queda desactivada. El caché de módulos dinámicos también queda
aislado. El snapshot del modelo no contiene Python; el snapshot de código
contiene únicamente `configuration.py` y `modeling.py`.

### Archivos verificados

| Repositorio | Archivo | Tamaño | SHA-256 |
|---|---|---:|---|
| Modelo | `model.safetensors` | 611,934,706 B | `10ebaa49322dd7e01a13a91c49810939e3f91f231aceaa47fdf0cab3083954f6` |
| Modelo | `config.json` | 1,494 B | `995730781d157e147c13ccdfe0eb20a0875c486b6c4de8c97f0bbd845549dbc0` |
| Modelo | `tokenizer.json` | 17,083,021 B | `d6f76fe13d42f80dcee0cb86a1aeb5f14f8909bb8a8782f7a4a4ad76697ef164` |
| Modelo | `tokenizer_config.json` | 1,340 B | `6f00514620aff01ba8b7291b2394e98daca5be264cb743805232d9ae27494b2a` |
| Modelo | `special_tokens_map.json` | 964 B | `8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835` |
| Código | `configuration.py` | 7,127 B | `3411088045ffb8a9a0aa9936eae275896b39983a2ee5b08f091b44e6289e4fe4` |
| Código | `modeling.py` | 59,023 B | `374670b416fcc82f081c9cd28b5fd61c2bd91bbe18eb4798fcc48a81f9c250a0` |

La configuración efectiva también comprobó:

- `num_labels=1`;
- `unpad_inputs=false`;
- `use_memory_efficient_attention=false`;
- `xformers_present=false`;
- `xformers_used=false`;
- `activation_fn=torch.nn.Identity()`;
- `apply_softmax=False`;
- `show_progress_bar=False`.

## Incidentes de compatibilidad y resolución

### Primer smoke: resolución incorrecta del código en AutoProcessor

El primer smoke se detuvo durante:

```text
AutoProcessor → AutoConfig → get_class_from_dynamic_module
```

El adaptador ya enviaba `code_revision` a configuración y modelo, pero no
garantizaba su propagación a la ruta de `AutoProcessor`. Además, precarga,
preflight y `CrossEncoder` debían compartir exactamente el mismo cache root.
La resolución offline no pudo encontrar el código externo bajo el contrato
esperado y falló cerrada antes de inferencia.
En ese intento no se llegó a instanciar ni ejecutar el modelo remoto.

El commit `7ff799e` corrigió el contrato:

```python
processor_kwargs={"code_revision": CODE_SHA}
config_kwargs={"code_revision": CODE_SHA}
model_kwargs={"code_revision": CODE_SHA, "dtype": torch.float32}
```

Los dos `snapshot_download`, el preflight y `CrossEncoder` pasaron a usar una
única caché aislada. No se amplió ninguna allowlist ni se habilitó red durante
la construcción.

### Segundo smoke: corrupción de `position_ids` con Transformers 5

El segundo smoke logró resolver el código fijado y cargar los pesos. Al
comenzar la primera inferencia, `modeling.py` consumió un `position_ids`
corrupto y falló en su línea 392 antes de producir scores. El buffer no
persistente del módulo remoto había quedado materializado con valores
inválidos bajo Transformers 5. La causa no estaba en los pesos, el tokenizer
ni una modificación de `modeling.py`: al no ser persistente, el buffer no
forma parte del checkpoint. El hecho observado es la corrupción posterior a
la carga; el artifact no determina un mecanismo interno más específico.

La excepción observada fue:

```text
IndexError: index 4915690930176 is out of bounds for dimension 0 with size 28
```

El commit `1190e5d` agregó una reparación cerrada y específica. Solo acepta:

- modelo, repositorios y revisiones fijados;
- una única instancia de la clase remota esperada;
- ruta estructural exacta `model.new.embeddings`;
- buffer unidimensional, entero y no persistente;
- longitud igual a `config.max_position_embeddings`, que en este modelo es
  8192;
- un buffer válido, también bajo Transformers 4; la reparación de valores
  corruptos solo se habilita con Transformers versión 5 o superior.

Cuando los valores no son exactamente `0..8191`, reconstruye únicamente ese
buffer mediante `torch.arange`, mantiene `persistent=False` y vuelve a
validarlo. No modifica pesos, configuración, tokenizer, código remoto ni
otros buffers. Antes de cada `predict` se ejecuta otra validación sin permiso
de reparación.

La ejecución real registró:

| Campo | Valor |
|---|---|
| Módulo | `model.new.embeddings` |
| Longitud | 8192 |
| Dtype / dispositivo | `torch.int64` / CPU |
| `position_ids_validation_before` | `false` |
| `position_ids_repair_required` | `true` |
| `position_ids_repair_applied` | `true` |
| `position_ids_validation_after` | `true` |
| Estrategia | `transformers_v5_nonpersistent_position_ids_reinitialization` |

## Smoke final exitoso

El smoke final utilizó únicamente tres pares fijos:

```powershell
.\.venv\Scripts\python.exe scripts\run_semantic_reranking.py `
  --scorer gte `
  --smoke-only `
  --output artifacts/semantic-reranking/gte-smoke.json
```

Completó preflight, carga offline, reparación, revalidación e inferencia.
Produjo un vector unidimensional de tres logits finitos:

```text
0.12366329878568649
0.6301930546760559
0.3689810633659363
```

Este smoke demuestra compatibilidad técnica, no calidad semántica.

| Medición del smoke | Valor |
|---|---:|
| Tiempo de carga y reparación | 5.597443 s |
| Primera / total de inferencia | 0.060103 s |
| Pares puntuados | 3 |
| RSS antes de cargar | 118,054,912 B |
| RSS después de cargar | 2,015,666,176 B |
| Pico aproximado de RSS | 2,289,840,128 B |

## Comando exacto del benchmark

```powershell
.\.venv\Scripts\python.exe scripts\run_semantic_reranking.py `
  --scorer gte `
  --embedding-model intfloat/multilingual-e5-small `
  --split dev `
  --output artifacts/semantic-reranking/gte-dev.json
```

Los demás parámetros permanecieron en los defaults fijados del adaptador:
CPU, Torch, `float32`, `max_length=512`, batch size 8, logits crudos y Chroma
Top-10.

## Comparación de resultados

| Sistema | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | Grupo crítico Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| Chroma baseline | 0.545455 | 0.818182 | 1.000000 | 1.000000 | 0.707576 | 2/6 |
| MiniLM | 0.636364 | 0.909091 | 0.909091 | 1.000000 | 0.772727 | 3/6 |
| GTE | 0.272727 | 0.636364 | 0.727273 | 1.000000 | 0.508081 | 3/6 |

GTE obtuvo tres casos mejorados, seis empeorados y dos sin cambio. MiniLM
había obtenido cuatro, tres y cuatro, respectivamente. Aunque ambos terminaron
en 3/6 para el grupo crítico, GTE fue inferior a MiniLM y al baseline en las
métricas agregadas salvo Recall@10.

## Resultados del grupo cancelación/reprogramación

| Caso | Consulta | Target | Rank baseline → GTE | Top-1 baseline → GTE | Clasificación |
|---|---|---|---:|---|---|
| `sem_appointment_rescheduling_002` | Quiero mover mi turno para otra fecha, ¿cómo puedo hacerlo? | `faq_puedo_reprogramar_mi_turno` | 4 → 2 | `faq_que_datos_necesito_para_pedir_un_turno` → `faq_como_hago_para_cancelar_un_turno` | Mejorado |
| `sem_appointment_rescheduling_003` | ¿Se puede modificar la fecha de una cita que ya reservé? | `faq_puedo_reprogramar_mi_turno` | 1 → 2 | `faq_puedo_reprogramar_mi_turno` → `faq_puedo_atenderme_de_forma_particular` | Empeorado |
| `sem_appointment_rescheduling_004` | El horario que me asignaron ya no me sirve, ¿puedo cambiarlo? | `faq_puedo_reprogramar_mi_turno` | 2 → 2 | `faq_que_pasa_si_llego_tarde_al_turno` → `faq_como_hago_para_cancelar_un_turno` | Sin cambio |
| `sem_appointment_cancellation_002` | Reservé una consulta por error, ¿cómo puedo anularla? | `faq_como_hago_para_cancelar_un_turno` | 5 → 1 | `faq_puedo_ir_acompanado_a_la_consulta` → `faq_como_hago_para_cancelar_un_turno` | Mejorado |
| `sem_appointment_cancellation_003` | Finalmente no podré ir a la cita, ¿por qué medio aviso la cancelación? | `faq_como_hago_para_cancelar_un_turno` | 1 → 1 | `faq_como_hago_para_cancelar_un_turno` → `faq_como_hago_para_cancelar_un_turno` | Sin cambio |
| `sem_appointment_cancellation_004` | Quiero liberar el turno que tengo agendado, ¿qué datos debo enviar? | `faq_como_hago_para_cancelar_un_turno` | 3 → 1 | `faq_que_datos_necesito_para_pedir_un_turno` → `faq_como_hago_para_cancelar_un_turno` | Mejorado |

El grupo pasó de:

- Top-1: 2/6 a 3/6;
- Top-3: 4/6 a 6/6;
- Top-5 y Top-10: 6/6 a 6/6;
- MRR@10: 0.547222 a 0.750000.

Los aciertos Top-1 de GTE quedan completamente concentrados en cancelación:
cancelación termina en 3/3 Top-1 y reprogramación en 0/3. Una consulta de
reprogramación sí mejora de rank 4 a 2, y los tres targets de esa intención
terminan en rank 2. MiniLM había producido el patrón inverso, por lo que
combinar modelos o crear routing específico sería una regla ajustada al
benchmark y no una solución general.

## Todas las regresiones

| Caso | Target | Rank baseline → GTE | Nuevo Top-1 | Cambio de reciprocal rank |
|---|---|---:|---|---:|
| `sem_appointment_booking_requirements_001` | `faq_que_datos_necesito_para_pedir_un_turno` | 2 → 5 | `faq_como_confirmo_mi_turno` | -0.300000 |
| `sem_private_care_001` | `faq_puedo_atenderme_de_forma_particular` | 1 → 2 | `faq_atienden_ninos` | -0.500000 |
| `sem_payment_methods_001` | `faq_cuales_son_las_formas_de_pago` | 1 → 9 | `faq_como_puedo_sacar_un_turno` | -0.888889 |
| `sem_previous_studies_001` | `faq_debo_llevar_estudios_anteriores` | 1 → 9 | `faq_puedo_atenderme_de_forma_particular` | -0.888889 |
| `sem_invoice_001` | `faq_entregan_factura` | 1 → 6 | `faq_cuales_son_los_horarios_de_atencion` | -0.833333 |
| `sem_appointment_rescheduling_003` | `faq_puedo_reprogramar_mi_turno` | 1 → 2 | `faq_puedo_atenderme_de_forma_particular` | -0.500000 |

### Targets que salieron de Top-5

| Caso | Target | Rank baseline → GTE |
|---|---|---:|
| `sem_payment_methods_001` | `faq_cuales_son_las_formas_de_pago` | 1 → 9 |
| `sem_previous_studies_001` | `faq_debo_llevar_estudios_anteriores` | 1 → 9 |
| `sem_invoice_001` | `faq_entregan_factura` | 1 → 6 |

Estas tres caídas explican la pérdida de Recall@5.

## Métricas macro por FAQ

Las métricas macro asignan el mismo peso a cada uno de los siete
`expected_faq_id`, en lugar de ponderar por consulta.

| Métrica macro | Baseline | GTE |
|---|---:|---:|
| Recall@1 | 0.666667 | 0.142857 |
| Recall@3 | 0.904762 | 0.428571 |
| Recall@5 | 1.000000 | 0.571429 |
| Recall@10 | 1.000000 | 1.000000 |
| MRR@10 | 0.799206 | 0.369841 |

| FAQ esperada | Casos | Recall@1 baseline → GTE | MRR@10 baseline → GTE |
|---|---:|---:|---:|
| `faq_que_datos_necesito_para_pedir_un_turno` | 1 | 0 → 0 | 0.500000 → 0.200000 |
| `faq_puedo_atenderme_de_forma_particular` | 1 | 1 → 0 | 1.000000 → 0.500000 |
| `faq_cuales_son_las_formas_de_pago` | 1 | 1 → 0 | 1.000000 → 0.111111 |
| `faq_debo_llevar_estudios_anteriores` | 1 | 1 → 0 | 1.000000 → 0.111111 |
| `faq_entregan_factura` | 1 | 1 → 0 | 1.000000 → 0.166667 |
| `faq_puedo_reprogramar_mi_turno` | 3 | 0.333333 → 0 | 0.583333 → 0.500000 |
| `faq_como_hago_para_cancelar_un_turno` | 3 | 0.333333 → 1 | 0.511111 → 1.000000 |

La macro media evidencia que los tres aciertos Top-1 de GTE están concentrados
en una única FAQ de las siete representadas.

## Costo observado en CPU

La salida de progreso de la ejecución mostró aproximadamente 53 segundos para
descargar el snapshot GTE y 0.47 segundos para el código. Es una observación
aproximada del log, no una medición persistida en el artifact. E5 ya estaba
disponible en caché y no mostró una descarga nueva. El artifact registra
`download_time_included=false`: carga e inferencia no incluyen descarga.

| Medición | Valor |
|---|---:|
| Snapshot del modelo | 629,021,525 B |
| Snapshot del código | 66,150 B |
| Snapshot total verificado | 629,087,675 B |
| Tiempo de carga y reparación GTE | 5.394169 s |
| Primera consulta | 0.291361 s |
| Mediana por consulta | 0.291361 s |
| p95 por consulta | 0.317511 s |
| Inferencia total del reranker | 3.254502 s |
| Consultas / pares puntuados | 11 / 110 |
| RSS antes de cargar | 117,743,616 B |
| RSS después de cargar | 2,016,866,304 B |
| Pico aproximado de RSS | 2,593,914,880 B |
| Threads de CPU | 8 |

RSS mide el proceso completo y el pico es aproximado. El p95 proviene de solo
11 observaciones.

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

## Validación y artifacts locales

Los JSON son resultados locales reproducibles y no se versionan:

| Artifact | Esquema / modo | Tamaño | SHA-256 |
|---|---|---:|---|
| `artifacts/semantic-reranking/gte-smoke.json` | `1.0` / `smoke_only` | 4,809 B | `811d7752631105f481d8682e313d98cf01b70a744166f99971f18782e9a57c61` |
| `artifacts/semantic-reranking/gte-dev.json` | `1.1` / `dev` | 145,937 B | `b56c2aa636ae1a3b1719bf999bd95945bd9a45fbe0f5567a19dc694b675a93d9` |

Ambos continúan ignorados por la regla:

```gitignore
/artifacts/semantic-reranking/
```

La validación de `gte-dev.json` confirmó:

- split `dev`, 11 casos, 20 documentos y corpus esperado;
- modelo, código, revisiones, siete hashes y Top-K fijados;
- 110 scores finitos y alineados;
- diez candidatos únicos por consulta;
- el mismo conjunto de candidatos antes y después del reranking;
- orden descendente por score y ausencia de pérdidas o duplicados;
- métricas, grupos y macro métricas recomputables desde cada caso;
- reparación y revalidación de `position_ids`.

## Criterios de aprobación

| Criterio | Resultado | Estado |
|---|---:|---|
| Mantener Recall@5 en 1.0 | 0.727273 | Falla |
| Mantener Recall@10 en 1.0 | 1.000000 | Cumple |
| Superar Recall@1 de 0.545455 | 0.272727 | Falla |
| Superar MRR@10 de 0.707576 | 0.508081 | Falla |
| Alcanzar al menos 5/6 Top-1 en cancelación/reprogramación | 3/6 | Falla |
| Identificar toda regresión | 6/6 documentadas | Cumple |

## Limitaciones

- El benchmark contiene solo 11 consultas de desarrollo y siete FAQs target.
- Seis consultas pertenecen al mismo grupo de confusión.
- El split `test` quedó reservado y no se utilizó para evaluar o seleccionar.
- No se evaluaron consultas no respondibles, rechazo, umbrales, BM25 ni
  búsqueda híbrida.
- La reparación de `position_ids` responde a una incompatibilidad concreta
  observada con Transformers 5 y los pins fijados.
- Solo se realizó una ejecución real del benchmark `dev` en CPU.
- Las métricas son descriptivas y no establecen generalización ni
  significancia estadística.

## Decisión

**GTE queda rechazado para integración porque degrada Recall@1, Recall@3,
Recall@5 y MRR@10 respecto del baseline, produce regresiones graves y no
alcanza el objetivo del grupo crítico.**

No se integrará al pipeline productivo, no se combinará con MiniLM y no se
creará routing especial entre cancelación y reprogramación. La evidencia
sugiere que la siguiente línea experimental debe trabajar primero sobre la
representación, los aliases y las intenciones de la base de conocimiento.
