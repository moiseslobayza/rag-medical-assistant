# Resumen de experimentos de reranking semántico

**Estado de la línea experimental: cerrada temporalmente sin integración.**

Los experimentos compararon rerankers sobre los mismos candidatos Chroma
Top-10, los 11 casos respondibles de `dev` y el corpus:

```text
b3009176f1fea729704e38722d47cdb6d861adcec0e07f80180f151c4adbc17c
```

## Comparación

| Sistema | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | Grupo crítico |
|---|---:|---:|---:|---:|---:|---:|
| Chroma baseline | 0.545455 | 0.818182 | 1.000000 | 1.000000 | 0.707576 | 2/6 |
| MiniLM | 0.636364 | 0.909091 | 0.909091 | 1.000000 | 0.772727 | 3/6 |
| GTE | 0.272727 | 0.636364 | 0.727273 | 1.000000 | 0.508081 | 3/6 |

MiniLM mejoró Recall@1 y MRR@10, pero perdió Recall@5 y no alcanzó el objetivo
de 5/6 en el grupo crítico. GTE conservó Recall@10, pero degradó el resto de
las métricas principales, produjo seis regresiones y desplazó tres targets
fuera de Top-5.

Aunque ambos rerankers obtuvieron 3/6 en cancelación/reprogramación, sus
aciertos fueron opuestos:

- MiniLM dejó reprogramación en 3/3 Top-1 y cancelación en 0/3;
- GTE dejó cancelación en 3/3 Top-1 y reprogramación en 0/3.

Ese patrón no justifica combinar modelos ni introducir routing por palabras o
intenciones observado únicamente en este benchmark.

## Decisiones

- MiniLM queda rechazado para integración.
- GTE queda rechazado para integración.
- No se combinarán MiniLM y GTE.
- No se creará routing especial entre cancelación y reprogramación.
- No se probarán BGE ni Qwen en esta etapa.
- La línea de reranking queda cerrada temporalmente.
- El split `test` continúa reservado.
- La siguiente línea experimental recomendada es mejorar la representación,
  los aliases y las intenciones de la base de conocimiento.

Los informes detallados son:

- `docs/experiments/semantic-reranking-minilm-dev.md`;
- `docs/experiments/semantic-reranking-gte-dev.md`.

## Artifacts GTE

Los artifacts locales no se versionan y siguen cubiertos por
`/artifacts/semantic-reranking/` en `.gitignore`.

| Artifact | Tamaño | SHA-256 |
|---|---:|---|
| `artifacts/semantic-reranking/gte-smoke.json` | 4,809 B | `811d7752631105f481d8682e313d98cf01b70a744166f99971f18782e9a57c61` |
| `artifacts/semantic-reranking/gte-dev.json` | 145,937 B | `b56c2aa636ae1a3b1719bf999bd95945bd9a45fbe0f5567a19dc694b675a93d9` |

## Conclusión

Ninguno de los dos challengers cumple simultáneamente los requisitos de
calidad definidos para integración. El pipeline productivo permanece sin
cambios.

Antes de retomar reranking, conviene mejorar cómo el corpus expresa y
diferencia conceptos como cancelar, anular, liberar, mover, cambiar fecha y
reprogramar. Esa mejora debe evaluarse sin reglas especiales ajustadas a los
seis casos actuales.
