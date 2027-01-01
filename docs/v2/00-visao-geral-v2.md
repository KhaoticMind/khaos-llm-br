# Khaos-v2 — Diário Técnico & Mapa de Decisões

Este diretório guarda a documentação técnica detalhada da geração **Khaos-v2** (mantendo `docs/00..32-*.md` 100% preservados para o **Khaos-v1**).

- **Especificação principal:** ver [`../../README_v2.md`](../../README_v2.md).
- **Evidências experimentais em andamento:** ver [`../../experiments/routed_loop/README.md`](../../experiments/routed_loop/README.md) e [`../../experiments/README.md`](../../experiments/README.md).

## Documentos
1. [`01-decisao-arquitetura-v2.md`](01-decisao-arquitetura-v2.md) — ✅ Fechamento dos controles (`16L`, `D2`, `COUNT`, multi-cartucho e normalização de confiança) e decisão congelada do núcleo `dense + COUNT (post_prelude)`.
2. `02-tokenizador-bpe-32k.md` *(planejado)* — Treino e auditoria de fertilidade do tokenizador v2 (`PT-BR + Python + EN técnico`).
3. `03-curadoria-dados-e-sintetico.md` *(planejado)* — Fontes abertas, deduplicação por n-grama e *rejection sampling* local com testes unitários.
4. [`../eval-suite.md`](../eval-suite.md) — ✅ Suíte universal de avaliação em 4 degraus (`CALAME-PT`, `SciELO/Python BPB`, `HellaSwag/ARC/ASSIN2/ENEM/BLUEX`, `MBPP pass@1`, `JSON/RAG/restrições`) com 5 modelos de referência já medidos.
