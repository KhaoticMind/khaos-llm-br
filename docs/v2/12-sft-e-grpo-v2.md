# Capítulo 12 — Pós-Treino da `Khaos-v2` (SFT Multi-Turno + `<|think|>` + GRPO Offline)

Este capítulo documenta a transformação dos modelos base da **`Khaos-v2`** (`pilot_60m`, `khaos_v2_150m` e futuros) em assistentes técnicos em PT-BR e Python, mantendo mensuração rigorosa a cada estágio nos **4 Degraus da Suíte Universal**.

---

## 1. Estratégia em 3 Estágios Mensuráveis (no `pilot_60m` antes de escalar ao `150M`)

Em vez de misturar todas as variáveis de uma vez, medimos o ganho isolado de cada etapa sobre o mesmo checkpoint base (`outputs/pretrain/pilot_60m/best.pt`):

1. **Estágio 12.1 — SFT PT-BR (`gigaverbo-v2-sft`, `60k` conversas × `2` épocas):**
   - Valida todo o pipeline (`chat_format` multi-turno + máscara `-100` + `COUNT=ON` + `AdamW bf16`) em ~`15–20` min na RTX 5060 Ti e mede o impacto isolado de ensinar formato de chat/instrução sobre `CALAME`, `SciELO`, `MBPP` e `Format PT`.
2. **Estágio 12.2 — SFT Verificado (`Python` + `RAG` + `JSON` + `<|think|>` curto híbrido):**
   - Combina PT-BR curado com conversas multi-turno destiladas localmente (`Qwen4-35B-A3B`) e filtradas por verificadores determinísticos (sandbox `assert`, `json.loads`/schema e checagem de restrições), ativando `<|think|>...<|/think|>` apenas onde raciocínio curto ajuda.
3. **Estágio 12.3 — GRPO Offline em Rodadas (`Khaos-v2` rollouts → `Muse-Glimmer-1.5-30B` + Sandbox → atualização KL):**
   - Executa ciclos discretos (sem nunca dividir os 16 GB de VRAM entre política e juiz) usando vantagem relativa dentro de grupos de `G = 4..8` respostas + *clipping* e penalidade KL contra o checkpoint SFT.

---

## 2. Subcapítulos (Mapa `1 arquivo produtivo ↔ 1 .md`)

| Subcap. | Documento | Arquivo produtivo | Papel |
| :---: | :--- | :--- | :--- |
| **12a** | [`12a-chat-format-v2.md`](12a-chat-format-v2.md) | `src/khaos_core/sft/chat_format.py` | Template multi-turno + `<\|think\|>` híbrido, máscara `-100` e parser `think/answer` |
| **12b** | [`12b-sft-dataset-v2.md`](12b-sft-dataset-v2.md) | `src/khaos_core/sft/dataset.py` | Loader `.parquet` + `.jsonl`, filtro de qualidade, descontaminação `13-gram` e *length bucketing* |
| **12c** | [`12c-sft-trainer-v2.md`](12c-sft-trainer-v2.md) | `src/khaos_v2/train/sft_trainer.py` | Loop SFT `AdamW bf16` + `COUNT=ON` (`table_dropout=0.15`) e eval `on/off` |
| **12d** | [`12d-script-sft-v2.md`](12d-script-sft-v2.md) | `scripts/v2/sft.py` | CLI reprodutível de SFT (smoke test + treino completo + registro de resultados) |
| **12e+** | *Em planejamento* | Gerador sintético verificado, servidor HTTP OpenAI (`serve.py`) e GRPO offline | Estágios 12.2 e 12.3 |
