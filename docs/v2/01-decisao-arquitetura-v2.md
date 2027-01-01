# ADR 01 — Decisão Arquitetural da `Khaos-v2`

> **Status:** Congelada para o piloto e pré-treino `Khaos-v2` (`350M–500M` params)  
> **Base de evidências:** Mini-Lab controlado (`22M–32M` params, `439,1M` tokens, 3 seeds pareadas `101, 202, 303`) + Suíte Universal de 4 Degraus ([`docs/eval-suite.md`](../eval-suite.md)).

---

## 1. Resumo Executivo da Decisão

| Componente | Decisão para a `Khaos-v2` | Alternativa descartada / reservada |
| :--- | :--- | :--- |
| **Backbone** | **Transformer Llama denso** (RMSNorm, RoPE, SwiGLU, GQA, SDPA) | `D2_k2fixed` (recorrente) reservado apenas como desafiante se houver teto rígido de KV-cache (`1,0×` vs. `1,6×`) |
| **Memória Condicional** | **`COUNT` pós-`prelude`** (`Engram` *Contextualized Gating* após a camada 2, stop-gradient em `lm_head.weight`, tabela offline em RAM, `table_dropout`) | `layer0` (sem contexto) e interpolação pós-treino congelada (não replicou o ganho no `CALAME-PT`) |
| **Normalização de Confiança** | **`normalized_log_rate`** (`log1p(count * 1e9 / corpus_tokens)`) desde o dia 1 do pré-treino ([`src/khaos_core/nn/count_memory.py`](../../src/khaos_core/nn/count_memory.py)) | `log1p(count)` bruto (causa *count shift* entre cartuchos de `5M` e `600M` tokens) |
| **Multi-Cartucho (Inferência)** | Mistura `50/50` (`policy="fixed"`) para domínios mistos + cartucho especializado normalizado para código puro | Heurística *winner-take-all* (`dynamic_norm` com `order_bonus=1,5`) perdeu para `mix50` em `3/3` seeds |
| **Otimizador & Precisão** | **`Muon` + `FP8` tensorwise** (matrizes 2D no `Muon`, embeddings/normas no `AdamW`, *cosine decay* + *warmup*) | `NVFP4` (perda de qualidade e lentidão no Mini-Lab); `Muon-Gate` opcional apenas em redes recorrentes/ruidosas |
| **Tokenizador** | **BPE `32.768`** (PT-BR + Python + Inglês técnico, preservação de indentação e separação de dígitos) | BPE `16.384` puramente PT-BR do v1 (`BPB-Python = 1,94–2,28`) |

---

## 2. Evidência Experimental (Mini-Lab, 3 Seeds Pareadas `101, 202, 303`)

Todas as comparações abaixo usaram o mesmo orçamento (`439,1M` tokens, `FP8`/`TF32`, `EOS=1`, tabela 4-fold sem vazamento de quadrante) e avaliação em `FP32` sobre conjuntos limpos com `0` sobreposição de 32-gramas contra `train.bin` ([`experiments/count_memory/README.md`](../../experiments/count_memory/README.md)).

### 2.1 Por que `dense + COUNT` venceu `D2_k2fixed + COUNT` e `dense + interpolação`

| Modelo (média ± dp em 3 seeds) | Params | KV-cache | Treino (tempo / VRAM) | `fresh_clean_257` ↓ | `doc_heldout_200` ↓ | `CALAME-PT` EM% / PPL ↓ / BPB ↓ | `SciELO_clean` (`bo` / interp.) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense_16L` (puro) | `31,47M` | `1,6×` | `56,8m` / `4,42 GiB` | `3,20730 ± 0,00210` | `3,19245 ± 0,00253` | `38,73%` / `26,39` / `0,9544` | `3,05344` |
| `dense_16L + interp. norm.` | `31,47M` | `1,6×` | `56,8m` / `4,42 GiB` | `3,20036 ± 0,00209` | `3,18394 ± 0,00247` | `38,76%` / `26,44` / `0,9525` | `3,00551 ± 0,00965` |
| `count_D2_k2fixed` (`k=2`) | `22,97M` | **`1,0×`** | `65,9m` / `5,99 GiB` | `3,19410 ± 0,00054` | `3,17581 ± 0,00152` | `39,74%` / `25,00` / `0,9458` | `3,01264 ± 0,00626` |
| **`count_dense_16L`** | `31,77M` | `1,6×` | **`59,9m`** / **`4,49 GiB`** | **`3,15973 ± 0,00280`** | **`3,13900 ± 0,00151`** | **`40,45%`** / **`23,53`** / **`0,9374`** | **`2,98024 ± 0,01097`** |

- **Ganho estatisticamente sólido (`3/3` seeds, IC `t` 95% abaixo de zero):** `count_dense_16L` supera `dense_16L` em `−0,04757` (`fresh_clean_257`) e `−0,05346` (`doc_heldout_200`), e supera `count_D2_k2fixed` em `−0,03437` / `−0,03681` treinando **6 min mais rápido** e com **`1,50 GiB` menos VRAM**.
- **Prova de ganho neural no `CALAME-PT`:** interpolar a mesma tabela no `dense_16L` congelado quase não move o `CALAME-PT` (`38,73% → 38,76% EM`, `PPL 26,39 → 26,44`), enquanto `count_dense_16L` entrega **`40,45% EM`** e **`PPL = 23,53` (`−2,86`)**.
- **Ressalva operacional (`off`):** desligar a tabela no `count_dense_16L` eleva `fresh_clean_257` para `3,2510` (`+0,0437` sobre `dense_16L`). Na `v2`, avaliar `table_dropout` entre `0,15` e `0,25` caso se queira modo autônomo sem degradação relevante.

### 2.2 Validação Multi-Cartucho e Normalização de Confiança no `count_dense_16L` (3 seeds)

Avaliado em GPU `FP32` (`TF32=False`) em [`eval_dense16l_multicart.py`](../../experiments/count_memory/eval_dense16l_multicart.py) ([`dense16l_multicart_results.json`](../../experiments/count_memory/dense16l_multicart_results.json)) sobre `doc_heldout_200`, `SciELO_clean` (`66,56M` tok) e `Python` (`5,39M` tok, `244` janelas limpas / `103` arquivos em `6` projetos inéditos):

| Conjunto (média 3 seeds em `count_dense_16L`) | `general` (`GV 600M`) ↓ | `spec_raw` ↓ | `spec_norm` (`600M`) ↓ | `mix50_raw` ↓ | `mix50_norm` ↓ | `dynamic_norm` ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `doc_heldout_200` (PT-BR geral) | **`3,13899`** | `3,24065` | `3,23317` | `3,15617` | `3,15589` | `3,16893` |
| `SciELO_clean` (artigos científicos) | `3,02585` | `2,98994` | `2,98891` | **`2,97553`** | `2,97683` | `2,99201` |
| `Python` — todas as janelas | `2,60928` | `2,45133` | `2,42525` | **`2,40836`** | `2,41780` | `2,42452` |
| `Python` — **código puro** (`141,7k` tok) | `2,39774` | `2,17020` | **`2,15392`** | `2,16024` | `2,17257` | `2,17070` |
| `Python` — comentários/docstrings (`108,1k` tok) | `2,88659` | `2,81988` | `2,78093` | **`2,73363`** | `2,73927` | `2,75725` |

**Três lições empíricas diretas para a `Khaos-v2`:**
1. **Normalização de confiança (`normalized_log_rate`) destrava cartuchos pequenos:** em `Python` (`111×` menor que `GigaVerbo`), apenas normalizar `log1p(count)` para a escala do treino reduziu **`−0,02609` nat** no geral (`2,451 → 2,425`), **`−0,03895` nat** em comentários e atingiu o **melhor resultado absoluto em código puro (`2,15392`)** — tudo *zero-shot*, num modelo que nunca viu Python no pré-treino (`−0,244` nat abaixo do cartucho geral!).
2. **Mistura `50/50` continua sendo a melhor política simples para domínios mistos:** `mix50_raw` bateu o recorde do Mini-Lab no `SciELO_clean` (**`2,97553`**) e no `Python` geral (**`2,40836`**), puxado por comentários/docstrings (`2,73363`).
3. **Por que a heurística `dynamic_norm` (`order_bonus=1,5`) perdeu:** peso agressivo em `order_bonus` transformou o softmax em quase *hard backoff*, perdendo o efeito de suavização do *ensemble* `50/50`. Além disso, em um checkpoint não treinado com `conf` normalizado em mistura, `mix50_norm` abriu o *gate* acima do ideal (`+0,009` vs. `mix50_raw`). Conclusão: **treinar a `v2` já com `normalized_log_rate` nativa** e manter `mix50` (ou cartucho único normalizado para código puro) até haver treino específico multi-slot.

---

## 3. Fronteira Clara de Responsabilidades (O que o `COUNT` Resolve vs. Escala/Dados/SFT)

Com base na suíte de 4 degraus ([`docs/eval-suite.md`](../eval-suite.md)) e na Linha `#11c` (incluindo o controle do ENEM com `ptwikibooks`), fica explícito o papel de cada alavanca na `Khaos-v2`:

- **O que o `COUNT` + multi-cartucho resolve comprovadamente:**
  - Redução consistente de NLL/BPB e melhoria semântica local (`CALAME-PT`: `−2,86` PPL, `+1,72 pp EM`);
  - Adaptação *training-free* para domínios especializados (`SciELO`: `3,026 → 2,976` nat) e sintaxe totalmente nova (`Python`: `2,398 → 2,154` nat em código puro);
  - Cartuchos leves e descartáveis de projeto/documentação/usuário em RAM (`~10–160 MiB`, lookup `< 0,07 ms/tok`).
- **O que NÃO esperar do `COUNT` (responsabilidade de Escala + Dados + SFT):**
  - **Raciocínio de múltipla escolha (`ENEM`, `BLUEX`, `ARC-PT`, `HellaSwag`):** em `22M–31M`, cartuchos educacionais (`ptwikibooks`) não tiram o modelo do piso aleatório (`~20%–22%`). Isso exige escala (`350M–500M` params, `10B–20B` tokens) e dados de qualidade.
  - **Geração executável (`MBPP pass@1`) e formato estrito (`JSON + schema`, CLI, SQL):** `Khaos-v1 base (100M)` faz `0%` em ambos, e `Khaos-v1 SFT` já atinge **`70%` em RAG curto**, mas `0%` em `MBPP` e `JSON` por falta de código no pré-treino e exemplos estruturados no SFT. Esse salto virá do **BPE `32k` + `20–25%` código limpo + SFT sintético verificado por testes unitários e validador JSON**.

---

## 4. Próximas Etapas Imediatas da `Khaos-v2`

1. Implementar `src/khaos_v2/model/` (`KhaosV2Config`, montagem top-down `dense + COUNT post_prelude` reutilizando `khaos_core.nn.CountFusionModule`, KV-cache estático e paridade de inferência).
2. Promover `Muon + FP8` para `src/khaos_core/optim/`.
3. Treinar e auditar o **Tokenizador v2 (`BPE 32.768`)** (`docs/v2/02-tokenizador-bpe-32k.md`), medindo fertilidade em PT-BR e Python.
4. Montar o pipeline deduplicado de pré-treino + gerador sintético local verificado (`pytest` / JSON schema) antes do piloto de `~50–60M` e da escala `350M–500M`.
