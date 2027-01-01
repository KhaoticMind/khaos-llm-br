# 02 — Memória Condicional `COUNT` em `src/khaos_core/nn/count_memory.py`

> **Onde este arquivo se encaixa na ordem de criação da `Khaos-v2`:**  
> Depois de congelar a arquitetura principal no [ADR 01](01-decisao-arquitetura-v2.md) (`dense + COUNT post_prelude`) e padronizar a régua de avaliação em [`docs/eval-suite.md`](../eval-suite.md), o primeiro bloco produtivo promovido dos experimentos (`experiments/count_memory/`) para o núcleo reutilizável (`src/khaos_core/nn/`) foi a **memória condicional `COUNT`** com suporte nativo a **normalização por tamanho de corpus** e **fusão multi-cartucho**.

- **Arquivo produtivo:** [`src/khaos_core/nn/count_memory.py`](../../src/khaos_core/nn/count_memory.py) (re-exportado em [`src/khaos_core/nn/__init__.py`](../../src/khaos_core/nn/__init__.py))
- **Testes unitários:** [`tests/v2/test_count_multicart.py`](../../tests/v2/test_count_multicart.py)
- **Origem experimental:** [`experiments/count_memory/README.md`](../../experiments/count_memory/README.md) (Linhas `#11` e `#11c`)

---

## 1. Por que promover este módulo para `khaos_core.nn`?

No Mini-Lab `22M–32M` (3 seeds pareadas `101, 202, 303`), injetar uma tabela hash offline de n-gramas em RAM após a camada 2 (`post_prelude`) trouxe ganhos consistentes em PT-BR geral (`−0,048` nat), `CALAME-PT` (`−2,86` PPL) e adaptação *zero-shot* de domínio (`SciELO`, `Python −0,24` nat) com custo mínimo de parâmetros (`~296k` no `22M`) e lookup de `~0,07 ms/tok`.

Ao passar dos experimentos para código produtivo em `src/khaos_core/nn/count_memory.py`, incorporamos duas lições essenciais da Linha `#11c`:
1. **Tabelas de tamanhos diferentes não podem competir em contagens brutas** (`600M` tokens do GigaVerbo vs. `5,4M` tokens de Python).
2. **A fusão precisa aceitar `N >= 1` cartuchos** de forma agnóstica à arquitetura (funcionando igual em modelos `dense`, `v2` ou futuros `v3`).

---

## 2. Anatomia do Arquivo (`4` peças coesas)

### Peça 1 — `normalized_log_rate(log_cnt, corpus_tokens, ref_tokens=1e9)`
Converte o `log1p(count)` bruto devolvido pela tabela hash C++ em uma taxa logarítmica invariante ao tamanho do corpus de origem:

$$\text{count} = e^{\text{log\_cnt}} - 1, \qquad \text{conf\_norm} = \log\!\left(1 + \text{count} \cdot \frac{N_{\text{ref}}}{N_{\text{corpus}}}\right)$$

- **Invariante 1:** ausência de *hit* (`log_cnt <= 0`) permanece exatamente `0,0`.
- **Invariante 2:** se `corpus_tokens == ref_tokens`, a função é a identidade (permitindo calibrar cartuchos pequenos para checkpoints legados treinados em `600M` usando `ref_tokens=600_000_000.0`).
- **Resultado validado:** no cartucho `Python` (`5,39M` tok), apenas ativar `normalized_log_rate` reduziu `−0,0261` nat em `count_dense_16L` (`3/3` seeds) e atingiu `2,1539` nat em código puro.

### Peça 2 — `mix_cartridge_packs(packs, corpus_tokens, policy=...)`
Combina `N >= 1` tuplas `(tok_ids, weights, log_cnt, orders)` na CPU antes de enviá-las à GPU, concatenando os candidatos no eixo `J` (`[B, T, sum(J_c), M]`) — matematicamente exato para o `F.embedding_bag(..., mode="sum")` sem custo de reordenação.

Três políticas estão disponíveis:
- **`"fixed"`** *(padrão recomendado para domínios mistos, ex.: `[0.5, 0.5]`)*: aplica pesos estáticos entre cartuchos com *hit* e transfere `100%` do peso para o cartucho disponível quando os demais falham.
- **`"backoff"`**: escolhe o cartucho de maior ordem de *hit* (`1..4`), desempatando a favor dos cartuchos especializados no final da lista.
- **`"dynamic"`** *(experimental)*: calcula softmax por token sobre `(order_bonus * max_order + conf_norm + prior) / temperature`. Na validação em checkpoints não treinados para mistura, `order_bonus=1,5` ficou agressivo demais (quase *hard backoff*) e perdeu para `"fixed"`; fica disponível para pesquisa futura com *gating* treinado.

### Peça 3 — `gather_count_embedding(lm_head_weight, tok_ids, weights)`
Computa em um único kernel `F.embedding_bag(..., mode="sum")`:

$$f_t = \sum_{j, m} w_{t,j,m} \cdot \text{stop\_grad}\!\left(E_{\text{lm\_head}}[\text{tok}_{t,j,m}]\right)$$

O `.detach()` em `lm_head_weight` é obrigatório (lição do artigo `COUNT`): impede que o sinal da tabela distorça os embeddings de tokens raros do modelo base.

### Peça 4 — `CountFusionModule`
Injeta $f_t$ no fluxo residual após as 2 primeiras camadas (`post_prelude`, padrão *Contextualized Gating* do `Engram`):

$$\text{conf}_t = \max_{j}(\text{log\_cnt}_{t,j}), \qquad k_t = W_K(\text{RMSNorm}(f_t))$$

$$\alpha_t = \sigma\!\left(\frac{\text{RMSNorm}(h_t) \cdot \text{RMSNorm}(k_t)}{\sqrt{d}} + w_c \cdot \frac{\text{conf}_t}{10} + b_c\right) \cdot \mathbb{I}[\text{hit}_t]$$

$$h_t \leftarrow h_t + \alpha_t \cdot W_V(\text{RMSNorm}(f_t))$$

- **`table_dropout` (padrão `0,15`):** durante o treino, zera aleatoriamente `has_hit` em uma fração dos tokens para evitar colapso quando um contexto não existe na tabela ou ao trocar de cartucho.
- **Contrato de normalização:** o lookup na tabela hash e a normalização `normalized_log_rate` ocorrem fora do módulo neural, no wrapper [`CountTable`](07b-wrapper-count-table.md). Ao combinar múltiplos cartuchos já normalizados com `mix_cartridge_packs`, passe `already_normalized=True` para evitar normalização dupla.
- **Reuso sem duplicação:** importa `RMSNorm` diretamente do pacote congelado `llama_khaos.model.rmsnorm`.

---

## 3. Fluxo de Shapes

```text
tok_ids  : [B, T, J_total, M]  (uint16 -> int64)
weights  : [B, T, J_total, M]  (float32)
log_cnt  : [B, T, J_or_1]      (float32, normalizado por normalized_log_rate)
orders   : [B, T, J_or_1]      (uint8, 0 = sem hit)
              │
              ▼  gather_count_embedding (stop_grad em lm_head.weight [V, d])
f_raw    : [B, T, d]
              │
              ▼  CountFusionModule (post_prelude, após camada 2)
h_out    : [B, T, d]  (idêntico a h_in quando orders == 0 ou count_pack is None)
```
