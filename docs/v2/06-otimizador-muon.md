# 06 — Otimizador Híbrido `Muon + AdamW` (`src/khaos_core/optim/muon.py`)

> **Por que este capítulo existe?** No `Khaos-v1` ([`docs/22-treino-3-optim.md`](../22-treino-3-optim.md)), todos os pesos eram atualizados pelo `AdamW`. No Mini-Lab `22M`, o **`Muon`** (*MomentUm Orthogonalized by Newton-Schulz*) reduziu a `val_loss` em **`~0,05` nat** no mesmo orçamento de tokens e ainda cortou a memória de estados do otimizador nas matrizes 2D. Aqui explicamos intuitivamente e matematicamente o que o `Muon` faz, como particionamos o modelo entre `Muon` e `AdamW`, e como o módulo [`src/khaos_core/optim/muon.py`](../../src/khaos_core/optim/muon.py) organiza isso na `Khaos-v2`.

- **Módulo produtivo:** [`src/khaos_core/optim/muon.py`](../../src/khaos_core/optim/muon.py) (re-exportado em [`src/khaos_core/optim/__init__.py`](../../src/khaos_core/optim/__init__.py))
- **Testes unitários:** [`tests/v2/test_muon.py`](../../tests/v2/test_muon.py)
- **Experimentos de origem:** [`experiments/muon/README.md`](../../experiments/muon/README.md) e [`experiments/muon_gate/README.md`](../../experiments/muon_gate/README.md)

---

## 1. O Problema do `AdamW` em Matrizes 2D (e a Ideia do `Muon`)

O `AdamW` trata uma matriz linear como `gate_proj` (`768 × 2.048 = 1,57M` pesos) como `1,57M` parafusos soltos, guardando **2 estados** (`m` e `v`) por peso em `fp32`.

O problema é geométrico: quando calculamos o gradiente de um lote real de texto, **pouquíssimas direções dominantes** (padrões muito frequentes da língua) concentram quase toda a norma da matriz de gradiente, enquanto centenas de direções ortogonais mais sutis (estruturas sintáticas raras, lógica, termos técnicos) recebem passos minúsculos.

### O que o `Muon` faz (em 3 passos)
Em vez de olhar peso por peso, o **`Muon`** olha para a **matriz 2D inteira $G_t \in \mathbb{R}^{m \times n}$**:

1. **Momentum Nesterov (apenas 1 buffer por peso — metade da RAM/VRAM do `AdamW`, implementação `torch.optim.Muon`):**
   $$M_t = \beta M_{t-1} + (1 - \beta) G_t, \qquad U_t = (1 - \beta) G_t + \beta M_t \quad (\beta = 0{,}95)$$
2. **Ortogonalização rápida via Newton-Schulz (`5` iterações polinomiais, 3 produtos matriciais por iteração, em `bf16`):**
   Em vez de fazer uma SVD exata (caríssima), o `Muon` aplica `5` iterações polinomiais de *Newton-Schulz* sobre $U_t / \|U_t\|_F$, aproximando o fator polar $O_t = U V^\top$ de modo que os valores singulares relevantes fiquem concentrados próximos de `1` (sem exigir igualdade exata a `1`).
   - *Analogia do equalizador:* se no gradiente bruto 2 direções gritam no volume `100` e 500 direções sutis falam no volume `2`, o `Muon` nivela todas as direções úteis para o mesmo volume — a camada aprende o "grosso" e os detalhes finos ao mesmo tempo.
3. **Calibração automática de escala (`adjust_lr_fn="match_rms_adamw"`):**
   Usando a fórmula da Moonshot/Kimi (*"Muon is Scalable for LLM Training"*), o `torch.optim.Muon` nativo do PyTorch escala cada atualização retangular por $0{,}2 \cdot \sqrt{\max(m, n)}$ para que a norma RMS do passo case com a do `AdamW`, mantendo o mesmo `weight_decay = 0,1`.

---

## 2. Por que Híbrido (`Muon + AdamW`) e Não `Muon` em Tudo?

Ortogonalizar uma matriz faz sentido quando ela é uma **transformação linear densa** (onde linhas e colunas misturam o espaço vetorial inteiro). Não faz sentido em dois casos:

| Grupo (`split_muon_adam_params`) | Exemplos na `Khaos-v2` | Otimizador | `weight_decay` | Por quê? |
| :--- | :--- | :---: | :---: | :--- |
| **`muon_params`** | `q/k/v/o_proj`, `gate/up/down_proj`, `count_fusion.{val_proj, key_proj}` | **`torch.optim.Muon`** | `0,1` | Matrizes 2D de transformação linear interna |
| **`adam_decay`** | `embed_tokens` / `lm_head` (*deduplicado por `id(p)` no weight tying*) | **`torch.optim.AdamW`** | `0,1` | Tabela de consulta por token — ortogonalizar o embedding de `"def"` contra `"abacaxi"` mistura tokens independentes |
| **`adam_no_decay`** | Todos os `RMSNorm`, `conf_weight`, `conf_bias` (tensores 1D/0D) | **`torch.optim.AdamW`** | `0,0` | Não são matrizes 2D e não devem sofrer decaimento para zero |

### Por que deduplicar por `id(p)`?
Como `lm_head.weight` e `embed_tokens.weight` apontam para o **mesmo tensor em memória** (*weight tying*), `split_muon_adam_params` controla um conjunto `seen: set[int]` de `id(p)` garantindo que a tabela de embeddings entre **exatamente uma vez** no `AdamW` (verificado em [`tests/v2/test_muon.py`](../../tests/v2/test_muon.py)).

---

## 3. Por que Mudamos o Learning Rate (e por que ele muda com o tamanho do modelo)?

Quem acompanhou o `Khaos-v1` (`100M` com `AdamW` puro, [`docs/20-treino-1-config.md`](../20-treino-1-config.md)) lembra que usamos `max_lr = 6e-4` (e `1e-3` no baseline `22M`). Na `Khaos-v2` com `Muon`, o `LR` sobe bastante — mas **não é um número fixo mágico**: ele depende tanto do otimizador quanto da escala do modelo.

### 3.1 Por que o `Muon` aguenta (e precisa de) um `LR` bem maior que o `AdamW`?
- No **`AdamW`**, se você sobe o `LR` de `1e-3` para `6e-3`, aquelas poucas direções dominantes do gradiente dão passos gigantes e o treino oscila ou explode (`NaN`).
- No **`Muon`**, como toda matriz passa pela ortogonalização de Newton-Schulz, **nenhuma direção consegue estourar acima das outras** (o maior valor singular do passo fica travado em `~1`). Essa "tampa espectral" deixa o passo muito mais estável e permite subir o `LR` no `22M` de `1e-3` para **`6e-3`**, arrancando **`~0,05` nat extras** no mesmo orçamento de tokens!

### 3.2 Por que o `LR` precisa diminuir quando crescemos o modelo (`22M → 60M → 150M → 350M`)?
1. **Mais largura (`d_model`) e mais camadas (`L`):** quando dobramos largura e profundidade, mais termos se somam no fluxo residual e a curvatura da loss fica mais sensível. Além disso, o `match_rms_adamw` escala o passo por $\sqrt{\max(m, n)}$, que já cresce junto com `d_model` — logo, o `LR` base precisa cair suavemente para manter o tamanho efetivo da mudança nas ativações sob controle (princípio de escalonamento `μP` / *Maximal Update*).
2. **Mais passos totais de treino:** treinar `4B` tokens (`~50k` steps) exige passos individuais mais suaves do que `439M` tokens (`6.700` steps) para convergir bem na cauda do *cosine decay*.
3. **Separar `LR` do `Muon` e do `AdamW` (`adam_lr`):** no `22M` (`6.700` steps), usar `6e-3` nos dois funcionou; em `60M–350M` (`vocab = 32.768`), embeddings e `RMSNorm` no `AdamW` preferem um `LR` mais conservador (`~1e-3`), enquanto as matrizes 2D no `Muon` continuam aproveitando `LR` mais alto (`2e-3`–`4e-3`). Por isso `build_muon_hybrid_optimizers` e `set_optimizers_lr(..., adam_scale=...)` suportam taxas independentes desde o início.

### 3.3 Tabela de Referência de `LR` por Escala

| Escala | `d_model` / `L` | Orçamento | `Muon LR` (matrizes 2D) | `AdamW LR` (emb / norms) | Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `v1` (`100M`, `AdamW` puro) | `768` / `14` | `2,0B` tok | — | `6e-4` | Referência `v1` |
| Mini-Lab `22M–32M` | `384` / `10–16` | `439M` tok | **`6e-3`** | `6e-3` *(ou `1e-3`)* | ✅ Validado (3 seeds) |
| **`pilot_60m`** (`60,8M`) | `512` / `16` | `1,2B–1,5B` tok | **`4e-3`** *(ponto de partida)* | **`1,5e-3`** | 🎯 A validar no piloto |
| **`khaos_v2_150m`** (`152,2M`) | `768` / `20` | `3,0B–4,0B` tok | **`3e-3`** *(calibrado pelo 60M)* | **`1e-3`** | ⏳ Alvo principal local |
| **`khaos_v2_350m`** (`351,3M`) | `1.024` / `28` | `8,0B–12B` tok | **`2e-3`** | **`6e-4`** | ⏳ Escala futura |

*(Por que `Muon` padrão e não `Muon-Gate`? Em [`experiments/muon_gate/`](../../experiments/muon_gate/README.md) e no Bloco 2A, o `Muon-Gate` só trouxe vantagem clara em arquiteturas recorrentes/ruidosas como `looped` e `depth_rnn`, empatando na prática com o `Muon` padrão em backbones densos com um leve custo extra de tempo. Para manter a `Khaos-v2` enxuta e 100% nativa no PyTorch, padronizamos `torch.optim.Muon`.)*

---

## 4. Como Usar no Loop de Treino da `Khaos-v2`

```python
from khaos_core.optim import build_muon_hybrid_optimizers, get_cosine_lr, set_optimizers_lr

# Exemplo para o piloto 60M (Muon 4e-3 nas matrizes 2D, AdamW 1.5e-3 nos embeddings/normas)
muon_lr = 4e-3
adam_scale = 1.5e-3 / muon_lr
optimizers, part = build_muon_hybrid_optimizers(
    model, lr=muon_lr, adam_lr=1.5e-3, weight_decay=0.1
)
print(f"Muon: {part.muon_params:,} params | AdamW: {part.adam_decay_params + part.adam_no_decay_params:,}")

# A cada passo do loop:
lr = get_cosine_lr(
    step,
    max_lr=muon_lr,
    min_lr=muon_lr * 0.1,
    warmup_steps=warmup_steps,
    max_steps=max_steps,
)
set_optimizers_lr(optimizers, lr, adam_scale=adam_scale)
for opt in optimizers:
    opt.step()
    opt.zero_grad(set_to_none=True)
```
