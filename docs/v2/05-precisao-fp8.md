# 05 — Precisão `FP8` Nativa (`src/khaos_core/optim/fp8.py`)

> **Por que este capítulo existe?** No `Khaos-v1` ([`docs/23-treino-4-trainer.md`](../23-treino-4-trainer.md)), treinamos tudo em `bf16` (*mixed precision* com pesos mestres em `fp32`). A RTX 5060 Ti (**Blackwell `sm_120`**) possui **Tensor Cores FP8 nativos**, que multiplicam matrizes em **8 bits** com quase o dobro do *throughput* teórico e menos memória de ativações. Aqui explicamos o que é `FP8`, como a escala `tensorwise` evita perda numérica e como o módulo produtivo [`src/khaos_core/optim/fp8.py`](../../src/khaos_core/optim/fp8.py) protege as camadas sensíveis da `Khaos-v2`.

- **Módulo produtivo:** [`src/khaos_core/optim/fp8.py`](../../src/khaos_core/optim/fp8.py) (re-exportado em [`src/khaos_core/optim/__init__.py`](../../src/khaos_core/optim/__init__.py))
- **Testes unitários:** [`tests/v2/test_fp8.py`](../../tests/v2/test_fp8.py)
- **Experimentos de origem:** [`experiments/train_fp8/README.md`](../../experiments/train_fp8/README.md) e [`experiments/train_nvfp4/README.md`](../../experiments/train_nvfp4/README.md)

---

## 1. O que é `FP8` (e por que existem dois formatos: `E4M3` e `E5M2`)?

Todo número de ponto flutuante divide seus bits em **sinal (S)**, **expoente (E)** (que define a *faixa* de quão grande ou pequeno o número pode ser) e **mantissa (M)** (que define a *precisão* de casas decimais):

| Formato | Layout (`S / E / M`) | Bytes | Papel no treinamento da `Khaos-v2` |
| :--- | :---: | :---: | :--- |
| **`fp32`** | `1 / 8 / 23` | `4 B` | Pesos mestres e estados do otimizador (`Muon`/`AdamW`) — precisão total |
| **`bf16`** | `1 / 8 / 7` | `2 B` | `embed_tokens`, `lm_head`, `count_fusion`, `RMSNorm`, `RoPE` e atenção `SDPA` |
| **`FP8 E4M3`** | `1 / 4 / 3` | **`1 B`** | ***Forward*** (ativações e pesos nas `Linear` dos blocos): mais mantissa (`3` bits) para precisão |
| **`FP8 E5M2`** | `1 / 5 / 2` | **`1 B`** | ***Backward*** (gradientes): mais expoente (`5` bits) para aguentar gradientes minúsculos sem zerar |

### Como não perder qualidade com apenas `256` valores por byte? (Escala `tensorwise`)
Em 8 bits, um tensor cru facilmente estouraria o teto (`448` em `E4M3`) ou viraria zero. A receita **`tensorwise`** do `torchao` resolve isso em três passos automáticos dentro de cada `Float8Linear`:
1. Mede o maior valor absoluto (`amax`) do tensor em `bf16`/`fp32`;
2. Calcula um **fator de escala dinâmico** $s = \text{FP8\_MAX} / \text{amax}$ e converte o tensor multiplicado por $s$ para `FP8`;
3. Executa a multiplicação de matriz (`GEMM`) nos Tensor Cores FP8 da GPU e **desfaz a escala** ($1 / (s_A \cdot s_B)$) devolvendo o resultado em `bf16`.

O peso mestre continua em `fp32` o tempo todo — `FP8` atua **apenas na multiplicação de matrizes**, nunca destruindo a cópia mestre do checkpoint!

---

## 2. O Filtro de Segurança (`is_fp8_eligible`): O Que Entra e O Que Fica Fora

Na `Khaos-v2`, **não** convertemos cegamente todas as `nn.Linear`. O módulo [`fp8.py`](../../src/khaos_core/optim/fp8.py) aplica três guardas explícitas (`DEFAULT_FP8_BLOCKLIST` + alinhamento):

| Camada | Entra em `FP8`? | Motivo técnico |
| :--- | :---: | :--- |
| **`q_proj`, `k_proj`, `v_proj`, `o_proj`** | ✅ Sim (`Float8Linear`) | Matrizes densas dos blocos Transformer — alto ganho de `tok/s` e VRAM |
| **`gate_proj`, `up_proj`, `down_proj`** | ✅ Sim (`Float8Linear`) | Onde moram ~`66%` dos FLOPs do modelo |
| **`lm_head`** (*tied* com `embed_tokens`) | ❌ **Não (`bf16`)** | Preserva o compartilhamento de pesos (`weight tying`) e evita ruído nos `32.768` logits do `softmax` |
| **`count_fusion` (`val_proj`, `key_proj`)** | ❌ **Não (`bf16`)** | `val_proj` nasce com inicialização muito pequena (`std = 0,005`) e `key_proj` alimenta o *gate* sigmoide; o custo de mantê-las em `bf16` é irrelevante (`< 1%` dos FLOPs) e evita instabilidade |
| **Qualquer `Linear` com `in` ou `out % 16 != 0`** | ❌ **Não (`bf16`)** | Tensor Cores FP8 exigem dimensões múltiplas de `16` |

---

## 3. Evidência do Mini-Lab (e por que `NVFP4` ficou de fora)

Nos controles do Mini-Lab `22M` (RTX 5060 Ti, mesmos `439,1M` tokens e `seed = 42`):
- **`train_fp8` (`tensorwise`) vs. `baseline` (`bf16`):** **`+16,3%` mais rápido** (`190,9k` vs. `164,2k tok/s`), **`−14,2%` menos VRAM** (`3,44` vs. `4,01 GiB`), com empate prático em `val_loss` (`3,2616` vs. `3,2576`) → `Score = 104,03`.
- **Combinado com `Muon` (`muon_fp8`):** `183,4k tok/s`, `3,38 GiB` VRAM e **`Score = 111,45`** (campeão de eficiência).
- **Por que NÃO usamos `NVFP4` (4 bits)?** Em [`experiments/train_nvfp4/`](../../experiments/train_nvfp4/README.md), o treino em 4 bits perdeu qualidade (`+0,077` nat sobre `muon_fp8`) e rodou **mais devagar** (`107,2k` vs. `183,4k tok/s`) nessa faixa de tamanho de matriz.

---

## 4. Como Usar no Código Produtivo

```python
from khaos_core.optim import apply_fp8_training

report = apply_fp8_training(model, recipe="tensorwise")
print(f"FP8 ativo em {report.num_converted} camadas; {report.num_skipped} preservadas em bf16.")
```

- `apply_fp8_training` devolve um `FP8ConversionReport` imutável com `converted_names` e `skipped_names` para registro automático nos logs e checkpoints.
- **Restrição de hardware (`torch._scaled_mm`):** além de `in_features` e `out_features` serem múltiplos de `16`, a dimensão achatada de tokens do lote (`B * T`) durante *forward/backward* FP8 em CUDA também deve ser múltipla de `16` (naturalmente satisfeita em pré-treino com `T = 1024` ou `2048`).
- Validado pelos testes em [`tests/v2/test_fp8.py`](../../tests/v2/test_fp8.py) e pelo passo real em CUDA sobre `pilot_60m` em [`tests/v2/test_khaos_v2_model.py`](../../tests/v2/test_khaos_v2_model.py).
