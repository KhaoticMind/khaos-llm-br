# Mini-Lab `~22M` — Experimentos Arquiteturais Controlados (`experiments/`)

Bancada rápida e cientificamente controlada para testar ideias arquiteturais de 2024–2026 na **RTX 5060 Ti (16 GB)** antes de escalar para uma futura `v2`!

## 1. Contrato de Comparação Justa (`experiments/common.py`)

Todos os experimentos abaixo compartilham **exatamente** as mesmas condições:
- **Base de arquitetura:** `hidden_size = 384`, `intermediate_size = 1.024`, `10` camadas físicas, `6 Q / 2 KV` (`head_dim = 64`), `vocab_size = 16.384`, `max_seq_len = 1.024` → **`22.028.160` parâmetros (`22,03M`)**.
- **Orçamento fixo de dados:** **`6.700` steps** × `65.536` tok/step = **`439,1M` tokens** (~`20×` Chinchilla) sobre os mesmos `train.bin` e `val.bin` da `v1.0.0`.
- **Mesma `seed = 42`**, mesmo otimizador (`AdamW`, `max_lr = 1e-3`, warmup `200`, cosine decay até `1e-4`), e avaliação sempre nos **mesmos lotes fixos** de `val.bin`.
- Cada experimento salva `metrics.jsonl` e `summary.json` dentro de `experiments/<nome>/` (versionados no Git para auditoria), enquanto `best.pt` e `train.log` ficam em `checkpoints/experiments/<nome>/` (fora do Git).

---

## 2. Como calculamos o **Score do Mini-Lab** *(quanto maior, melhor)*

Para resumir **qualidade, velocidade e memória** em um único índice objetivo — onde o **`baseline` vale sempre `100,0`** e **`val_loss` manda no placar** — usamos `compute_khaos_score()` em [`experiments/common.py`](common.py):

```text
Score = 100
      × exp(val_loss_base − val_loss_exp) ^ 1.50    ← Qualidade (razão de perplexidade)
      × (tok_s_exp / tok_s_base)          ^ 0.20    ← Velocidade de treino
      × (vram_base / vram_exp)            ^ 0.10    ← Eficiência de VRAM
```

### Por que esses pesos (`1.50` / `0.20` / `0.10`)?
Em uma fórmula multiplicativa com expoentes, cada número é o **peso proporcional por variação de 1%**:
- **Qualidade (`1,50`):** melhorar `1%` na perplexidade (`≈ -0,01` no `val_loss`) soma **`+1,5%`** no Score — pesa **`7,5×` mais que velocidade** e **`15×` mais que VRAM**!
- **Velocidade (`0,20`):** acelerar `1%` no `tok/s` soma **`+0,2%`** no Score — recompensa otimizações reais (como `FP8`) e penaliza suavemente arquiteturas mais lentas (como `looped_k2`), mas **nunca** deixa um modelo mais rápido vencer se ele piorar muito a qualidade!
- **VRAM (`0,10`):** economizar `1%` de VRAM soma **`+0,1%`** no Score — atua como desempate leve sem punir injustamente arquiteturas que usam bem os 16 GB disponíveis.

---

## 3. Placar Vivo dos Experimentos

| # | Experimento | Pasta | Parâmetros | Camadas lógicas | `best_val_loss` | `val_ppl` | `BPB` | `tok/s` | VRAM | Tempo | **Score** |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | **Baseline Llama 22M** | [`baseline/`](baseline/run.py) | `22,03M` | `10` | **`3,2576`** | **`25,99`** | **`1,108`** | `164,2k` | `4,01 GiB` | `45,2 min` | **`100,00`** |
| **1** | **Treino `FP8` (`tensorwise`)** | [`train_fp8/`](train_fp8/README.md) | `22,03M` | `10` | `3,2616` | `26,09` | `1,110` | **`190,9k`** | **`3,44 GiB`** | **`39,3 min`** | `104,03` |
| **2** | **Looped `2 + 6×2 + 2` (`bf16`)** | [`looped/`](looped/README.md) | `22,03M` | `16` | `3,2113` | `24,81` | `1,093` | `114,0k` | `5,28 GiB` | `64,8 min` | `96,95` |
| **3** | **Looped `2 + 6×2 + 2` + `FP8`** | [`looped/`](looped/README.md) | `22,03M` | `16` | `3,2209` | `25,05` | `1,096` | `133,4k` | `4,38 GiB` | `56,0 min` | `100,47` |
| **4** | **Baseline + `Muon` (`bf16`)** | [`muon/`](muon/README.md) | `22,03M` | `10` | `3,2035` | `24,62` | `1,090` | `155,1k` | `3,95 GiB` | `47,5 min` | `107,38` |
| **5** | **Baseline + `Muon-Gate`** *(autoral, `bf16`)* | [`muon_gate/`](muon_gate/README.md) | `22,03M` | `10` | `3,2019` | `24,58` | `1,089` | `149,6k` | `3,95 GiB` | `49,3 min` | `106,87` |
| **6** | **Baseline + `Muon` + `FP8`** | [`muon/`](muon/README.md) | `22,03M` | `10` | `3,2115` | `24,82` | `1,093` | `183,4k` | **`3,38 GiB`** | `40,3 min` | **`111,45`** 🏆 |
| **7** | **Looped `k=2` + `Muon` + `FP8`** | [`looped/`](looped/README.md) | `22,03M` | `16` | **`3,1846`** 🥇 | **`24,16`** | **`1,084`** | `132,7k` | `4,32 GiB` | `55,7 min` | **`106,12`** |
| **8** | *Link direto `x0` (`a*x + b*x0`)* | `x0_skip/` | `22,03M` | `10` | *(fila)* | — | — | — | — | — | — |
| **9** | *Residual 2ª ordem (`L → L+1, L+2`)* | `residual_2nd/` | `22,03M` | `10` | *(fila)* | — | — | — | — | — | — |
| **10** | *Depth-wise RNN (GRU compartilhada)* | `depth_rnn/` | `~22,9M` | `10` | *(fila)* | — | — | — | — | — | — |
| **11** | *Treino `NVFP4` (4 bits nativo Blackwell)* | `train_nvfp4/` | `22,03M` | `10` | *(fila)* | — | — | — | — | — | — |
