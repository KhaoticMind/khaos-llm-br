# Subcapítulo 11c — Script CLI de Pré-Treinamento (`pretrain.py`)

- **Arquivo produtivo:** [`scripts/v2/pretrain.py`](../../scripts/v2/pretrain.py)
- **Módulos acionados:** [`src/khaos_v2/train/config.py`](../../src/khaos_v2/train/config.py) e [`src/khaos_v2/train/trainer.py`](../../src/khaos_v2/train/trainer.py)
- **Capítulo pai:** [`11-pretreino-v2.md`](11-pretreino-v2.md)

---

## 1. Uso e Comandos Principais

```bash
# 1) Smoke test real em GPU (200 steps ≈ 13,1M tokens, valida VRAM, tok/s, FP8, Muon e COUNT)
.venv/bin/python -u scripts/v2/pretrain.py \
  --profile pilot_60m \
  --max-steps 200 \
  --warmup-steps 20 \
  --log-interval 20 \
  --eval-interval 100 \
  --eval-domain-interval 200 \
  --sample-interval 200 \
  --save-interval 200 \
  --output-dir outputs/pretrain/pilot_60m_smoke

# 2) Pré-treino oficial do piloto 60M (1,5B tokens ≈ 22.888 steps)
.venv/bin/python -u scripts/v2/pretrain.py --profile pilot_60m

# 3) Pré-treino oficial do Khaos-v2.0-150M (3,187B–3,5B tokens, ctx=2048)
.venv/bin/python -u scripts/v2/pretrain.py --profile khaos_v2_150m

# 4) Retomada de checkpoint
.venv/bin/python -u scripts/v2/pretrain.py \
  --profile pilot_60m \
  --resume outputs/pretrain/pilot_60m/latest.pt
```

---

## 2. Flags de Controle e Ablação

| Flag | Padrão | Função |
| :--- | :--- | :--- |
| `--profile` | `pilot_60m` | Escolhe `pilot_60m`, `khaos_v2_150m` ou `khaos_v2_350m`. |
| `--max-steps` / `--target-tokens` | *(do perfil)* | Sobrescreve o orçamento total de treino. |
| `--micro-batch-size` / `--grad-accum-steps` | `16/4` (`60M`), `8/4` (`150M`) | Ajusta memória VRAM mantendo ou alterando `tokens_per_step`. |
| `--muon-lr` / `--adam-lr` | *(do perfil)* | Sobrescreve as taxas de aprendizado independentes. |
| `--no-fp8` / `--no-compile` / `--no-count` | `False` | Chaves limpas para diagnóstico ou ablação controlada. |
| `--resume` / `--stop-at-step` | `None` | Retomada atômica de checkpoint ou parada programada. |

---

## 3. Resultados Reais do Smoke Test GPU (`pilot_60m`, `200` steps)

Executado na **RTX 5060 Ti (16 GB)** sobre os artefatos definitivos (`data/shards/v2/train.bin`, `3,187B` tokens, `fp=47a2da0a092f` + `outputs/count_tables/v2/fold_0..3.npz` + `full.npz`):

| Métrica | Valor observado (`pilot_60m`, `200` steps = `13,1M` tok) |
| :--- | :--- |
| **Parâmetros / `FP8` / `Muon`** | `60.837.890` params · `112` Linears em `FP8 tensorwise` · `114` matrizes no `Muon` · `1` embedding no `AdamW` |
| **VRAM pico** | **`6.853 MiB` (`6,69 GiB` / `16 GiB`)** |
| **Throughput sustentado** | **`81,9k tok/s`** estáveis (`~5h15m` estimados para `1,5B` tokens / `22.888` steps) |
| **Espera da fila `COUNT` (`qwait`)** | **`0,16 ms`** (zero gargalo de CPU/lookup) |
| **Estabilidade numérica** | `train_loss`: `10,487 → 4,287` · `grad_norm`: `7,68 → 0,29` (zero *spikes*, zero `NaN`) |
| **Validação `val.bin` (step 200)** | **`val_on = 4,3459` (`PPL 77,16`)** vs. `val_off = 5,3129` (`PPL 202,94`) vs. `val_shuffled = 6,8974` (`PPL 989,73`) |
| **Validação por domínio (`on`, step 200)** | `pt_general = 4,628` · `pt_scielo = 4,668` · **`python = 3,582`** · `en_tech = 5,063` |
| **Telemetria do `CountFusionModule`** | `alpha_mean = 0,996` · `conf_weight = 0,624` · `conf_bias = -0,872` · `hit_rate = 100,0%` |

---

## 4. Resultados Reais do Pré-Treino Oficial (`pilot_60m`, `1,5B` tokens)

Concluído na **RTX 5060 Ti (16 GB)** sem nenhuma interrupção, *spike* ou `NaN` (`outputs/pretrain/pilot_60m/`, `22.888` passos = `1.499.987.968` tokens; `train_fingerprint = 47a2da0a092f7cf3bfbebf1817c119cb`):

| Métrica | Valor observado (`pilot_60m`, `22.888` steps = `1,50B` tok) |
| :--- | :--- |
| **Tempo total / Throughput** | **`5h12m` (`18.718,4 s`)** · **`81,7k tok/s`** constantes do início ao fim |
| **VRAM pico / Fila `COUNT`** | **`7.883,1 MiB` (`7,70 GiB` / `16 GiB`)** · `qwait = 0,23 ms` |
| **Estabilidade numérica** | `grad_norm ≈ 0,30–0,34` · `lr_muon: 4e-3 → 4e-4` · `lr_adam: 1,5e-3 → 1,5e-4` |
| **Validação global `val.bin` (`COUNT=ON`)** | **`2,6922` (`PPL 14,764`)** *(melhor marca empatada em `step 22.500` e `22.888`)* |
| **Validação global `val.bin` (`COUNT=OFF`)** | **`2,7752` (`PPL 16,041`)** — ganho líquido do cartucho: **`-0,0830` nat (`-8,0%` PPL)** |
| **Validação causal embaralhada (`val_shuffled`)** | **`3,2152` (`PPL 24,908`)** — degradação de **`+0,5230` nat**, provando uso real e causal da memória |
| **Validação por domínio (`COUNT=ON`)** | `pt_general = 3,0164` (`PPL 20,42`) · `pt_scielo = 2,8976` (`PPL 18,13`) · **`python = 1,6912` (`PPL 5,43`)** · `en_tech = 3,2943` (`PPL 26,96`) |
| **Telemetria final do gate `α`** | `alpha_mean`: `0,992` (`s500`) → `0,861` (`s4000`) → `0,484` (`s16500`) → **`0,3589`** (`s22888`), refletindo a transição natural de "muleta estatística inicial" para "memória seletiva complementar" (`conf_weight = -0,940`, `conf_bias = +0,287`) |

> **Nota sobre `best.pt` vs. `latest.pt`:** `step 22.500` e `step 22.888` empataram em `val_on = 2,6922` (critério estrito `<` manteve `best.pt` em `step 22.500` = `1.474,6M` tokens; `latest.pt` contém o passo final `22.888` = `1.500,0M` tokens). Os resultados nos 10 benchmarks públicos (4 degraus) constam no [Subcapítulo 11e](11e-script-eval-pilot.md).
