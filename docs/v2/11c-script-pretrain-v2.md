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
