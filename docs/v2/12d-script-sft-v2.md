# Subcapítulo 12d — Script CLI de SFT (`scripts/v2/sft.py`)

- **Arquivo produtivo:** [`scripts/v2/sft.py`](../../scripts/v2/sft.py)
- **Módulos acionados:** [`src/khaos_core/sft/`](../../src/khaos_core/sft/__init__.py) e [`src/khaos_v2/train/sft_trainer.py`](../../src/khaos_v2/train/sft_trainer.py)
- **Capítulo pai:** [`12-sft-e-grpo-v2.md`](12-sft-e-grpo-v2.md)

---

## 1. Comandos Principais

```bash
# 1) Smoke test rápido em GPU (2.000 conversas × 1 época, < 1 min)
.venv/bin/python -u scripts/v2/sft.py \
  --base-checkpoint outputs/pretrain/pilot_60m/best.pt \
  --inputs data/raw/gigaverbo-v2-sft/rewriting/train-00000-of-00001.parquet \
  --max-examples 2000 --epochs 1 --eval-interval 50 \
  --output-dir outputs/sft/pilot_60m_smoke

# 2) Estágio 12.1 — SFT GigaVerbo balanceado no pilot_60m (60k conversas × 2 épocas)
.venv/bin/python -u scripts/v2/sft.py \
  --base-checkpoint outputs/pretrain/pilot_60m/best.pt \
  --output-dir outputs/sft/pilot_60m_gv

# 3) Estágio 12.2 — SFT misto (GigaVerbo + JSONL sintético verificado com `<|think|>`)
.venv/bin/python -u scripts/v2/sft.py \
  --base-checkpoint outputs/pretrain/pilot_60m/best.pt \
  --inputs data/raw/gigaverbo-v2-sft/general/train-00000-of-00003.parquet \
           data/sft/v2/synth_verified.jsonl \
  --max-per-file 25000 35000 \
  --output-dir outputs/sft/pilot_60m_v2_think
```

---

## 2. Resultados Reais (Estágio 12.1 — `pilot_60m_gv`, `60k` conversas × `2` épocas)

Executado na **RTX 5060 Ti** (`outputs/sft/pilot_60m_gv/`, `bf16 + COUNT=ON`, `58.800` treino / `1.200` val, `14` conversas contaminadas bloqueadas pelos `1,64M` 13-gramas):

- **Duração / VRAM / Throughput:** **`22m 04s` (`1.324,5 s`)** · **`8.343 MiB` VRAM pico** · `~38,5k tok/s`
- **Curva de validação SFT (`COUNT=ON` vs. `OFF`):**
  - Step `0` (Base): `val_sft_on = 2,6899` (`PPL 14,73`) | `val_sft_off = 2,7344`
  - Step `3.676` (Final, ép. `2/2`): **`val_sft_on = 2,1665` (`PPL 8,73`)** | **`val_sft_off = 2,2053`** (`Δ COUNT = -0,0388`)

### Comparativo Oficial nos 4 Degraus (`Base` vs. `SFT GigaVerbo`, `--preset full --chat`)

| Modelo | CALAME EM% ↑ | CALAME PPL ↓ | SciELO BPB ↓ | Python BPB ↓ | HellaSwag PMI% ↑ | ARC-PT PMI% ↑ | ASSIN2 PMI% ↑ | ENEM PMI% ↑ | BLUEX PMI% ↑ | MBPP `pass@1` *(n=50)* | Format PT% | RAG% | JSON% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pilot_60m` **Base** (`COUNT=ON`) | `43,64` | `17,98` | `0,9222` | `1,0256` | `29,20` | `25,38` | `50,00` | `21,00` | `21,00` | **`8,0%`** *(4/50)* | `3,33` | `0,0` | `0,0` |
| `pilot_60m` **SFT GV** (`COUNT=OFF`, chat) | `42,00` | `19,52` | `1,0380` | `1,1243` | `30,80` | `24,36` | `55,31` | `19,67` | `19,67` | `0,0%` *(0/50)* | `30,00` | `80,0` | `0,0` |
| **`pilot_60m` SFT GV (`COUNT=ON`, chat)** | `43,55` | **`17,34`** | `1,0073` | `1,0991` | **`31,80`** | **`25,73`** | **`53,15`** | `21,00` | `21,00` | `0,0%` *(0/50)* | **`30,00`** | **`80,0`** | `0,0` |

### Diagnóstico Científico do Estágio 12.1 (justifica diretamente os Estágios 12.2 e 12.3)

1. **Ganhos imediatos do SFT PT-BR puro:** **RAG saltou de `0% → 80%` (`8/10`)**, `Format PT` subiu `3,33% → 30,0%`, `HellaSwag-PT` bateu **`31,8%`** (`+2,6 pp`, recorde do repo), `ARC-PT` subiu para **`25,73%`**, `ASSIN2` subiu `+3,15 pp` (`raw acc 51,5% → 58,0%`) e `CALAME PPL` caiu de `17,98 → 17,34`.
2. **Efeito colateral mensurado (falta de código/JSON no SFT):** sem exemplos de Python e JSON no SFT, `MBPP pass@1` em modo `--chat` caiu de **`8,0% → 0,0%`** (`50/50` `SyntaxError` porque o modelo passou a responder em prosa/explicação PT-BR fora do formato esperado) e `JSON` ficou em **`0,0%`**. Além disso, em prompts abertos com temperatura baixa, ainda ocorre repetição de frases.
3. **`COUNT` preservado:** após o SFT, `COUNT=ON` segue superando `COUNT=OFF` em `CALAME (+1,55 pp EM / -11,2% PPL)`, `SciELO (-0,031 BPB)`, `Python (-0,025 BPB)`, `HellaSwag (+1,0 pp)`, `ARC-PT (+1,37 pp)`, `ENEM (+1,33 pp)` e `BLUEX (+1,33 pp)`.

Relatórios brutos: `outputs/eval/pilot_60m_sft/pilot60m_sft_gv_{on,off}_full_chat.json`.

