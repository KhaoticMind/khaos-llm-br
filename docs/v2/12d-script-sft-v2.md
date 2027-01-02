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

---

## 3. Resultados Reais (Estágio 12.2 — Evolução `SFT Misto A` → `SFT Misto v2.1`)

Aplicando as melhorias descobertas na auditoria do Lote A (**`52` fraseamentos distintos** por trilha, `60%` JSONs completos / `40%` com `null`, nova trilha **`python_spec`** com assinatura + exemplo, nova trilha **`constraints`** e `50/50` direto vs. `<|think|>` curto — `2.484` conversas `Qwen4` + `54` `Muse 1.5`), treinamos `outputs/sft/pilot_60m_v2_synthB` (`6k` GV + `2×` sintético v2.1 = `10.850` treino / `170` val estratificado, `2` épocas, **`3m 59s`** na RTX 5060 Ti, `val_sft_on: 2,5714 → 2,0421`):

| Modelo (`pilot_60m`) | CALAME EM% ↑ | CALAME PPL ↓ | SciELO BPB ↓ | Python BPB ↓ | HellaSwag PMI% ↑ | ARC-PT PMI% ↑ | ASSIN2 PMI% ↑ | MBPP `syntax` / `pass@1` | Format PT% | JSON Válido / Exato | RAG% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: |
| **Base** (`COUNT=ON`) | `43,64` | `17,98` | `0,9222` | `1,0256` | `29,20` | `25,38` | `50,00` | `88% / 8,0%` *(base)* | `3,33` | `0% / 0%` | `0,0` |
| **SFT GV** (`60k`, `ON`, chat) | `43,55` | `17,34` | `1,0073` | `1,0991` | **`31,80`** | `25,73` | `53,15` | `0% / 0,0%` | `30,00` | `0% / 0%` | **`80,0`** |
| **SFT Misto A** (`1` tpl, `ON`, chat) | `43,26` | **`17,26`** | `0,9753` | `1,0709` | `30,20` | **`26,32`** | `52,98` | `0% / 0,0%` | `26,67` | `0% / 0%` | `70,0` |
| **SFT Misto v2.1** (`52` tpl, `ON`, chat) | `43,11` | `17,88` | **`0,9671`** | `1,0879` | `30,80` | `25,81` | `54,86` | `86% / 2,0%` *(1/50)* | `43,33` | `80% / 50%` | `70,0` |
| **SFT Misto v2.1** (`52` tpl, `OFF`, chat) | `41,18` | `19,91` | `0,9917` | `1,1124` | `29,20` | `25,73` | **`60,54`** | **`90% / 4,0%`** *(2/50)* | **`50,00`** | **`100% / 60%`** | **`80,0`** |

### Principais Achados Científicos

1. **Validação direta da diversidade de fraseamento (`52` templates):** `JSON válido` saltou de **`0% → 80%` (`ON`) / `100%` (`OFF`)**, `JSON exato` de **`0% → 50%` (`ON`) / `60%` (`OFF`)**, e `Format PT` geral subiu para **`43,3%–50,0%`** (`overall_format_pct = 70%–80%`).
2. **Recuperação do modo código em chat (`python_spec`):** `MBPP syntax_valid` saltou de **`0% → 86%–90%`** e `pass@1` voltou a pontuar em modo chat (`2%–4%`), habilitando contraste real para o **GRPO Offline** (Estágio 12.3).
3. **Efeito do cartucho `COUNT` em geração rígida (`ON` vs. `OFF`):** `COUNT=ON` segue claramente superior nos Degraus 1 e 2 (`CALAME PPL 17,88 vs. 19,91`, `SciELO -0,025`, `Python BPB -0,025`, `HellaSwag +1,6 pp`), mas na geração estrita de `JSON`/`MBPP` em chat o cartucho de pré-treino introduz leve viés de prosa (`OFF` superou `ON` em `JSON` e `MBPP`) — algo que o **GRPO Offline com `COUNT=ON`** pode ensinar o *gate* `α` a calibrar!


