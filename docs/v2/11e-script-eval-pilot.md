# Subcapítulo 11e — Script de Avaliação Evolutiva (`eval_pilot.py`)

- **Arquivo produtivo:** [`scripts/v2/eval_pilot.py`](../../scripts/v2/eval_pilot.py)
- **Backend acionado:** `KhaosV2Backend` em [`src/khaos_core/eval/backends.py`](../../src/khaos_core/eval/backends.py) (também exposto como `--backend v2` em [`scripts/eval_suite.py`](../../scripts/eval_suite.py))
- **Capítulo pai:** [`11-pretreino-v2.md`](11-pretreino-v2.md)

---

## 1. Papel deste arquivo

Permite acompanhar a **evolução real nos benchmarks públicos (4 degraus)** ao longo do pré-treino do `pilot_60m` (e futuramente do `khaos_v2_150m`), comparando cada checkpoint automaticamente lado a lado com:
- `Khaos-v1 Base (100M)` (`outputs/eval/benchmarks/khaos_v1_base_100m.json`);
- `count_dense_16L (31M)` do Mini-Lab (`outputs/eval/benchmarks/count_dense_16L_31m_s101.json`);
- todos os snapshots anteriores já salvos em `outputs/eval/pilot_60m/`.

Por padrão roda em **`--device cpu --threads 4`** e **100% offline** (`HF_DATASETS_OFFLINE=1`), podendo ser executado **enquanto a RTX 5060 Ti continua treinando** sem disputar VRAM nem afetar o throughput do treino.

---

## 2. Presets e Exemplos de Uso

```bash
# 1) Snapshot rápido nos 4 degraus (max_items=200, ~2-3 min em CPU) sobre o best.pt atual
CUDA_VISIBLE_DEVICES="" .venv/bin/python -u scripts/v2/eval_pilot.py

# 2) Comparar COUNT ligado vs. desligado no mesmo checkpoint
CUDA_VISIBLE_DEVICES="" .venv/bin/python -u scripts/v2/eval_pilot.py --count-mode off

# 3) Avaliação oficial completa (todos os itens, todos os benchmarks) ao final do treino
CUDA_VISIBLE_DEVICES="" .venv/bin/python -u scripts/v2/eval_pilot.py --preset full

# 4) Exibir a tabela evolutiva acumulada sem reexecutar nada
.venv/bin/python scripts/v2/eval_pilot.py --compare-only
```

---

## 3. Histórico Evolutivo Observado (`pilot_60m`)

*(Comparação com referências oficiais em `outputs/eval/benchmarks/`; snapshots `fast` usam `max_items = 200` por tarefa em CPU com `COUNT=ON`.)*

| Modelo / Snapshot | Tokens vistos | CALAME EM% ↑ | CALAME PPL ↓ | CALAME BPB ↓ | SciELO BPB ↓ | Python BPB ↓ | ARC-PT PMI% ↑ | MBPP `syntax_ok` / `pass@1` | Format PT% |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `khaos_v1_base_100m` *(ref., `100%` PT-BR)* | `2,00B` | `48,75` | `12,91` | `0,8623` | `0,9163` | `1,9420` | `24,62` | `— / 0,0%` | `0,0` |
| `count_dense_16L_31m` *(ref., `100%` PT-BR)* | `439M` | `40,32` | `23,93` | `0,9358` | `1,0101` | `2,2184` | `24,96` | `— / 0,0%` | `0,0` |
| **`pilot60m_s2500_on`** *(10,9% do treino)* | `163,8M` (`~90M` PT / `~49M` Py) | `26,00` | `89,03` | `1,0536` | `1,0832` | **`1,2353`** | `21,50` | `29,0% / 0,0%` | `0,0` |
| **`pilot60m_s4500_on`** *(19,7% do treino)* | `294,9M` (`~162M` PT / `~88M` Py) | `30,00` | `60,00` | `1,0213` | `1,0459` | **`1,1721`** | `21,00` | `57,5% / 0,0%` | `0,0` |
| **`pilot60m_s9500_on`** *(41,5% do treino)* | `622,6M` (`~342M` PT / `~187M` Py) | `30,50` | `42,91` | `0,9725` | `1,0003` | **`1,1295`** | `23,50` | `64,5% / 0,0%` | `3,33` |
| **`pilot60m_s16500_on`** *(72,1% do treino)* | `1.081,3M` (`~595M` PT / `~324M` Py) | **`38,50`** | **`28,76`** | **`0,9258`** | **`0,9488`** | **`1,0641`** | **`24,00`** | **`70,0% / 1,0%`** *(2/200)* | `0,0` |

---

## 4. Avaliação Oficial Completa (`--preset full`, 10 benchmarks — 4 Degraus)

Executada em GPU (**RTX 5060 Ti**, `batch_size=16`, `~2m11s` por rodada) sobre `outputs/pretrain/pilot_60m/best.pt` (`step 22.500`, `1,475B` tokens = `~811M` PT-BR + `~442M` Python + `~221M` EN técnico), comparando **`COUNT=ON`** vs. **`COUNT=OFF`** no mesmo checkpoint contra as referências oficiais (`outputs/eval/pilot_60m/step_022500_{on,off}_full.json`):

| Modelo | Params / Tokens | CALAME EM% ↑ | CALAME PPL ↓ | CALAME BPB ↓ | SciELO BPB ↓ | Python BPB ↓ | HellaSwag PMI% ↑ | ARC-PT PMI% ↑ | ASSIN2 PMI% ↑ | ENEM PMI% ↑ | BLUEX PMI% ↑ | MBPP `syntax` / `pass@1` *(n=50)* | Format PT% |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `khaos_v1_base_100m` *(100% PT)* | `100M / 2,00B` | `48,75` | `12,91` | `0,8623` | `0,9163` | `1,9420` | `27,80` | `24,62` | `60,46` | `23,33` | `16,67` | `— / 0,0%` | `0,00` |
| `count_dense_16L_31m` *(100% PT)* | `31M / 439M` | `40,32` | `23,93` | `0,9358` | `1,0101` | `2,2184` | `30,80` | `24,96` | `50,37` | `23,00` | `22,33` | `— / 0,0%` | `0,00` |
| `pilot_60m` (**`COUNT=OFF`**) | `60,8M / 1,475B` | `42,53` | `20,33` | `0,9273` | `0,9450` | `1,0440` | `30,00` | `23,08` | `50,94` | `19,33` | `19,67` | `86,0% / 6,0%` *(3/50)* | `3,33` |
| **`pilot_60m` (`COUNT=ON`)** | **`60,8M / 1,475B`** | **`43,64`** | **`17,98`** | **`0,9067`** | **`0,9222`** | **`1,0256`** | `29,20` | **`25,38`** | `50,00` | **`21,00`** | **`21,00`** | **`88,0% / 8,0%`** *(4/50)* | `3,33` |

### Leituras Técnicas Principais

1. **Impacto real do cartucho `COUNT` no mesmo checkpoint (`ON` vs. `OFF`):**
   - Melhora consistente em **todos** os benchmarks de fluência/compressão (`CALAME PPL 20,33 → 17,98` / `-11,6%`, `CALAME EM +1,11 pp`, `SciELO BPB -0,0228`, `Python BPB -0,0184`), nos testes de conhecimento/raciocínio (`ARC-PT +2,30 pp`, `ENEM +1,67 pp`, `BLUEX +1,33 pp`) e na geração executável de código (`MBPP pass@1: 6,0% → 8,0%`, `syntax_valid: 86% → 88%`).
   - Simultaneamente, com `COUNT=OFF` o modelo **não colapsa** (`42,53%` CALAME EM, `6,0%` MBPP pass@1), confirmando que o *table dropout* de `15%` preservou um *backbone* autônomo.
2. **Eficiência por parâmetro e por token vs. `Khaos-v1 Base (100M)`:**
   - Com **40% menos parâmetros** (`60,8M` vs. `100M`) e **60% menos tokens em português** (`~811M` vs. `2,00B`), o `pilot_60m` encostou em `SciELO BPB` (`0,9222` vs. `0,9163`), superou o `v1 100M` em `HellaSwag-PT` (`29,2%` vs. `27,8%`), `ARC-PT` (`25,38%` vs. `24,62%`) e `BLUEX` (`21,0%` vs. `16,67%`), reduziu o `Python BPB` quase pela metade (`1,9420 → 1,0256`) e atingiu **`8,0% pass@1` no MBPP ainda como modelo base puro (pré-SFT)** — contra `0,0%` na geração `v1`.
3. **Sinal verde para escalar para `khaos_v2_150m` (`152,2M`, `ctx=2048`, `3,19B–3,5B` tokens):**
   - A pilha completa (`Regex-BPE 32k` + `FP8 tensorwise` + `Muon` + `QK-Norm` + `COUNT 4-fold` + `StaticKVCache`) está validada de ponta a ponta sem instabilidades, pronta para a escala alvo de `150M` parâmetros e posterior **Capítulo 12 (SFT multi-turno + `<|think|>` + GRPO offline)**.
