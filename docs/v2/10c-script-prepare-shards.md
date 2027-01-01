# Subcapítulo 10c — Script CLI de Geração de Shards (`prepare_shards.py`)

- **Arquivo produtivo:** [`scripts/v2/prepare_shards.py`](../../scripts/v2/prepare_shards.py)
- **Módulos acionados:** [`src/khaos_core/data/shards_v2.py`](../../src/khaos_core/data/shards_v2.py) e [`src/khaos_core/data/dedup.py`](../../src/khaos_core/data/dedup.py)
- **Capítulo pai:** [`10-shards-e-tabela-count-v2.md`](10-shards-e-tabela-count-v2.md)

---

## 1. Responsabilidade

Ponto de entrada fino e reproduzível para gerar o conjunto oficial `data/shards/v2/` da **Khaos-v2**:
- `data/shards/v2/train.bin` — corpus de pré-treino `uint16` intercalado (`55% PT-BR / 30% Python / 15% EN`) e descontaminado;
- `data/shards/v2/val.bin` — validação combinada `55/30/15` para acompanhamento durante o treino;
- `data/shards/v2/val_pt_general.bin`, `val_pt_scielo.bin`, `val_python.bin`, `val_en_tech.bin` — splits por domínio para diagnóstico de regressão ou ganho isolado;
- `data/shards/v2/metadata.json` — registro completo de volumes, taxas de dedup/descontaminação e auditoria de balanceamento por quartil (`K = 4`).

Ao final da execução, o script executa automaticamente um **smoke test `np.memmap`** em todos os arquivos `.bin` gerados, verificando:
1. que nenhum arquivo está vazio;
2. que o maior ID de token está estritamente abaixo de `vocab_size = 32.768`;
3. que a decodificação dos primeiros `40` tokens é UTF-8 válido.

---

## 2. Uso e Flags Principais

```bash
# Smoke test rápido (2M tokens em /tmp)
.venv/bin/python -u scripts/v2/prepare_shards.py \
  --target-tokens 2000000 \
  --val-tokens-per-domain 200000 \
  --combined-val-tokens 400000 \
  --output-dir /tmp/shards_v2_smoke

# Geração oficial para piloto 60M + Khaos-v2.0-150M (até 3,5B tokens)
.venv/bin/python -u scripts/v2/prepare_shards.py \
  --target-tokens 3500000000 \
  --strict-benchmarks
```

| Flag | Padrão | Função |
| :--- | :--- | :--- |
| `--manifest` | `configs/v2/datasets_manifest.json` | Manifesto de fontes e pesos `55/30/15`. |
| `--tokenizer` | `outputs/tokenizers/khaos_v2_32k/tokenizer.json` | Tokenizador oficial `Regex-BPE 32.768`. |
| `--output-dir` | `data/shards/v2` | Pasta de saída (fora do git). |
| `--target-tokens` | `3_500_000_000` | Orçamento máximo de tokens em `train.bin`. |
| `--val-tokens-per-domain` | `2_000_000` | Tokens alvo em cada `val_<domínio>.bin`. |
| `--combined-val-tokens` | `4_000_000` | Tokens alvo em `val.bin`. |
| `--strict-benchmarks` | `False` | Aborta se algum dos 7 benchmarks do manifesto faltar no cache local. |
| `--allow-unbalanced-tail` | `False` | Desliga a parada imediata caso um grupo esgote antes do alvo. |

---

## 3. Resultados Reais da Execução Oficial (`data/shards/v2/metadata.json`)

Executado em `2027-01-01` com `--target-tokens 3500000000 --val-tokens-per-domain 2000000 --combined-val-tokens 4000000 --strict-benchmarks` (`1.898,6 s` totais ≈ `31 min 39 s`, `~1,70M tok/s` no `train.bin`):

### Volume e Mistura Real (`train.bin`)

- **Total gravado:** **`3.186.988.920` tokens (`3,187B` tokens, `6.078,7 MiB` = `5,94 GB` em `uint16`)**
  - A correção do filtro simétrico de licenças Python (`strip_python_comments_and_licenses`, pós-revisão do Codex) recuperou **`+725,3M` tokens limpos** frente à primeira rodada (`2,462B` → `3,187B`), levando o corpus a **`20,94` tokens/parâmetro** para o `khaos_v2_150m` (`152,2M`) em 1 única época.
- **Critério de parada:** `group_exhausted:python` (parou imediatamente ao esgotar o último shard de treino do `codeparrot-clean`, preservando a proporção `55 / 30 / 15` sem cauda desbalanceada).
- **Distribuição global:**
  - `pt_br`: **`1.752.553.192` tok (`54,99%`)** — `1.587.104` docs
  - `python`: **`956.077.577` tok (`30,00%`)** — `338.499` docs
  - `en_tech`: **`478.358.151` tok (`15,01%`)** — `415.480` docs

### Auditoria Exata de Balanceamento nos 4 Quartis (`K = 4` folds do `COUNT`)

| Quartil (`fold`) | Intervalo exato de tokens | Tokens | `pt_br` | `python` | `en_tech` |
| :---: | :---: | ---: | :---: | :---: | :---: |
| `fold_0` | `[0, 796.747.230)` | `796.747.230` | `55,00%` | `30,01%` | `14,99%` |
| `fold_1` | `[796.747.230, 1.593.494.460)` | `796.747.230` | `54,99%` | `30,02%` | `14,99%` |
| `fold_2` | `[1.593.494.460, 2.390.241.690)` | `796.747.230` | `55,00%` | `29,97%` | `15,04%` |
| `fold_3` | `[2.390.241.690, 3.186.988.920)` | `796.747.230` | `54,98%` | `30,00%` | `15,02%` |

*(Desvio máximo em qualquer quadrante real: `±0,04 pp` frente ao alvo `55 / 30 / 15`.)*

### Relatório de Deduplicação e Descontaminação

| Camada de filtro | Índice protegido | Docs bloqueados | Taxa | Quebra por grupo (`train`) |
| :--- | :--- | ---: | :---: | :--- |
| **Cópias exatas `val ↔ train`** | `4.515` docs protegidos de validação | `8` | `0,0003%` | `pt_br: 0`, `python: 7`, `en_tech: 1` |
| **Deduplicação exata intra-treino (`BLAKE2b-64`)** | `2.351.728` docs únicos vistos antes dos filtros seguintes | `2.539` | `0,108%` | `pt_br: 62`, `python: 2.110`, `en_tech: 367` |
| **7 Benchmarks públicos (`13`-gramas)** | `1.642.632` shingles (`75.486` entradas de 7 datasets) | `2.265` *(2.263 treino + 2 val)* | `0,096%` | `pt_br: 2.222`, `python: 24`, `en_tech: 17` |
| **Sobreposição `train ↔ val` (`32`-gramas, simétrico)** | `4.373.705` shingles (`4.510` docs de validação) | `8.382` | `0,357%` | `pt_br: 2.116`, `python: 5.604`, `en_tech: 662` |

### Splits de Validação (`val*.bin`)

| Arquivo | Tokens | Tamanho | Composição |
| :--- | ---: | :---: | :--- |
| `val.bin` | `4.000.000` | `7,63 MiB` | `46,69% pt_general` + `8,40% pt_scielo` + `29,96% python` + `14,95% en_tech` |
| `val_pt_general.bin` | `2.000.000` | `3,81 MiB` | `gigaverbo/train-00004` + `wiki/train-00005` (`1.820` docs efetivos) |
| `val_pt_scielo.bin` | `2.000.000` | `3,81 MiB` | Cauda final 20% do SciELO CC-BY (`252` docs efetivos) |
| `val_python.bin` | `2.000.000` | `3,81 MiB` | Último shard exclusivo (`shard-0050.parquet`, `642` docs efetivos) |
| `val_en_tech.bin` | `2.000.000` | `3,81 MiB` | Último shard exclusivo (`shard-0031.parquet`, `1.801` docs efetivos) |
