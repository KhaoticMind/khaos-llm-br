# Capítulo 10 — Shards `memmap` Deduplicados e Tabelas `COUNT` 4-fold (`Khaos-v2`)

Este capítulo fecha a ponte entre os **dados crus em `.parquet`** (Cap. 03), o **tokenizador oficial `Regex-BPE 32.768`** (Cap. 04) e o **motor C++17 `COUNT`** (Cap. 07), produzindo os artefatos binários exatos que alimentam tanto o piloto **`pilot_60m`** quanto o modelo principal **`khaos_v2_150m`**.

> **Pré-requisito (`Khaos-v1`):** presumimos que você já conhece o pipeline de shards `uint16` da v1 ([`docs/10-etapa-3-shards.md`](../10-etapa-3-shards.md)), onde `train.bin` era gerado concatenando arquivos `.parquet` em ordem sequencial.

---

## 1. Por que o pipeline da `v1` não basta para a `Khaos-v2`?

Na `v1`, havia apenas um domínio (`PT-BR`) e nenhuma tabela de memória externa (`COUNT`). Na `v2`, introduzimos **três exigências estruturais novas** que quebrariam silenciosamente se simplesmente reaproveitássemos `scripts/prepare_shards.py`:

| Problema no pipeline da `v1` | Impacto real na `Khaos-v2` | Solução adotada na Etapa 10 |
| :--- | :--- | :--- |
| **Concatenação sequencial de fontes** (`[PT \| Python \| EN]`) | Como o `KFoldCountPrefetcher` divide `train.bin` em `K = 4` quadrantes contíguos (`fold_0..3`), um quadrante ficaria com **100% Python** e os outros com **100% PT-BR** — a tabela *out-of-fold* daquele quadrante teria **0% de cobertura em Python**! | **Interleaving proporcional contínuo** por déficit relativo de tokens (`55% PT-BR / 30% Python / 15% EN`), auditado em cada quartil (`fold_0..3`). |
| **Sobreposição parcial `train ↔ val` e benchmarks** | Na auditoria do Mini-Lab, `16/320` janelas *fresh* tinham trechos repetidos em `train.bin`; além disso, `codeparrot-clean` pode conter soluções copiadas do `MBPP`. | **Validação gerada primeiro** + **descontaminação de 13-gramas** contra todos os **7 benchmarks públicos** do manifesto *e* contra os splits de validação antes de gravar `train.bin`. |
| **Duplicatas exatas intra-corpus** | Arquivos `setup.py`, licenças ou artigos duplicados repetidos em múltiplos pontos de `train.bin` vazam entre os folds do `COUNT`. | **Deduplicação exata O(1)** com hash `BLAKE2b-64` por documento normalizado. |

---

## 2. Arquitetura do Pipeline de Dados da Etapa 10

```text
  Fontes abertas (Parquet zstd)           7 Benchmarks Públicos (cache HF offline)
  ┌───────────────────────────┐           ┌──────────────────────────────────────┐
  │ PT-BR (GigaVerbo, Wiki,   │           │ CALAME-PT, MBPP, ENEM, BLUEX,        │
  │        SciELO, BDTD)      │           │ ASSIN2, m_HellaSwag-PT, m_ARC-PT     │
  │ Python (codeparrot-clean) │           └──────────────────┬───────────────────┘
  │ EN técnico (fineweb-edu)  │                              │
  └─────────────┬─────────────┘                              ▼
                │                          [1] BenchmarkDecontaminator (13-gramas)
                │                              + âncoras de 7 palavras (Casa dos Pombos)
                ▼                                            │
  [2] Fatias DISJUNTAS (resolve_v2_splits)                   │
      ├──► Validação PRIMEIRO ───────────────────────────────┼──► val_{pt_general,pt_scielo,
      │      (caudas/shards exclusivos)                      │         python,en_tech}.bin
      │      └─► textos mantidos são indexados no ───────────┤    + val.bin (55/30/15)
      │          BenchmarkDecontaminator (ZERO leak!)        │
      │                                                      ▼
      └──► Treino (interleaving 55/30/15) ──► ExactDocDeduplicator + Decontaminator
                                              │
                                              ▼ (Regex-BPE 32.768 + <|end_of_text|>)
                                        data/shards/v2/train.bin (uint16 memmap)
                                              │
                      ┌───────────────────────┴───────────────────────┐
                      ▼                                               ▼
         fold_0.npz .. fold_3.npz                                 full.npz
         (cada um exclui 1/4 contíguo;                  (100% do train.bin; cartucho
          usados por pilot_60m e 150M)                   principal de avaliação/inferência)
```

---

## 3. Reaproveitamento Limpo entre `pilot_60m` e `khaos_v2_150m`

Um detalhe importante de engenharia: o `KFoldCountPrefetcher` (Cap. 07c) sorteia janelas aleatórias dentro dos `4` quadrantes de `train.bin` consultando sempre a tabela `fold_q.npz` que excluiu aquele quadrante inteiro.

Como `train.bin` mantém a mistura `55% PT-BR / 30% Python / 15% EN` uniforme nos quatro quartis:
- **`pilot_60m`** (`~1,2B–1,5B` tokens de treino) e **`khaos_v2_150m`** (`~3,5B` tokens de treino) compartilham **exatamente o mesmo `train.bin` e as mesmas 4 tabelas `fold_0..3.npz`**;
- não há vazamento *in-fold* em nenhum dos dois portes, e economizamos horas de pré-processamento e vários gigabytes de disco.

---

## 4. Subcapítulos (`1 arquivo produtivo ↔ 1 .md`)

| Subcapítulo | Arquivo produtivo | Papel no pipeline |
| :---: | :--- | :--- |
| **10a** | [`10a-modulo-dedup.md`](10a-modulo-dedup.md) → [`src/khaos_core/data/dedup.py`](../../src/khaos_core/data/dedup.py) | Deduplicação exata (`BLAKE2b-64`), descontaminação de 13-gramas acelerada por Casa dos Pombos e leitor offline dos 7 benchmarks. |
| **10b** | [`10b-modulo-shards-v2.md`](10b-modulo-shards-v2.md) → [`src/khaos_core/data/shards_v2.py`](../../src/khaos_core/data/shards_v2.py) | Resolução de fatias disjuntas, interleaving proporcional contínuo em 2 níveis e gravação `uint16` com auditoria por quartil. |
| **10c** | [`10c-script-prepare-shards.md`](10c-script-prepare-shards.md) → [`scripts/v2/prepare_shards.py`](../../scripts/v2/prepare_shards.py) | CLI executável que gera `data/shards/v2/{train,val,val_*}.bin`, `metadata.json` e faz smoke test `memmap`. |
| **10d** | [`10d-script-build-count-tables.md`](10d-script-build-count-tables.md) → [`scripts/v2/build_count_tables.py`](../../scripts/v2/build_count_tables.py) | CLI executável que gera `outputs/count_tables/v2/{fold_0..3,full}.npz` e diagnostica cobertura por domínio. |

---

## 5. Validação Automatizada

Todos os invariantes críticos (normalização de espaços, preservação de acentos em PT-BR, detecção de 13-gramas em todos os 14 deslocamentos possíveis, bloqueio de canário de validação injetado no treino, balanceamento `55/30/15` nos 4 quartis e integração com `CountTable.build`) são validados em [`tests/v2/test_shards_v2.py`](../../tests/v2/test_shards_v2.py).
