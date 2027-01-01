# Subcapítulo 10b — Módulo Gerador de Shards Estratificados (`shards_v2.py`)

- **Arquivo produtivo:** [`src/khaos_core/data/shards_v2.py`](../../src/khaos_core/data/shards_v2.py)
- **Testes unitários:** [`tests/v2/test_shards_v2.py`](../../tests/v2/test_shards_v2.py)
- **Capítulo pai:** [`10-shards-e-tabela-count-v2.md`](10-shards-e-tabela-count-v2.md)

---

## 1. Invariante #1: Separação Física Disjunta (`resolve_v2_splits`)

Antes de ler qualquer documento, `resolve_v2_splits()` mapeia cada fonte do manifesto em fatias explícitas `ParquetSlice(path, text_column, row_start, row_end)` garantindo que **nenhuma linha de nenhum `.parquet` participe simultaneamente do treino e da validação**:

| Fonte | Fatias de **Treino** (`train.bin`) | Fatias de **Validação** (`val_*.bin` + `val.bin`) |
| :--- | :--- | :--- |
| `pt_gigaverbo` | `train-00000..00002-of-00056.parquet` | `train-00004-of-00056.parquet` → `val_pt_general.bin` |
| `pt_wiki` | `train-00000..00004-of-00006.parquet` | `train-00005-of-00006.parquet` → `val_pt_general.bin` |
| `pt_scielo` | Primeiros `80%` das linhas (`max_fraction = 0.8`) | Últimos `20%` das linhas → `val_pt_scielo.bin` |
| `pt_bdtd` | `100%` dos 3 arquivos curados | *(apenas reforço acadêmico no treino)* |
| `python_codeparrot` | `shard-0000.parquet .. shard-(N-2).parquet` | Último shard `shard-(N-1).parquet` → `val_python.bin` |
| `en_fineweb_edu` | `shard-0000.parquet .. shard-(M-2).parquet` | Último shard `shard-(M-1).parquet` → `val_en_tech.bin` |

---

## 2. Invariante #2: Validação Primeiro, Blindagem em Dois Níveis Depois

A ordem de execução dentro de `build_v2_shards()` separa deliberadamente **benchmarks públicos** e **splits internos de validação** em dois níveis complementares:

1. **Nível 1 (`bench_decontam`, `13`-gramas estritos, `max_doc_freq=None`):** indexa todos os **7 benchmarks públicos** (`CALAME-PT`, `MBPP`, `ENEM`, `BLUEX`, `ASSIN2`, `m_HellaSwag-PT`, `m_ARC-PT`) sem exceção. Qualquer documento de treino ou validação que compartilhe `13` palavras consecutivas com qualquer benchmark é bloqueado.
2. Gera os `4` splits de validação de domínio (`val_pt_general.bin`, `val_pt_scielo.bin`, `val_python.bin`, `val_en_tech.bin`) e combina o `val.bin` proporcional (`55% PT-BR [85% geral / 15% SciELO]`, `30% Python`, `15% EN`).
3. **Nível 2 (`ExactDocDeduplicator` compartilhado + `val_decontam` `32`-gramas, `max_doc_freq=1`):**
   - Todos os documentos efetivamente gravados nos splits de validação são registrados em `train_dedup.register_protected()` (preservando indentação no Python), garantindo que **nenhuma cópia exata** escape de `val*.bin` para `train.bin`.
   - Em seguida, são indexados em `val_decontam` (`32`-gramas, alinhado à auditoria de `32` tokens do Mini-Lab). Em código Python, `strip_python_comments_and_licenses()` é aplicada **simetricamente** tanto na indexação de `val_python` quanto na consulta do treino Python — eliminando falsos positivos de cabeçalhos de licença (que antes descartavam `22,7%` do treino Python) enquanto mantém `100%` da detecção de código real copiado.
4. Só então inicia a geração de `train.bin`, com auditoria exata dos 4 quartis repartindo cada micro-lote nas fronteiras reais `[q * fold_size, (q + 1) * fold_size)`.

---

## 3. Invariante #3: Interleaving Proporcional Contínuo em 2 Níveis

Por que não concatenar os grupos em sequência?
- O `KFoldCountPrefetcher` fatia `train.bin` em `K = 4` quadrantes contíguos (`[0..25%)`, `[25..50%)`, `[50..75%)`, `[75..100%)`).
- Se concatenássemos `[PT-BR | Python | EN]`, os folds `0` e `1` seriam 100% PT-BR, o fold `2` misturaria PT-BR com Python e o fold `3` concentraria Python + EN — distorcendo gravemente as tabelas *out-of-fold* do `COUNT`.

Para resolver isso com memória constante (`< 2 GiB` de RAM mesmo gravando `7 GB` de `uint16`), `shards_v2.py` usa **interleaving por déficit relativo** em dois níveis:

1. **Nível 1 (entre os 3 grupos principais `pt_br / python / en_tech`):**
   A cada micro-lote de `batch_docs` documentos (`256` por padrão), escolhe o grupo $g$ que maximiza:
   $$\text{déficit}(g) = w_g - \frac{\text{tokens\_gravados}[g]}{\max(1, \text{tokens\_totais})}$$
   onde $(w_{\text{pt\_br}}, w_{\text{python}}, w_{\text{en\_tech}}) = (0{,}55,\; 0{,}30,\; 0{,}15)$.
2. **Nível 2 (entre sub-fontes dentro de `pt_br`, via `_GroupInterleaver`):**
   Intercala `pt_gigaverbo`, `pt_wiki`, `pt_scielo` e `pt_bdtd` proporcionalmente ao total de linhas disponíveis de cada uma, garantindo que `SciELO` e `BDTD` estejam presentes de forma homogênea nos 4 folds em vez de esgotarem no início.

### Política de parada (`stop_on_exhausted_group = True`)

Por padrão, se qualquer um dos 3 grupos principais esgotar antes de atingir `target_train_tokens`, a gravação de `train.bin` **para imediatamente** (registrando `stop_reason = "group_exhausted:<grupo>"` no `metadata.json`). Isso evita criar uma "cauda desbalanceada" no final de `train.bin` que quebraria a proporção `55 / 30 / 15` no último fold.

### Delimitador de documento e `uint16`

- Cada documento é tokenizado em paralelo pelo backend Rust da biblioteca `tokenizers` (`encode_batch`) e encerrado com o token oficial `<|end_of_text|>` (ID `1` no `Regex-BPE 32.768`, com fallback automático para `<|eos|>`).
- Como `vocab_size = 32.768 <= 65.535`, cada token ocupa exatamente `2 bytes` (`np.uint16`, *little-endian*).
- Ao final, o campo `train.quartile_balance_audit` em `metadata.json` registra o percentual real de cada grupo em cada um dos 4 quartis (`fold_0..3`).
