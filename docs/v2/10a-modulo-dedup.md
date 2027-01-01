# Subcapítulo 10a — Módulo de Deduplicação e Descontaminação (`dedup.py`)

- **Arquivo produtivo:** [`src/khaos_core/data/dedup.py`](../../src/khaos_core/data/dedup.py)
- **Testes unitários:** [`tests/v2/test_shards_v2.py`](../../tests/v2/test_shards_v2.py)
- **Capítulo pai:** [`10-shards-e-tabela-count-v2.md`](10-shards-e-tabela-count-v2.md)

---

## 1. Motivação: por que separar deduplicação exata e descontaminação de 13-gramas?

Os dois filtros atacam modos de falha diferentes:

1. **Duplicação intra-corpus (`ExactDocDeduplicator`):**
   - Corpora web (`GigaVerbo`, `FineWeb-Edu`) e repositórios GitHub (`codeparrot-clean`) contêm milhares de cópias exatas de avisos legais, templates de `setup.py`, `__init__.py` e artigos republicados.
   - Se a mesma cópia aparecer no `fold_0` e no `fold_2` de `train.bin`, a tabela `COUNT` *out-of-fold* decora aquela sequência mesmo excluindo o `fold_0`.
2. **Contaminação de benchmarks e validação (`BenchmarkDecontaminator`):**
   - Um documento de treino raramente é idêntico byte-a-byte a uma questão do `ENEM`, `CALAME-PT` ou `MBPP`: normalmente a questão ou função aparece **embutida dentro de um documento maior** (um blog, uma lista de exercícios ou um arquivo `.py` com várias funções).
   - Por isso, a literatura padrão (GPT-3, Llama 3, FineWeb) utiliza **descontaminação por `13`-gramas de palavras** (`shingle_words = 13`): se qualquer janela de `13` palavras consecutivas normalizadas do documento de treino coincidir com qualquer janela de `13` palavras de um benchmark ou split de validação, o documento inteiro é descartado do treino.

---

## 2. Aceleração exata pelo Princípio da Casa dos Pombos (`~7×` mais rápido, zero falsos negativos)

Verificar cada `13`-grama deslizante em um corpus de `~3,5B` tokens (`~2,5B` palavras) em Python puro exigiria consultar a tabela hash `2,5 bilhões` de vezes.

Em vez de usar heurísticas aproximadas (que podem deixar escapar contaminações), usamos uma identidade matemática exata:

> **Teorema (Princípio da Casa dos Pombos para `L`-gramas):**
> Seja $L = 13$ o comprimento do shingle protegido e $A = \lfloor (L + 1) / 2 \rfloor = 7$ o tamanho do bloco-âncora.
> Qualquer janela contígua $[a, a + 13)$ de comprimento $13$ dentro de um documento **contém inteiramente ao menos um bloco alinhado** $[7k, 7k + 7)$ com início múltiplo de $7$.
>
> *Prova:* escolha $k = \lceil a / 7 \rceil$. Então $7k \ge a$ e $7k \le a + 6$, logo $7k + 7 \le a + 13$. Portanto $[7k, 7k + 7) \subseteq [a, a + 13)$. $\square$

### Consequência prática no código

1. **Na indexação** (conjunto pequeno: `~26,6k` itens dos 7 benchmarks + splits de validação):
   - Inserimos todos os `13`-gramas em `self._shingles` **e** todos os `7`-gramas em `self._anchors`.
2. **Na consulta** (conjunto gigante: milhões de documentos de treino):
   - Saltamos de **`7` em `7` palavras** (`for pos in range(0, limit_a, 7)`), reduzindo em **~7×** o número de consultas ao `set`.
   - Apenas quando um bloco de `7` palavras bate em `self._anchors` (evento raro), inspecionamos os até `7` `13`-gramas vizinhos contra `self._shingles`.
   - O resultado é **100% equivalente** à busca exaustiva posição por posição — verificável em `test_benchmark_decontaminator_pigeonhole_exact_13gram_at_every_offset`, que testa todos os `14` deslocamentos de prefixo (`0..13`).

### Tratamento de textos curtos e acentos do PT-BR

- **Textos curtos (`6 <= palavras < 13`):** sentenças curtas do `CALAME-PT` ou funções compactas do `MBPP` podem ter menos de `13` palavras. Elas são guardadas em `self._short_docs` e comparadas por sequência exata normalizada.
- **Preservação de acentos:** `extract_word_tokens` usa `re.findall(r"\w+", text.lower(), re.UNICODE)`, que preserva acentos em português (`coco` continua diferente de `cocô`, respeitando a decisão do Mini-Lab).

---

## 3. Componentes Exportados

| Símbolo | Responsabilidade |
| :--- | :--- |
| `ExactDocDeduplicator` | Mantém `set[int]` de hashes `BLAKE2b-64` (`preserve_indent=True` preserva indentação/quebras de linha em Python; `preserve_indent=False` normaliza espaços em prosa) e suporta `register_protected()` / `matches_protected()` para bloquear 100% das cópias exatas entre `val*.bin` e `train.bin`. |
| `strip_python_comments_and_licenses()` | Remove linhas `#`, docstring inicial de módulo e blocos de licença OSS (`Apache`, `MIT`, `BSD`, `GPL`, `SPDX`). Aplicada **simetricamente** na indexação de `val_python` e na consulta `val_decontam` do treino Python (nunca aplicada aos benchmarks públicos). |
| `BenchmarkDecontaminator` | Índice de `n`-gramas (`13` para benchmarks, `32` para `train ↔ val`) + âncoras de `(n+1)//2` palavras + `is_contaminated_words()` (reutiliza palavras já extraídas) + índice de documentos curtos. |
| `load_excluded_benchmark_texts()` | Lê os `7` benchmarks de `configs/v2/datasets_manifest.json` **100% offline** do cache local Hugging Face (`HF_DATASETS_OFFLINE=1`, `HF_HUB_OFFLINE=1` fixados antes do import de `datasets`). |
