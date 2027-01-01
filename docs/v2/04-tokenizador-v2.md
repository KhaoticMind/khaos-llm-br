# 04 — Tokenizador Oficial `Regex-BPE 32.768` da `Khaos-v2`

> **Por que este capítulo existe?** Este capítulo pressupõe que você já entende como o Byte-Level BPE funciona ([`docs/06`](../06-tokenizador-bpe.md) e [`docs/09`](../09-etapa-2-tokenizador.md)). Aqui explicamos **por que aposentamos a regex antiga do GPT-2 (`v1 16k`)**, dissecamos cláusula por cláusula a **nova regex da `Khaos-v2`**, justificamos a **mistura `55% PT-BR / 30% Python / 15% EN técnico`** que forma os `32.768` tokens e registramos a auditoria real do tokenizador oficial gerado.

- **Módulo produtivo:** [`src/khaos_core/tokenizer/bpe_v2.py`](../../src/khaos_core/tokenizer/bpe_v2.py) → subcapítulo [**`04a-modulo-bpe-v2.md`**](04a-modulo-bpe-v2.md)
- **Script principal de treino e auditoria:** [`scripts/v2/train_tokenizer.py`](../../scripts/v2/train_tokenizer.py) → subcapítulo [**`04b-script-train-tokenizer.md`**](04b-script-train-tokenizer.md)
- **Manifesto de entrada:** [`configs/v2/datasets_manifest.json`](../../configs/v2/datasets_manifest.json) (ver [Cap. 03](03-dados-abertos-v2.md))
- **Testes unitários:** [`tests/v2/test_tokenizer_v2.py`](../../tests/v2/test_tokenizer_v2.py)
- **Experimento que fundamentou esta escolha:** [`experiments/tokenizer_v2/README.md`](../../experiments/tokenizer_v2/README.md) (`Regex-BPE 32k` vs. `SuperBPE 32k` vs. `v1 16k`)
- **Artefato gerado localmente:** `outputs/tokenizers/khaos_v2_32k/` (`tokenizer.json`, `metadata.json`, `audit_report.json`)

---

## 1. Por que Trocar a Regex do `v1`? (Dissecando `V2_PRETOKENIZER_REGEX`)

No `Khaos-v1` ([`src/llama_khaos/tokenizer/train_bpe.py`](../../src/llama_khaos/tokenizer/train_bpe.py)), usamos `pre_tokenizers.ByteLevel(add_prefix_space=False)` padrão — que aplica internamente a **regex legada do GPT-2**. Quando passamos código Python, JSON e números pelo `v1_16k`, três defeitos estruturais aparecem imediatamente:

1. **Indentação estilhaçada:** a linha `        return a + b` virava `['ĠĠĠĠ', 'ĠĠ', 'Ġ', 'Ġret', 'urn', ...]`, gastando `5` tokens só em espaços + `return`!
2. **Números inconsistentes:** `2026` virava `['20', '26']` em um contexto e `['Ġ202', '6']` dentro de JSON — arruinando o alinhamento posicional de dígitos para aritmética em modelos compactos (`60M–350M`).
3. **Diacríticos combinantes:** `\p{L}+` sem `\p{M}` pode separar acentos combinantes Unicode encontrados em PDFs/textos científicos em português.

Na `Khaos-v2`, aplicamos `Split(Regex(V2_PRETOKENIZER_REGEX), behavior="isolated")` **antes** de `ByteLevel(use_regex=False)`:

```python
V2_PRETOKENIZER_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"   # 1. Contrações inglesas (docstrings / EN técnico)
    r"| ?[\p{L}\p{M}]+"               # 2. Palavras com diacríticos completos + espaço opcional
    r"|\p{N}"                         # 3. Exatamente 1 dígito por token (padrão Qwen/DeepSeek)
    r"|\s*[\r\n]+"                    # 4. Quebras de linha preservadas
    r"| {2,8}|\t+"                    # 5. Blocos de indentação Python (2–8 espaços ou tabs)
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"# 6. Pontuação e operadores de código (->, ==, !=, :=)
    r"|\s+(?!\S)|\s+"                 # 7. Demais espaços isolados
)
```

### O porquê de cada decisão na regex
- **Cláusula 2 (` ?[\p{L}\p{M}]+`):** diferente do Llama 3 (`[^\r\n\p{L}\p{N}]?\p{L}+`), permitimos **apenas um espaço simples opcional** antes da palavra — **nunca aspas `"` ou chaves `{`**. Isso impede que `"projeto"` grude `"` na palavra em JSON e mantém `[\p{L}\p{M}]+` íntegro para português acentuado.
- **Cláusula 3 (`\p{N}` vs. `\p{N}{1,3}`):** no experimento [`experiments/tokenizer_v2/`](../../experiments/tokenizer_v2/README.md), `\p{N}` (1 dígito por token) garantiu aritmética uniforme (`2026` → `['2', '0', '2', '6']`) **e** ainda teve melhor taxa de acerto no nosso motor `COUNT` (`52,1%` vs. `50,8%` no SciELO).
- **Cláusula 5 (` {2,8}|\t+`):** captura `4` espaços (`ĠĠĠĠ`) e `8` espaços (`ĠĠĠĠĠĠĠĠ`) como um único pré-token de indentação Python, cortando quase `40%` do comprimento de arquivos Python reais.
- **Por que `Regex-BPE` e não `SuperBPE`?** Embora `SuperBPE` (fusão entre palavras através de espaços) tenha reduzido `3%–5%` os tokens no experimento, em `32k` bilíngue ele reduziu o aproveitamento do vocabulário (`89,0% → 84,5%`) e derrubou o acerto do `COUNT` (`−2,85 pp` no SciELO, `−1,77 pp` no Python). Para `dense + COUNT`, `Regex-BPE 32k` foi o vencedor claro.

---

## 2. Por que Esta Mistura de Datasets (`55% PT-BR / 30% Python / 15% EN`)?

Em BPE, **a frequência no corpus de treino define quais subpalavras ganham IDs próprios** no orçamento fixo de `32.768` slots (`uint16`, compatível com nossos shards `memmap` e a tabela hash `COUNT`):

- **Se treinássemos só em PT-BR (como no `v1`):** o vocabulário não alocaria tokens para `def`, `return`, `import`, `self`, `None`, `isinstance`, `->`, nem para termos em inglês de bibliotecas/erros — forçando o modelo a gastar `15+` tokens por linha de código e desperdiçando capacidade de atenção.
- **Se déssemos peso demais a Python/EN (ex.: `70%`):** palavras comuns em português brasileiro perderiam merges e voltariam a se quebrar em sílabas, piorando a qualidade em PT-BR.
- **O ponto de equilíbrio escolhido (`~350 MB` UTF-8 estratificados, [`configs/v2/datasets_manifest.json`](../../configs/v2/datasets_manifest.json)):**
  - **`54,3%` PT-BR (`190,1 MB`):** `GigaVerbo v2` (`130,0 MB`) + `SciELO CC-BY` (`35,0 MB`, primeiros 80%) + `Wikipédia PT` (`17,0 MB`) + `BDTD` (`8,1 MB`). Resultado: **PT-BR melhorou** em relação ao `v1 16k` (`4,715 → 4,826 B/tok`), mesmo compartilhando o vocabulário!
  - **`30,0%` Python (`105,0 MB`):** `codeparrot/codeparrot-clean` (`11.881` arquivos deduplicados). Resultado: `PyProj` saltou de `2,150 → 3,547 B/tok` (`−39,4%` tokens/linha!).
  - **`15,7%` Inglês técnico (`55,0 MB`):** `HuggingFaceFW/fineweb-edu` (`12.380` docs). Resultado: `EN_tech` saltou de `2,869 → 4,025 B/tok` (`+40,3%`).

### Os `12` Tokens Especiais da `Khaos-v2`
Preservamos os `7` tokens do `v1` (`<|begin_of_text|>`, `<|end_of_text|>`, `<|pad|>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|end|>`) e reservamos `5` tokens adicionais para os planos da `v2`:
- **`<|think|>`, `<|/think|>`:** blocos opcionais de raciocínio passo a passo no SFT / GRPO offline;
- **`<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`:** suporte futuro a *Fill-in-the-Middle* (autocompletar no meio de funções Python).

---

## 3. Como Reproduzir e Auditar

Depois de baixar os dados crus do preset `tokenizer` (Cap. 03):

```bash
# Treina em streaming (~15s em Rust) e audita automaticamente vs. Khaos-v1 (16k)
.venv/bin/python -u scripts/v2/train_tokenizer.py
```

Dependências: apenas `tokenizers` e `pyarrow` já instalados no `.venv` do projeto (nenhum pacote adicional de sistema necessário).

---

## 4. Resultado Real do Tokenizador Oficial (`outputs/tokenizers/khaos_v2_32k/`)

- **Tempo de treino:** `15,21 s` sobre **`350,11 MB`** (`49.222` documentos: `54,30%` PT-BR, `29,99%` Python, `15,71%` EN técnico)
- **Vocabulário exato:** `32.768` | **Round-trip UTF-8:** **`100,0%`** | **Vocab usado no held-out:** **`89,86%`**
- **SHA-256 (`tokenizer.json`):** `23aca5cd46554a180b8d1a47ae818f5236a96ab620c788a7be049fac12e526d0`

### Comparação Oficial *Held-Out* (`khaos_v2_32k` vs. `khaos_v1_16k`)

| Split *held-out* (100% disjunto) | `v1_16k` (`B/tok`) | **`v2_32k` (`B/tok`)** | Ganho `B/tok` | `v1_16k` (`tok/lin`) | **`v2_32k` (`tok/lin`)** |
| :--- | ---: | ---: | :---: | ---: | ---: |
| `pt_general` (`CALAME` + GV shard `4`) | `4,715` | **`4,826`** | `+2,4%` | `57,25` | **`55,93`** |
| `pt_scielo` (cauda 20% final) | `4,495` | **`4,585`** | `+2,0%` | `56,35` | **`55,24`** |
| `python_mbpp` (`257` funções) | `2,174` | **`3,142`** | **`+44,5%`** | `16,11` | **`11,14`** |
| `python_projects` (`107` arquivos reais) | `2,150` | **`3,547`** | **`+65,0%`** | `15,16` | **`9,19`** |
| `json_numbers` (`500` JSON + SQL) | `1,977` | **`2,203`** | `+11,4%` | `10,04` | **`9,00`** |
| `en_tech` (`500` docs FineWeb-Edu) | `2,869` | **`4,025`** | **`+40,3%`** | `84,68` | **`60,37`** |

### Prova Visual em Código Python Real

Entrada: `"    def soma(a: int, b: int) -> int:\n        return a + b\n"`

- **`khaos_v1_16k` (`27` tokens):**
  `['ĠĠ', 'Ġ', 'Ġdef', 'Ġsoma', '(', 'a', ':', 'Ġint', ',', 'Ġb', ':', 'Ġint', ')', 'Ġ-', '>', 'Ġint', ':', 'Ċ', 'ĠĠĠĠ', 'ĠĠ', 'Ġ', 'Ġret', 'urn', 'Ġa', 'Ġ+', 'Ġb', 'Ċ']`
- **`khaos_v2_32k` (`21` tokens):**
  `['ĠĠĠĠ', 'def', 'Ġsoma', '(', 'a', ':', 'Ġint', ',', 'Ġb', ':', 'Ġint', ')', 'Ġ->', 'Ġint', ':Ċ', 'ĠĠĠĠĠĠĠĠ', 'return', 'Ġa', 'Ġ+', 'Ġb', 'Ċ']`

Com o tokenizador oficial congelado em `outputs/tokenizers/khaos_v2_32k/`, o próximo passo é o **Capítulo 05 — Modelo `KhaosV2` (`src/khaos_v2/model/`) e Otimizador `Muon + FP8` (`src/khaos_core/optim/`)**.
