# Subcapítulo 12a — Formato de Chat Multi-Turno e `<|think|>` Híbrido (`chat_format.py`)

- **Arquivo produtivo:** [`src/khaos_core/sft/chat_format.py`](../../src/khaos_core/sft/chat_format.py)
- **Testes unitários:** [`tests/v2/test_sft_v2.py`](../../tests/v2/test_sft_v2.py)
- **Capítulo pai:** [`12-sft-e-grpo-v2.md`](12-sft-e-grpo-v2.md)

---

## 1. Evolução em relação ao `Khaos-v1`

No `Khaos-v1` ([`docs/26-sft-1-template-e-mascara.md`](../26-sft-1-template-e-mascara.md)), o template suportava apenas `system`/`user`/`assistant`. Na `Khaos-v2`, o tokenizador `Regex-BPE 32.768` já reservou os tokens especiais **`7: <|think|>`** e **`8: <|/think|>`**, permitindo o **modo híbrido**:

- **Sem `<|think|>` (resposta direta):** saudações, resumos simples, reescritas e perguntas triviais.
- **Com `<|think|>...<|/think|>` (raciocínio curto, `40–200` tokens):** Python, lógica, extração JSON e RAG complexo.

```text
<|begin_of_text|><|system|>
Você é o Khaos, um assistente técnico útil e objetivo em português do Brasil.<|end|>
<|user|>
[pergunta]<|end|>
<|assistant|>
<|think|>
[raciocínio curto opcional]
<|/think|>
[resposta final]<|end|>
<|end_of_text|>
```

---

## 2. Invariantes da Máscara `-100` (`encode_chat_v2`)

1. `<|begin_of_text|>`, `<|system|> ... <|end|>\n`, `<|user|> ... <|end|>\n` e o cabeçalho `<|assistant|>\n` recebem **`IGNORE_INDEX = -100`** (a atenção lê todo o histórico, mas a *loss* não cobra erro no prompt).
2. Todos os turnos do assistente — **incluindo `<|think|>...<|/think|>` quando presente** e o token `<|end|>` que fecha cada turno — recebem supervisão completa.
3. Conversas maiores que `max_seq_len + 1` são **descartadas inteiras** (nunca truncadas no meio de uma resposta).
4. `split_think_and_answer(text)` separa `(thinking, answer)` para que avaliadores determinísticos (`MBPP`, `JSON`, `RAG`) e o futuro servidor OpenAI leiam apenas a resposta final limpa.
