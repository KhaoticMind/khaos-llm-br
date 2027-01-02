"""Template de chat multi-turno + `<|think|>` híbrido e máscara `-100` da `Khaos-v2`.

Diferenças em relação ao `Khaos-v1` (`src/llama_khaos/sft/format.py`):
- Suporte nativo ao bloco opcional `<|think|>...<|/think|>` nos turnos do assistente
  (modo híbrido: raciocínio curto em código/lógica/JSON/RAG, resposta direta em chat casual);
- Multi-turno completo com máscara `-100` estrita em `<|system|>`, `<|user|>` e cabeçalhos
  `<|assistant|>\\n`, cobrando *loss* apenas nos tokens efetivamente gerados pelo assistente
  (incluindo `<|think|>...<|/think|>` quando presente) até o `<|end|>` de cada turno;
- Utilitários `format_chat_prompt()` (inferência/avaliação) e `split_think_and_answer()`
  (separa raciocínio interno da resposta final para avaliadores e servidor OpenAI).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from tokenizers import Tokenizer

IGNORE_INDEX = -100

DEFAULT_SYSTEM_PROMPT = (
    "Você é o Khaos, um assistente técnico útil e objetivo em português do Brasil."
)

BOS_TOKEN = "<|begin_of_text|>"
EOS_TOKEN = "<|end_of_text|>"
PAD_TOKEN = "<|pad|>"
SYSTEM_TOKEN = "<|system|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
END_TOKEN = "<|end|>"
THINK_START_TOKEN = "<|think|>"
THINK_END_TOKEN = "<|/think|>"


def _normalize_messages(
    messages: Sequence[Mapping[str, object]],
    default_system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Normaliza mensagens para `[{'role', 'content', 'thinking'}]` com system opcional."""
    cleaned: list[dict[str, str]] = []
    for msg in messages:
        role = str(msg.get("role", "")).strip().lower()
        content = str(msg.get("content", "")).strip()
        thinking = str(msg.get("thinking", msg.get("reasoning", "")) or "").strip()
        if role not in ("system", "user", "assistant"):
            continue
        if not content and not thinking:
            continue
        cleaned.append({"role": role, "content": content, "thinking": thinking})

    if not cleaned:
        return []
    if cleaned[0]["role"] != "system" and default_system_prompt:
        cleaned.insert(
            0, {"role": "system", "content": default_system_prompt.strip(), "thinking": ""}
        )
    return cleaned


def _format_assistant_body(content: str, thinking: str = "") -> str:
    """Monta o corpo do turno do assistente com bloco `<|think|>` opcional."""
    if thinking:
        return f"{THINK_START_TOKEN}\n{thinking}\n{THINK_END_TOKEN}\n{content}"
    return content


def format_chat_prompt(
    messages: Sequence[Mapping[str, object]],
    *,
    default_system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
    add_generation_prompt: bool = True,
) -> str:
    """Formata uma lista de mensagens no template textual da `Khaos-v2`."""
    norm = _normalize_messages(messages, default_system_prompt=default_system_prompt)
    parts: list[str] = [BOS_TOKEN]
    for msg in norm:
        role = msg["role"]
        if role == "system":
            parts.append(f"{SYSTEM_TOKEN}\n{msg['content']}{END_TOKEN}\n")
        elif role == "user":
            parts.append(f"{USER_TOKEN}\n{msg['content']}{END_TOKEN}\n")
        elif role == "assistant":
            body = _format_assistant_body(msg["content"], msg["thinking"])
            parts.append(f"{ASSISTANT_TOKEN}\n{body}{END_TOKEN}\n")
    if add_generation_prompt:
        parts.append(f"{ASSISTANT_TOKEN}\n")
    return "".join(parts)


def encode_chat_v2(
    messages: Sequence[Mapping[str, object]],
    tokenizer: Tokenizer,
    *,
    max_seq_len: int = 1024,
    default_system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
) -> tuple[list[int], list[int]] | None:
    """Tokeniza conversa multi-turno e gera `(input_ids, targets)` com máscara `-100`.

    Invariantes:
    - `len(input_ids) == len(targets) <= max_seq_len`.
    - `targets[t]` é o próximo token esperado após `input_ids[t]` (deslocamento +1).
    - Apenas tokens de resposta do `<|assistant|>` (incluindo `<|think|>...<|/think|>`
      quando houver) e o `<|end|>` de encerramento de cada turno recebem supervisão.
    - Retorna `None` se a conversa exceder `max_seq_len + 1` ou não tiver resposta válida.
    """
    norm = _normalize_messages(messages, default_system_prompt=default_system_prompt)
    if not any(m["role"] == "assistant" and m["content"] for m in norm):
        return None

    def _enc(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False).ids

    full_ids: list[int] = _enc(BOS_TOKEN)
    full_labels: list[int] = [IGNORE_INDEX] * len(full_ids)

    nl_ids = _enc("\n")
    end_ids = _enc(END_TOKEN)

    for msg in norm:
        role = msg["role"]
        if role == "system":
            seg = _enc(f"{SYSTEM_TOKEN}\n{msg['content']}{END_TOKEN}\n")
            full_ids.extend(seg)
            full_labels.extend([IGNORE_INDEX] * len(seg))
        elif role == "user":
            seg = _enc(f"{USER_TOKEN}\n{msg['content']}{END_TOKEN}\n")
            full_ids.extend(seg)
            full_labels.extend([IGNORE_INDEX] * len(seg))
        elif role == "assistant":
            header = _enc(f"{ASSISTANT_TOKEN}\n")
            body_text = _format_assistant_body(msg["content"], msg["thinking"])
            body = _enc(body_text)
            if not body:
                continue
            # Cabeçalho não cobra loss; corpo + `<|end|>` cobram loss; `\n` após `<|end|>` não
            full_ids.extend(header)
            full_labels.extend([IGNORE_INDEX] * len(header))
            full_ids.extend(body)
            full_labels.extend(body)
            full_ids.extend(end_ids)
            full_labels.extend(end_ids)
            full_ids.extend(nl_ids)
            full_labels.extend([IGNORE_INDEX] * len(nl_ids))

    eos_ids = _enc(EOS_TOKEN)
    full_ids.extend(eos_ids)
    full_labels.extend([IGNORE_INDEX] * len(eos_ids))

    if len(full_ids) < 2 or len(full_ids) > max_seq_len + 1:
        return None

    input_ids = full_ids[:-1]
    targets = full_labels[1:]
    if not any(t != IGNORE_INDEX for t in targets):
        return None
    return input_ids, targets


def split_think_and_answer(text: str) -> tuple[str | None, str]:
    """Separa `<|think|>...<|/think|>` da resposta final visível.

    Se o modelo não emitiu `<|think|>`, retorna `(None, text.strip())`.
    Se abriu `<|think|>` mas foi truncado antes de `<|/think|>`, retorna `(rascunho, "")`.
    """
    if THINK_START_TOKEN not in text:
        return None, text.strip()
    _, after_open = text.split(THINK_START_TOKEN, 1)
    if THINK_END_TOKEN in after_open:
        think_part, ans_part = after_open.split(THINK_END_TOKEN, 1)
        return think_part.strip(), ans_part.strip()
    return after_open.strip(), ""
