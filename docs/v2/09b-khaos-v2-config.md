# 09b — Configuração Imutável (`src/khaos_v2/model/config.py`)

> **Arquivo documentado:** [`src/khaos_v2/model/config.py`](../../src/khaos_v2/model/config.py)  
> **Etapa pai:** [09 — Montagem do Modelo `Khaos-v2`](09-modelo-khaos-v2.md)

---

## 1. Papel deste arquivo
Define a dataclass congelada (`@dataclass(frozen=True)`) `KhaosV2Config`, que valida invariantes estruturais no instante da construção e carrega perfis nomeados diretamente de [`configs/v2/models.json`](09a-configs-models-v2.md).

---

## 2. Guardas de segurança em `__post_init__`

- **`1 <= vocab_size <= 65.535`:** garante compatibilidade estrita com shards binários `uint16` e com `tok_ids` (`uint16`) no motor C++17 `COUNT`.
- **Geometria GQA + RoPE:** `hidden_size % num_attention_heads == 0`, `num_attention_heads % num_key_value_heads == 0` e `head_dim` par (exigência do `RoPE`).
- **Contrato `COUNT`:** `count_injection ∈ {"post_prelude", "layer0", "none"}`, `1 <= count_prelude_layers < num_hidden_layers` quando `post_prelude`, e `0.0 <= count_table_dropout < 1.0`.

---

## 3. Como usar

```python
from khaos_v2.model import KhaosV2Config

cfg = KhaosV2Config.from_profile("pilot_60m")
print(cfg.head_dim, cfg.num_kv_groups)  # 64, 4
```

`to_dict()` / `from_dict()` permitem serializar a configuração exata dentro de todo checkpoint `.pt`, ignorando campos informativos extras (como `notes` e `recommended_training` do `models.json`).
