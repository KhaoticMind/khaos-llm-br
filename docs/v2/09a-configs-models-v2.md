# 09a — Perfis Oficiais da Escada `Khaos-v2` (`configs/v2/models.json`)

> **Arquivo documentado:** [`configs/v2/models.json`](../../configs/v2/models.json)  
> **Etapa pai:** [09 — Montagem do Modelo `Khaos-v2`](09-modelo-khaos-v2.md)

---

## 1. Papel deste arquivo
Versiona em JSON as três fichas técnicas oficiais da família `Khaos-v2`, eliminando números soltos em scripts de treino e garantindo reprodutibilidade exata de cada escala.

---

## 2. Os 3 perfis registrados

1. **`pilot_60m` (`60.837.890` params):**
   - `d=512`, `16` camadas, `8Q / 2KV` (`head_dim=64`), `ffn=1.344`, `max_seq_len=1.024`, `use_qk_norm=True`, `COUNT post_prelude` após camada `2`.
   - `recommended_training`: `1,5B` tokens, `muon_lr=4e-3`, `adam_lr=1,5e-3`, `wd=0,1`.
   - Papel: validar em `~3–4h` na RTX 5060 Ti todas as novidades juntas (`BPE 32k` + `QK-Norm` + `normalized_log_rate` nativa + `FP8` + `Muon`) e gerar um ponto real da curva de escala.
2. **`khaos_v2_150m` (`152.210.946` params):**
   - `d=768`, `20` camadas, `12Q / 4KV` (`head_dim=64`), `ffn=2.048`, `max_seq_len=2.048`, `use_qk_norm=True`, `COUNT post_prelude`.
   - `recommended_training`: `3,5B` tokens, `muon_lr=3e-3`, `adam_lr=1e-3`, `wd=0,1`.
   - Papel: marco principal local (`+51%` maior que o `Khaos-v1 100M` e o dobro da janela de contexto `2.048` para código Python e RAG!) que seguirá para SFT (`Qwen4`) + GRPO offline (`Muse 1.5`).
3. **`khaos_v2_350m` (`351.337.986` params):**
   - `d=1.024`, `28` camadas, `16Q / 4KV` (`head_dim=64`), `ffn=2.816`, `max_seq_len=2.048`, `use_qk_norm=True`, `COUNT post_prelude`.
   - `recommended_training`: `10B` tokens, `muon_lr=2e-3`, `adam_lr=6e-4`, `wd=0,1`.

---

## 3. Alinhamento com hardware `FP8`
Todas as dimensões lineares (`512`, `768`, `1.024`, `1.344`, `2.048`, `2.816`) são múltiplas de `64` (logo múltiplas de `16`), garantindo 100% de elegibilidade dos blocos Transformer aos Tensor Cores `FP8` da RTX 5060 Ti.
