# Experimento `train_nvfp4` — Treino Nativo em 4 Bits (`NVFP4`) na Blackwell

> **Resumo em 1 frase:** em vez de multiplicar matrizes em 16 bits (`bf16`) ou 8 bits (`FP8`), empacotamos ativações, pesos e gradientes em **4 bits nativos (`FP4 E2M1`, 2 números por byte)** com escalas em blocos de 16 (`E4M3`) e **arredondamento estocástico** no backward, rodando direto nos Tensor Cores FP4 da **RTX 5060 Ti (`sm_120`)**.

---

## 1. Como funciona o `NVFP4` ([`run.py`](run.py))

Baseado na receita oficial da NVIDIA (*Pretraining Large Language Models with NVFP4*):

1. **Pesos mestres em `fp32`:** o otimizador (`Muon` / `Muon-Gate`) continua acumulando atualizações precisas nos pesos mestres `fp32` — assim passos pequenos de aprendizado não somem!
2. **Formato de 4 bits com escala em 2 níveis:**
   - Cada número vira `FP4 (E2M1)`: apenas 16 valores possíveis (`±{0, 0.5, 1, 1.5, 2, 3, 4, 6}`), empacotados 2 por byte (`torch.float4_e2m1fn_x2`);
   - Cada bloco de **16 números** recebe sua própria escala em `FP8 (E4M3)`;
   - A matriz inteira recebe uma escala global `fp32` para evitar *overflow/underflow* das escalas `E4M3`.
3. **Arredondamento Estocástico (*Stochastic Rounding*) no backward (`dY`):**
   - No forward (`Y = X @ Wᵀ`), usamos arredondamento normal (*round-to-nearest*);
   - No backward (`dX = dY @ W` e `dW = dYᵀ @ X`), aplicamos **arredondamento estocástico sem viés** sobre `dY` (`E[SR(x)] = x`), garantindo que gradientes pequenos não sejam truncados sistematicamente para zero.
4. **Camadas protegidas em alta precisão:** `embed_tokens`, `lm_head` (weight-tied) e `RMSNorm` permanecem em `bf16`/`fp32`.

---

## 2. Como reproduzir

```bash
# NVFP4 + Muon
TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
  .venv/bin/python -u experiments/train_nvfp4/run.py --optimizer muon

# NVFP4 + Muon-Gate
TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
  .venv/bin/python -u experiments/train_nvfp4/run.py --optimizer muon_gate
```
