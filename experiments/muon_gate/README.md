# Experimento Autoral `muon_gate` — *Noise-Gated Muon* com *Cosine Gate Schedule*

> **Resumo em 1 frase:** Nossa hipótese original nascida no Mini-Lab: usar **Muon 100% puro** durante o warmup (`gate = 0`) e, conforme o `lr` entra no *cosine decay*, ativar suavemente um **Noise Gate espectral cúbico** (`X → (1 − β)X + β·norm(X Xᵀ X)`) antes do Newton-Schulz para silenciar a cauda de chiado estatístico dos mini-lotes sem precisar de SVD nem memória extra!

---

## 1. A Hipótese *(Analogia do Equalizador + Noise Gate)*

- O **Muon padrão** equaliza **todas** as direções singulares da matriz de correção (`384 × 1.024`) para o mesmo volume (`1`). Isso acelera muito o aprendizado das direções sutis, mas também amplifica o **chiado puro de amostragem** (menores valores singulares da cauda do espectro) até volume `1` — especialmente na reta final do treino, quando a `loss` já está baixa e o gradiente é mais ruidoso.
- **Nossa proposta (`Muon-Gate`):**
  1. **Fase de Warmup (`steps 0..200`, enquanto o `lr` sobe):** `gate_beta = 0,0` → **Muon 100% puro** (matematicamente idêntico ao `torch.optim.Muon`!), explorando todas as direções no máximo.
  2. **Fase de *Cosine Decay* (`steps 200..6.700`, enquanto o `lr` desce):** `gate_beta` sobe suavemente em curva cosseno de **`0,0 → 1,0`**, misturando o momentum normalizado `X` com o seu termo cúbico re-normalizado `norm((X Xᵀ) X)` (que transforma cada valor singular $s \mapsto s^3$, suprimindo a cauda de chiado antes de entrar nos 5 passos de Newton-Schulz!).

### Validação espectral (SVD sintético `64 × 128`: 5 fortes, 15 sutis, 44 chiado)

Medimos na prática o efeito de `beta` nos valores singulares de saída do Newton-Schulz (e provamos paridade `max_diff = 2.65e-05` entre `beta = 0.0` e `torch.optim.Muon`!):

| `gate_beta` | Sinal forte (`top 5`) | Sinal sutil (`6..20`) | Chiado (`últimos 20`) | Efeito |
| :---: | :---: | :---: | :---: | :--- |
| `0,00` *(Muon puro)* | `1,072` | `0,777` | `0,719` | Chiado quase igual ao sinal |
| `0,90` | `1,117` | `0,792` | `0,337` | Chiado cai pela metade |
| `0,95` | `1,114` | `0,775` | `0,197` | Chiado `4×` menor que o sinal |
| **`1,00`** | **`1,112`** | **`0,855`** | **`0,105`** | **Chiado `7×` silenciado, sinal sutil intacto!** |

## 2. Como rodar

```bash
# Comparação direta contra `muon` (bf16 puro, gate_max = 1.0)
TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
  .venv/bin/python -u experiments/muon_gate/run.py --gate-max 1.0
```
