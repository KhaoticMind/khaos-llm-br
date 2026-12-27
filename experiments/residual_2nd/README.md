# Experimento `residual_2nd` — Conexão Residual de 2ª Ordem (`L → L+1, L+2`)

> **Resumo em 1 frase:** em vez de cada camada enxergar apenas a saída da camada anterior (`x_L`), ela recebe uma mistura aprendível das **duas últimas saídas** (`w_curr * x_L + w_prev * x_{L-1}`), funcionando como um integrador de 2ª ordem ao longo da profundidade por apenas **18 escalares extras**.

---

## 1. Diferença para o `x0_skip`

- No **`x0_skip`**, todas as camadas têm uma âncora fixa apontando para a **entrada inicial `x0`**.
- No **`residual_2nd`**, cada camada tem uma janela deslizante local de **2 passos** (`x_L` e `x_{L-1}`):
  - Se `w_prev > 0`, a camada faz uma **média/suavização** entre o estado mais cru e o mais processado.
  - Se `w_prev < 0`, a camada calcula uma **extrapolação / derivada** (*momentum* ao longo da profundidade, estilo integrador *Leapfrog* / *DenseFormer*).

---

## 2. Como reproduzir

```bash
.venv/bin/python -u experiments/residual_2nd/run.py --fp8 --optimizer muon
.venv/bin/python -u experiments/residual_2nd/run.py --fp8 --optimizer muon_gate
```
