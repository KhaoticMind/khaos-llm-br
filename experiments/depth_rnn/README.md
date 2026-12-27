# Experimento `depth_rnn` — GRU Compartilhada ao Longo da Profundidade

> **Resumo em 1 frase:** em vez de apenas **somar** (`s = s + delta`) o resultado de cada camada sobre o mesmo vetor residual, colocamos uma **única GRU compartilhada** (com portões de **escrever e apagar**) gerenciando um "caderno de rascunho" ao longo das 10 camadas — mantendo todos os `1.024` tokens **100% paralelos na GPU**.

---

## 1. Por que testar uma GRU na profundidade (e não no tempo)?

- **RNN no eixo do tempo (tokens):** precisa processar token 1, depois token 2, ..., token 1.024 em fila — perde paralelismo se não usar kernels especiais.
- **RNN no eixo da profundidade (camadas):** como todo Transformer já executa Camada 0 → Camada 1 → ... → Camada 9 em sequência, colocar uma **GRU compartilhada** entre as camadas mantém os `1.024` tokens 100% paralelos na GPU!
- **Lápis + Borracha:** a soma residual clássica (`x + f(x)`) só consegue *empilhar* informação no vetor. Os portões `r` (*reset/borracha*) e `z` (*update/lápis*) da GRU permitem **limpar** informação intermediária já resolvida antes de escrever o próximo passo de raciocínio (inspirado em *GTrXL*, Parisotto et al.).

---

## 2. Desenho e Custo ([`run.py`](run.py))

- **Pesos extras:** `4` matrizes lineares (`w_rz`, `u_rz`, `w_g`, `u_g`) + `2` `RMSNorm` + biases 1D, **100% compartilhados** entre as 10 camadas → **`+0,89M` parâmetros** (`22,92M` no total).
- **Inicialização estável:** o bias do portão `z` começa em **`-2,0`** (`sigmoid(-2) ≈ 0,12`), preservando o fluxo do gradiente desde o passo 0.
- **Totalmente compatível com `FP8 tensorwise` e `Muon` / `Muon-Gate`.**

---

## 3. Como reproduzir

```bash
.venv/bin/python -u experiments/depth_rnn/run.py --fp8 --optimizer muon
.venv/bin/python -u experiments/depth_rnn/run.py --fp8 --optimizer muon_gate
```
