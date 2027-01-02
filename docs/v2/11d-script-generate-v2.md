# Subcapítulo 11d — Script CLI de Geração Interativa (`generate.py`)

- **Arquivo produtivo:** [`scripts/v2/generate.py`](../../scripts/v2/generate.py)
- **Módulos acionados:** [`src/khaos_v2/model/model.py`](../../src/khaos_v2/model/model.py) (`StaticKVCache`) e [`src/khaos_core/memory/table.py`](../../src/khaos_core/memory/table.py) (`CountTable.lookup_last`)
- **Capítulo pai:** [`11-pretreino-v2.md`](11-pretreino-v2.md)

---

## 1. Papel deste arquivo

Permite testar qualitativamente qualquer checkpoint salvo da `Khaos-v2` (`best.pt`, `latest.pt`, `step_XXXXXX.pt`) usando exatamente o caminho real de inferência (`StaticKVCache` + `CountTable.lookup_last`).

Por padrão roda em **`--device cpu`** para que você possa inspecionar o modelo **enquanto o pré-treino continua rodando na RTX 5060 Ti** sem disputar VRAM (quando a GPU estiver livre, basta passar `--device cuda`).

---

## 2. Exemplos de Uso

```bash
# 1) Bateria padrão de 4 prompts (PT-BR, SciELO, Python, EN) contra o best.pt em CPU
.venv/bin/python scripts/v2/generate.py

# 2) Testar frases próprias comparando COUNT ligado vs. desligado lado a lado
.venv/bin/python scripts/v2/generate.py \
  --checkpoint outputs/pretrain/pilot_60m/best.pt \
  --count-mode both \
  --prompt "A inteligência artificial no Brasil" \
  --prompt "def fatorial(n: int) -> int:\n"

# 3) Modo interativo (digite prompts diretamente no terminal)
.venv/bin/python scripts/v2/generate.py --interactive

# 4) Rodar na GPU (quando não houver treino ativo)
.venv/bin/python scripts/v2/generate.py --device cuda --max-new-tokens 128
```
