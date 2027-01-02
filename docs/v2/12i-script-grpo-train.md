# Subcapítulo 12i — Script CLI de Treino GRPO (`grpo_train.py`)

- **Arquivo produtivo:** [`scripts/v2/grpo_train.py`](../../scripts/v2/grpo_train.py)
- **Módulo acionado:** [`src/khaos_v2/train/grpo_trainer.py`](../../src/khaos_v2/train/grpo_trainer.py)
- **Capítulo pai:** [`12-sft-e-grpo-v2.md`](12-sft-e-grpo-v2.md)

---

## 1. Uso na Rodada Offline (Fase C)

```bash
# Atualiza apenas o Khaos-v2 na GPU (Muse-Glimmer já encerrado)
.venv/bin/python -u scripts/v2/grpo_train.py \
  --policy-checkpoint outputs/sft/pilot_60m_v2_synth/best.pt \
  --ref-checkpoint outputs/sft/pilot_60m_v2_synth/best.pt \
  --scored outputs/grpo/pilot_60m/scored_r1.jsonl \
  --output-dir outputs/grpo/pilot_60m/round_1 \
  --epochs 1 --micro-batch-size 4 --grad-accum-steps 8 \
  --lr 5e-6 --clip-eps 0.2 --kl-beta 0.04
```

O checkpoint `outputs/grpo/pilot_60m/round_1/best.pt` é salvo no formato padrão da `Khaos-v2`, pronto para avaliação imediata nos 4 Degraus (`scripts/v2/eval_pilot.py --preset full --chat`) e para alimentar a Fase A da Rodada 2 (`--policy-checkpoint outputs/grpo/pilot_60m/round_1/best.pt`, mantendo `--ref-checkpoint` ancorado no SFT inicial).
