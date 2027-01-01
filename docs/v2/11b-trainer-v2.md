# Subcapítulo 11b — Motor de Pré-Treinamento (`trainer.py`)

- **Arquivo produtivo:** [`src/khaos_v2/train/trainer.py`](../../src/khaos_v2/train/trainer.py)
- **Testes unitários:** [`tests/v2/test_pretrain_v2.py`](../../tests/v2/test_pretrain_v2.py)
- **Capítulo pai:** [`11-pretreino-v2.md`](11-pretreino-v2.md)

---

## 1. Funções Principais

| Símbolo | Responsabilidade |
| :--- | :--- |
| `_build_fixed_eval_windows()` | Seleciona janelas determinísticas espalhadas uniformemente via `np.linspace` ao longo de todo `val*.bin` (evita viés do início do arquivo e garante comparação exata entre steps). |
| `evaluate_split_loss()` | Mede `loss` e `ppl` em qualquer `val*.bin` nos modos `COUNT` `"on"`, `"off"` ou `"shuffled"` causal, coletando opcionalmente `alpha_mean` e `hit_rate_pct` no `CountFusionModule`. |
| `_measure_gate_stats()` | Executa apenas até o ponto de injeção (`post_prelude`) em `no_grad` nos 4 primeiros lotes de validação para monitorar se o gate `α` do `COUNT` está calibrado ou saturado (`0` ou `1`). |
| `sample_preview_v2()` | Gera amostras qualitativas curtas em **PT-BR** e **Python** usando o caminho real de inferência da v2 (`StaticKVCache` + `CountTable.lookup_last`). |
| `save_v2_checkpoint()` / `_load_v2_checkpoint()` | Escrita atômica (`.pt.part → .pt`) salvando tensores limpos em CPU + estados dos dois otimizadores (`Muon` e `AdamW`) + estados RNG (`torch`/`cuda`) + `train_fingerprint`. |
| `pretrain_v2()` | Orquestra todo o treino com `FP8`, `Muon + AdamW`, `torch.compile`, `KFoldCountPrefetcher`, telemetria em `metrics.jsonl` e parada/retomada limpa (`--resume`, `--stop-at-step`). |

---

## 2. Telemetria Registrada (`metrics.jsonl`, `run_meta.json`, `summary.json`)

Cada execução cria em `output_dir/`:
- **`run_meta.json`:** snapshot completo de `model_config`, `train_config`, `train_fingerprint`, contagens de camadas `FP8`/`Muon`/`AdamW` e dispositivo efetivo.
- **`metrics.jsonl`:** uma linha JSON por log de treino ou avaliação:
  - `type="train"`: `step`, `tokens_seen`, `loss`, `grad_norm`, `lr_muon`, `lr_adam`, `tok_per_s`, `queue_wait_ms` (mede se a CPU/COUNT alguma vez atrasou a GPU!), `vram_peak_mib`, `count_conf_weight`, `count_conf_bias`.
  - `type="eval"`: `val_on` (`loss`, `ppl`, `alpha_mean`, `hit_rate_pct`) + periodicamente `val_off`, `val_shuffled` (controle causal entre sequências) e `domains` (`pt_general`, `pt_scielo`, `python`, `en_tech`).
- **Checkpoints:** `best.pt` (menor `val_on.loss`), `latest.pt` (último salvo) e `step_XXXXXX.pt` (snapshots periódicos).
- **`summary.json`:** resumo final da execução.

---

## 3. Portabilidade de Checkpoints `FP8`

`save_v2_checkpoint()` desempacota `getattr(model, "_orig_mod", model)` e grava os pesos mestres puros em CPU. Assim:
- ao retomar um pré-treino com `--resume`, os pesos e estados do `Muon`/`AdamW` carregam diretamente no modelo `FP8`;
- ao carregar `best.pt` na suíte de avaliação (`scripts/eval_suite.py`) ou no servidor de inferência em `bf16`/`fp32`, o mesmo arquivo carrega com `strict=True` **sem depender de `torchao`**.
