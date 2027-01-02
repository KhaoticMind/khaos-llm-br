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

---

## 5. Benchmark Empírico de Otimizações no `khaos_v2_150m` (`ctx=2048`, RTX 5060 Ti `16 GB`)

Antes do pré-treino completo de `150M`, testamos isoladamente em subprocessos limpos (`FP8 tensorwise + Muon + torch.compile + COUNT`, `65.536` tok/step) 4 hipóteses de aceleração/VRAM:

| Cenário | Batch | Throughput | vs. Baseline | Pico VRAM | vs. Baseline | Decisão |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0` Baseline** (`repeat_kv`, `if != -100`, `.item()`/microbatch, retorna `logits`) | `8×4` | `36,22k tok/s` | `—` | `11.427 MiB` | `—` | Referência |
| **`E1` (`P2`)** (`return_logits=False`, sem `if != -100`, acumula loss na GPU) | `8×4` | `36,24k tok/s` | `+0,0%` | `10.249 MiB` | **`-1.178 MiB`** | ✅ Adotado |
| **`E2` (`P2 + P3`)** (`E1` + `enable_gqa=True` nativo no SDPA/FlashAttention) | `8×4` | **`36,58k tok/s`** | **`+1,0%`** | **`9.607 MiB`** | **`-1.820 MiB` (`-1,78 GiB`)** | 🏆 **Adotado** |
| `E3a` (`P1` Chunked Fused-Grad CE `4k`, `@compiler.disable`) | `8×4` | `30,92k tok/s` | `-14,6%` | `10.462 MiB` | `-965 MiB` | ❌ Rejeitado |
| `E3b` (`P1` Chunked Fused-Grad CE `2k`, `@compiler.disable`) | `8×4` | `30,65k tok/s` | `-15,4%` | `9.567 MiB` | `-1.860 MiB` | ❌ Rejeitado |
| `E3c` (`P1` Chunked Recompute-in-Backward CE `4k`) | `8×4` | `24,86k tok/s` | `-31,4%` | `10.190 MiB` | `-1.237 MiB` | ❌ Rejeitado |
| `E4a/b/c` (`P4` `micro_batch=16 × grad_accum=2` com Chunked CE) | `16×2` | OOM | — | `> 16 GiB` | — | ❌ Rejeitado |

**Conclusões medidas:**
- **`E2` (`return_logits=False` + acumulação de loss na GPU + `enable_gqa=True`):** permite que o TorchInductor funda `lm_head + cross_entropy` sem *graph break* e use o kernel nativo FlashAttention GQA (PyTorch `2.16+cu132`), **economizando `1,78 GiB` de VRAM (`11,16 → 9,38 GiB`)** e ganhando `+1,0%` de throughput com paridade exata de gradientes (`atol = 1e-6`).
- **Por que Chunked CE em PyTorch eager perdeu `-14,6%`:** retirar `lm_head + CE` do grafo do TorchInductor perde a fusão compilada e paga o custo de `softmax` + `scatter_add_` em `fp32` no eager.
- **Por que `16×2` deu OOM mesmo com Chunked CE:** em `20` camadas × `ctx=2048`, dobrar o microbatch dobra as ativações de todo o corpo Transformer (ultrapassando os `16 GiB` independentemente dos `logits`).

