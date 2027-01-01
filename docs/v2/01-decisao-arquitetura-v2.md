# 01 — A Arquitetura da `Khaos-v2` (O que Muda do `v1` e Por Quê)

> **Por que este capítulo existe?** Este guia pressupõe que você já conhece o **`Khaos-v1`** ([`docs/00..31-*.md`](../index.md)): um Llama denso de `100,7M` parâmetros (`14` camadas, `d=768`, GQA `12Q/4KV`, SwiGLU, RoPE, RMSNorm), tokenizador `ByteLevel BPE 16.384` só em PT-BR, treinado com `AdamW` em `bf16` sobre `2B` tokens.
>
> Aqui explicamos **exatamente o que muda na `Khaos-v2`**, desenhamos o modelo completo em ASCII e ligamos **cada escolha (tanto o que entrou quanto o que ficou de fora)** aos experimentos controlados do nosso Mini-Lab.

---

## 1. O Problema que o `Khaos-v1` Deixou em Aberto

O `Khaos-v1` cumpriu seu objetivo didático: mostrou todo o pipeline funcionando do zero até o `llama.cpp`. Quando o colocamos na nossa régua padronizada de 4 degraus ([`docs/eval-suite.md`](../eval-suite.md)), o diagnóstico ficou cristalino:

- **O que o `v1` faz bem:** modelagem de português (`CALAME-PT 48,75% EM`, `PPL 12,91`) e leitura ancorada pós-SFT (**`70,0%` em RAG curto** mesmo com `100M` parâmetros).
- **Onde o `v1` trava:** **`0,0%` em `MBPP pass@1`**, **`0,0%` em `JSON + schema`**, `BPB-Python` alto (`1,94`) e `~15,2` tokens por linha em código Python real (porque o BPE `16k` nunca viu código e estilhaça indentação).

A **`Khaos-v2`** nasce para sair do *toy example* para um **especialista compacto útil e mensurável** em:
1. **PT-BR claro + leitura ancorada (RAG) + extração JSON válida**;
2. **Python & lógica de programação explicada em PT-BR** (verificável por testes unitários);
3. **Adaptação instantânea de domínio/vocabulário sem retreinar pesos**, via cartuchos de memória `COUNT` em RAM.

---

## 2. O Mapa Completo da `Khaos-v2` em ASCII

Em relação ao `v1`, o fluxo residual Llama (`RMSNorm → Atenção GQA + RoPE → + → RMSNorm → SwiGLU → +`) **permanece intacto**. A grande mudança estrutural é a entrada de um **barramento de memória condicional externa (`COUNT`) logo após a Camada 2 (`prelude`)**:

```text
  IDs de entrada: [batch, seq_len]   (BPE 32.768: PT-BR + Python + EN, dígitos \p{N})
         │
         ├──────────────────────────────────────────────────────────────┐
         ▼                                                              │
  ┌──────────────────────────────────┐                                  │  Lookup O(1) em CPU RAM
  │  embed_tokens  (32.768 × d)      │◄───────────────────────────┐     │  (n-gramas n=1..4, top-16,
  └──────────────────┬───────────────┘                            │     │   ~0,07 ms/tok na inferência)
                     │ [B, T, d]                                  │     ▼
                     ▼                                            │  ┌──────────────────────────────┐
  ┌──────────────────────────────────┐                            │  │  Cartucho(s) COUNT (.npz)    │
  │  Bloco Llama 1  (prelude)        │                            │  │  • Geral (PT-BR + Python)    │
  ├──────────────────────────────────┤                            │  │  • Domínio opcional (SciELO, │
  │  Bloco Llama 2  (prelude)        │                            │  │    repo Python, docs...)     │
  └──────────────────┬───────────────┘                            │  └──────────────┬───────────────┘
                     │ h_2 [B, T, d]  (já contextualizado!)       │                 │ normalized_log_rate
                     ▼                                            │                 │ + mix_cartridge_packs
  ┌──────────────────────────────────────────────────────────┐    │                 ▼
  │  CountFusionModule  (post_prelude — Contextualized Gate) │◄───┼── stop_grad(lm_head.weight)
  │  • f_t = embedding_bag(stop_grad(E), top-16, weights)    │    │   (zero pesos na tabela!)
  │  • alpha_t = sigmoid(q·k/√d + w_c·conf_norm + b_c) * hit │    │
  │  • h_2 <- h_2 + alpha_t * W_V(RMSNorm(f_t))              │    │
  └──────────────────┬───────────────────────────────────────┘    │
                     │                                            │
                     ▼                                            │
  ┌──────────────────────────────────┐                            │
  │  Blocos Llama 3 .. N  (denso)    │                            │
  └──────────────────┬───────────────┘                            │
                     ▼                                            │
  ┌──────────────────────────────────┐                            │
  │  RMSNorm final + lm_head         │─── weight tying ───────────┘
  └──────────────────┬───────────────┘
                     ▼
  Logits: [batch, seq_len, 32.768]
```

**Por que injetar após a Camada 2 (`post_prelude`) e não na Camada 0?**  
Na entrada (`layer0`), o modelo só conhece o token atual isolado e não consegue distinguir se a sugestão da tabela faz sentido no contexto da frase. Após `2` blocos de atenção, `h_2` já carrega o contexto global — permitindo ao *gate* contextual (`q · k / √d`, inspirado no `Engram`) **abrir** a memória quando a tabela acerta e **fechar** quando ela erra.

> [!IMPORTANT]
> **Incompatibilidade deliberada com o `llama.cpp` *stock* (GGUF padrão):**  
> Diferente do `Khaos-v1` (que é 100% compatível com `LlamaForCausalLM` e `llama.cpp` padrão), a **`Khaos-v2` NÃO será compatível com o `llama.cpp` *stock***.  
> - **Motivo técnico:** a cada token gerado, o `CountFusionModule` consulta a(s) tabela(s) hash `COUNT` (`.npz`) em CPU RAM, calcula `normalized_log_rate` / `mix_cartridge_packs` e injeta o resultado após a Camada 2 usando `lm_head.weight.detach()`. Esse fluxo não existe no formato GGUF padrão (e rodar o backbone sem cartucho — modo `off` — penaliza a qualidade em `~+0,044` nat).
> - **Como a `Khaos-v2` vai rodar:** via **runtime nativo próprio** (`PyTorch + motor C++ COUNT` em `src/khaos_v2/`), expondo inclusive uma **API HTTP padrão OpenAI** (`/v1/completions` e `/v1/chat/completions` com escolha de cartucho), compatível com qualquer cliente OpenAI e com a nossa suíte universal ([`scripts/eval_suite.py --backend openai`](../eval-suite.md)). Uma eventual versão em C++/fork dedicado fica como evolução futura.

---

## 3. O Que Entrou vs. O Que Ficou de Fora (Tabela de Evidências)

Nenhuma peça da `Khaos-v2` entrou por intuição pura: todas passaram pelo Mini-Lab (`22M–32M`, `439,1M` tokens, avaliações em `FP32` limpo com `0` sobreposição de 32-gramas).

### 3.1 Peças Aprovadas para a `Khaos-v2`

| Mudança (`v1 → v2`) | Evidência experimental no repositório | Ganho comprovado |
| :--- | :--- | :--- |
| **Backbone denso + `COUNT` pós-`prelude`** | [`experiments/count_memory/README.md`](../../experiments/count_memory/README.md) (Seção 7, 3 seeds pareadas `101, 202, 303`) | `count_dense_16L` (`31,77M`, `59,9m`, `4,49 GiB`) venceu `dense_16L` (`−0,0476` nat em `fresh_clean_257`, `−0,0535` em `doc_heldout_200`, `CALAME PPL 26,39 → 23,53`) **e** venceu `count_D2_k2fixed` (`−0,0344` nat) treinando `6 min` mais rápido e com `1,50 GiB` menos VRAM. |
| **Normalização de confiança (`normalized_log_rate`)** | [`experiments/count_memory/README.md`](../../experiments/count_memory/README.md) (Seção 13) e [`02-memoria-condicional-count.md`](02-memoria-condicional-count.md) | Converte `log1p(count)` para taxa por bilhão de tokens (`log1p(count * N_ref / N_corpus)`). No cartucho `Python` (`5,39M` tok = `111×` menor que o `GigaVerbo`), destravou **`−0,0261` nat** *zero-shot* e atingiu o melhor resultado em código puro (**`2,1539`** vs. `2,3977` geral). Na `v2`, entra **nativa desde o dia 1 do treino**. |
| **Multi-cartucho na inferência (`mix50` + cartucho único normalizado)** | [`experiments/count_memory/README.md`](../../experiments/count_memory/README.md) (Seções 9, 12 e 13) | `mix50` no `count_dense_16L` atingiu novo recorde em `SciELO_clean` (**`2,9755`**) e em `Python` completo (`2,4084`), enquanto `spec_norm` liderou em código puro (`2,1539`). Controle de tamanho igualado (`gv_matched`, 3 seeds) confirmou ~`37%` de complementaridade real além do volume. |
| **Otimizador `Muon` + `FP8` tensorwise** | [`experiments/muon/README.md`](../../experiments/muon/README.md), [`experiments/train_fp8/README.md`](../../experiments/train_fp8/README.md) e [`experiments/README.md`](../../experiments/README.md) | `Muon + FP8` foi o campeão de eficiência do Mini-Lab (`Score 111,45`, `−0,046` nat sobre `AdamW` com `+12%` velocidade e `−16%` VRAM); com `LR = 6e-3` em `22M`, abriu mais `~0,05` nat. Matrizes 2D vão para `Muon`; embeddings, `lm_head`, normas e escalares vão para `AdamW`. |
| **Tokenizador `Regex-BPE 32.768` (`\p{N}` + indentação Python)** | [`experiments/tokenizer_v2/README.md`](../../experiments/tokenizer_v2/README.md) | Frente ao `v1 16k` (regex GPT-2): **`−39%` tokens/linha em Python real** (`15,16 → 9,20`), `indent4` e `indent8` em `1` único token, `+40%` compressão em EN técnico, `+2,3%` em PT-BR, dígitos `1:1` (`2026` → `4` tokens) e **melhor taxa de acerto no `COUNT`** entre todos os `32k` (`52,1%` SciELO, `55,9%` Python). |
| **Pós-treino em 2 estágios (`Qwen4` SFT + `Muse 1.5` GRPO offline)** | [`docs/eval-suite.md`](../eval-suite.md) + Linha `#11c` (`ENEM`) | Ambos os professores locais são **`Apache 2.0`**. `Qwen4-35B-A3B` (MoE `~3,8B` ativos, rápido) gera SFT verificado por `pytest`/JSON; `Muse-Glimmer-1.5-30B` atua como juiz independente em **GRPO offline** (`G = 4–8`, notas `0–10` em rubrica fechada + sandbox), sem nunca dividir a VRAM de 16 GB. |

### 3.2 Ideias Testadas e Deliberadamente Deixadas Fora da `Khaos-v2`

Documentar o que **não** entrou é tão importante quanto documentar o que entrou:

| Ideia testada | Onde está o experimento | Por que ficou de fora do núcleo da `v2` |
| :--- | :--- | :--- |
| **Recorrência `routed_loop` (`D2` / `E2`)** | [`experiments/routed_loop/README.md`](../../experiments/routed_loop/README.md) | `D2_k2fixed + COUNT` só vale a pena sob restrição severa de **KV-cache** (`1,0×` vs. `1,6×`) ou teto de parâmetros. Em treino, qualidade e VRAM de treino, `dense + COUNT` venceu nas `3/3` seeds (`−0,034` nat, `6 min` mais rápido, `1,50 GiB` mais leve). |
| **Interpolação `COUNT` pós-treino congelada** | [`experiments/count_memory/README.md`](../../experiments/count_memory/README.md) (Seção 7) | No `CALAME-PT` (3 seeds), interpolar no `dense_16L` congelado quase não moveu o placar (`38,73% → 38,76% EM`, `PPL 26,39 → 26,44`), enquanto o `COUNT` neural subiu para `40,45% EM` / `PPL 23,53`. |
| **Treino em `NVFP4` (4 bits)** | [`experiments/train_nvfp4/README.md`](../../experiments/train_nvfp4/README.md) | Perdeu qualidade (`+0,077` nat sobre `Muon + FP8`) e ficou mais lento na nossa escala (`107k` vs. `183k tok/s`). |
| **`SuperBPE` em `32k` (`t28k` / `t26k`)** | [`experiments/tokenizer_v2/README.md`](../../experiments/tokenizer_v2/README.md) | Ganhou apenas `+3,1%–4,9%` de compressão em `32k` bilíngue, mas derrubou a cobertura do `COUNT` (`−2,85 pp` no SciELO, `−1,77 pp` no Python) e aumentou a cauda de tokens pouco usados (`89,0% → 84,5%`). |
| **Heurística `dynamic_norm` (`order_bonus=1,5`)** | [`experiments/count_memory/README.md`](../../experiments/count_memory/README.md) (Seção 13) | Ficou dura demais (quase *hard backoff*), perdendo o ganho de *ensembling* do `mix50` nas `3/3` seeds. |
| **Arquiteturas *Tokenizer-Free* (`BLT` / `H-Net`)** | Pesquisa pré-tokenizador | Incompatível com `COUNT` de n-gramas de tokens e alto custo de engenharia; reservado para pesquisa futura (`Khaos-v3`). |

---

## 4. Escada de Escala da `Khaos-v2`: Por que Passar por um Piloto `~60M` Antes do `150M`?

Na `Khaos-v2` mudamos **cinco peças ao mesmo tempo** em relação ao `v1`: tokenizador `32k`, corpus misto (`PT-BR + Python + EN`), módulo produtivo `COUNT` com `normalized_log_rate` nativa, otimizador `Muon + FP8` promovido e pós-treino `Qwen4` + `Muse 1.5`.

Por isso, definimos uma **escada de 3 configurações explícitas** (mesmo código, mesma arquitetura, só variando `d_model`, `num_layers` e `ffn`):

| Perfil (`configs/v2/`) | `vocab` | `d_model` | Camadas (`L`) | `Q / KV` | `ffn` | **Parâmetros exatos** | Orçamento alvo (`~20–25×`) | Tempo est. (RTX 5060 Ti, `Muon+FP8`) | Papel |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`pilot_60m`** | `32.768` | `512` | `16` | `8 / 2` | `1.344` | **`60.837.890` (`60,84M`)** | `1,2B – 1,5B` tok | **`~3 – 4 h`** | **Desarriscar tudo em 1 tarde:** valida `BPE 32k`, `QK-Norm`, shards novos, `normalized_log_rate` nativa, `table_dropout`, LR do `Muon` e cria o ponto intermediário da curva de escala (`32M → 60M → 150M`). |
| **`khaos_v2_150m`** *(alvo principal local)* | `32.768` | `768` | `20` | `12 / 4` | `2.048` | **`152.210.946` (`152,21M`)** | `3,0B – 4,0B` tok | **`~18 – 26 h`** | **Marco oficial `Khaos-v2.0`:** `+51%` maior que o `Khaos-v1 (100,7M)` com contexto `2.048`, massa crítica para bater o `v1` em PT-BR e sair do `0%` em `MBPP pass@1` + `JSON` após SFT (`Qwen4`) e GRPO (`Muse 1.5`). |
| **`khaos_v2_350m`** *(escala futura)* | `32.768` | `1.024` | `28` | `16 / 4` | `2.816` | **`351.337.986` (`351,34M`)** | `8,0B – 12B` tok | `~4 – 6 dias` local *(ou horas em nuvem)* | **Escala de utilidade ampliada** após o `150M` validar todo o loop (pré-treino + SFT + GRPO). |

*(Nota sobre o contexto: iniciamos com `max_seq_len = 1.024` no piloto `60M` para comparação direta com o `v1` e o Mini-Lab, deixando o código preparado para estender para `2.048` no `150M` ou no *annealing*.)*

---

## 5. Fronteira Honesta de Responsabilidades

Para evitar falsas expectativas na leitura dos benchmarks ([`docs/eval-suite.md`](../eval-suite.md)):

- **O que o `COUNT` entrega:** ganho consistente em `NLL`/`BPB`, `CALAME-PT` (`−2,86` PPL), adaptação *zero-shot* de domínio (`SciELO`, `Python −0,24` nat) e cartuchos leves de projeto/usuário em RAM (`~10–160 MiB`).
- **O que só Escala + Dados + Pós-treino entregam:** sair do piso aleatório em múltipla escolha (`ENEM`, `BLUEX`, `ARC-PT`, `HellaSwag`), gerar código executável (`MBPP pass@1`) e obedecer estritamente a schemas (`JSON`, CLI, SQL).

---

## 6. Próximos Capítulos (Ordem de Construção)

Cada capítulo seguinte acompanha exatamente o módulo produtivo criado naquela etapa:
- **Cap. 02 (pronto):** [`02-memoria-condicional-count.md`](02-memoria-condicional-count.md) → `src/khaos_core/nn/count_memory.py`
- **Cap. 03 (pronto):** [`03-dados-abertos-v2.md`](03-dados-abertos-v2.md) → `configs/v2/datasets_manifest.json` + `src/khaos_core/data/v2_sources.py` + `scripts/v2/download_data.py`
- **Cap. 04 (pronto):** [`04-tokenizador-v2.md`](04-tokenizador-v2.md) → `src/khaos_core/tokenizer/bpe_v2.py` + `scripts/v2/train_tokenizer.py` (`Regex-BPE 32.768`)
- **Cap. 05 (pronto):** [`05-precisao-fp8.md`](05-precisao-fp8.md) → `src/khaos_core/optim/fp8.py`
- **Cap. 06 (pronto):** [`06-otimizador-muon.md`](06-otimizador-muon.md) → `src/khaos_core/optim/muon.py`
- **Cap. 07 (pronto):** [`07-tabela-hash-count.md`](07-tabela-hash-count.md) → `src/khaos_core/memory/{_count_engine.cpp,table.py,prefetcher.py}` (`07a..07c`)
- **Cap. 08 (pronto):** [`08-atencao-e-kv-cache.md`](08-atencao-e-kv-cache.md) → `src/khaos_core/nn/{kv_cache.py,attention.py,block.py}` (`08a..08c`, com `QK-Norm` e `StaticKVCache`)
- **Cap. 09 (pronto):** [`09-modelo-khaos-v2.md`](09-modelo-khaos-v2.md) → `configs/v2/models.json` + `src/khaos_v2/model/{config.py,model.py}` (`09a..09c`)
- **Cap. 10 (próximo passo):** `10-shards-e-tabela-count-v2.md` → deduplicação, shards `memmap` e tabela `COUNT` 4-fold
- **Cap. 11:** `11-piloto-60m-e-khaos-v2-150m.md` → `src/khaos_v2/train/` + `scripts/v2/` (piloto `60M` → `150M` → SFT `Qwen4` → GRPO offline `Muse 1.5`)
