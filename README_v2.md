# Khaos-v2 — Especialista Compacto em PT-BR, Python & Lógica

> **Status:** 🚧 Em fase de definição arquitetural e engenharia de dados *(o **Khaos-v1** em `src/llama_khaos/` permanece 100% congelado e reprodutível — ver [README.md](README.md))*.

---

## 1. Propósito: Sair de *Toy Example* para Utilidade Real Mensurável

O **Khaos-v1** (`~100M`, Llama padrão em `llama.cpp`) cumpriu seu papel didático: provou todo o pipeline ponta a ponta (BPE nativo em pt-BR, shards `memmap`, pré-treino local, SFT e exportação GGUF).

O **Khaos-v2** nasce com uma ambição diferente: construir um modelo compacto (**faixa-alvo inicial `350M–500M`**, com caminho para `1B` se validado) que seja **minimamente útil em tarefas reais** e cuja evolução entre versões (`v2.0 → v2.1 → v3...`) possa ser medida por métricas objetivas e verificáveis — sem tentar competir como enciclopédia geral com modelos *frontier*.

### Competências-Alvo (especialização deliberada)
1. **Python & Lógica de Programação explicada em PT-BR:**
   - Escrever funções curtas e limpas (`10–40` linhas), explicar *tracebacks*/erros em português, corrigir bugs simples e escrever scripts/SQL/Bash básicos.
   - Verificável objetivamente por testes unitários (`pass@1`, `pass@10`), sem avaliação subjetiva.
2. **Leitura, Síntese e Extração Estruturada em PT-BR (com contexto fornecido / RAG):**
   - Responder perguntas estritamente a partir de um texto fornecido, resumir em tópicos, revisar português e extrair dados em JSON válido.
   - Reduz drasticamente a dependência de memorização enciclopédica nos pesos.
3. **Raciocínio Curto Estruturado (lógica e matemática escolar em PT-BR):**
   - Problemas curtos passo a passo com resposta final verificável programaticamente.

> **Premissa de runtime:** diferente do v1, o **Khaos-v2 NÃO tem como prioridade compatibilidade com o `llama.cpp` stock**. Isso libera experimentação arquitetural real (ex.: compartilhamento de KV-cache entre voltas, *early exit* adaptativo por token, memória condicional externa `COUNT`, ou um runtime/fork próprio no futuro).

---

## 2. Organização Modular Pensada para `v1 → v2 → v3...`

Para manter o **v1 100% intocado** e permitir que futuras gerações (**`v3`, `v4`...**) reaproveitem todo o ecossistema sem copiar código nem quebrar experimentos antigos, o repositório adota 3 camadas explícitas:

```text
khaos-llm-br/
├── README.md                  # Portal do repositório + documentação completa do Khaos-v1
├── README_v2.md               # Este documento (especificação viva do Khaos-v2)
├── pyproject.toml             # Registra `llama_khaos`, `khaos_core` e `khaos_v2`
│
├── src/
│   ├── llama_khaos/           # [CONGELADO] Código-fonte completo do Khaos-v1 (reprodução exata)
│   ├── khaos_core/            # [COMPARTILHADO v2/v3+] Infraestrutura independente de arquitetura
│   │   ├── nn/                # Primitivas neurais base (RMSNorm, RoPE, SwiGLU, KV-Cache estático)
│   │   ├── optim/             # Otimizadores e receitas (Muon, FP8, AdamW, schedulers)
│   │   ├── data/              # Curadoria, deduplicação por n-grama, shards memmap, sintético verificado
│   │   ├── tokenizer/         # Treino/avaliação BPE multilíngue técnico (PT-BR + Python + EN)
│   │   └── eval/              # Suíte unificada (PT-BR, MBPP pass@1, CAPITU/JSON, latência)
│   └── khaos_v2/              # [ESPECÍFICO v2] Arquitetura, loop de treino e runtime da geração v2
│       ├── model/             # KhaosV2Config, blocos próprios da v2, montagem top-down e runtime
│       └── train/             # Script/loop de pré-treino, annealing e SFT específicos da v2
│
├── scripts/
│   ├── *.py                   # Scripts do Khaos-v1 (intocados)
│   └── v2/                    # Executáveis exclusivos do Khaos-v2 (pretrain, sft, eval, chat)
├── configs/
│   └── v2/                    # Hiperparâmetros e manifestos de dados versionados da v2
├── tests/
│   ├── test_*.py              # Suíte de 46 testes do Khaos-v1 (intocados)
│   └── v2/                    # Testes dedicados do `khaos_core` e `khaos_v2`
└── docs/
    ├── 00..32-*.md            # Série didática do Khaos-v1 (intocada)
    └── v2/                    # Registro técnico de decisões e experimentos da v2
```

**Regra de ouro para o futuro (`v3`):** tudo que for agnóstico à arquitetura (curadoria de dados, deduplicação, gerador sintético, tokenizador, otimizadores, benchmarks) entra em **`src/khaos_core/`**. Apenas a definição do modelo, seu loop de treino e seu runtime/exportação vivem em **`src/khaos_v2/`** (e futuramente **`src/khaos_v3/`**).

---

## 3. Decisões de Arquitetura (Estado Atual & Critérios de Congelamento)

O núcleo `src/khaos_v2/model/` só será congelado após o fechamento de **duas baterias de evidência** no Mini-Lab `22M` (`Muon LR = 6e-3`, `FP8`, régua uniforme `FP32` + avaliação conjunta de qualidade e latência):

### 3.1 O que já tem evidência sólida
- **Otimizador & Precisão:** **`Muon` (`LR = 6e-3` em `22M`, ajustado por escala) + `FP8` tensorwise** (ganho consistente de `~0,05` nat sobre `LR = 1e-3` e aceleração real em Blackwell `sm_120`).
- **Em arquiteturas recorrentes (`routed_loop`):**
  - **Fica:** `1ª volta universal`, `treino misto por token`, `--share-kv` (`1,0×` KV-cache), `DepthOutputNorm` e **adaptador único `1×512` SwiGLU (sem Router)** — mais simples e `+11,4%` mais rápido em `k=2` (`9,80` vs `10,92 ms/tok`) do que `4×128 + Router`.
  - **Sai:** Router `4×128` e recomputação completa de `K, V` por volta.
- **Limitação honesta observada:** repetir camadas no `D2 1×512` recupera `48,0%` da redução de loss entre `10L` e `16L` na régua uniforme `FP32` (`3,26125 → 3,22814` vs `3,19221`) usando `+2,9%` parâmetros e `1,0×` KV-cache, mas custa mais caro no treino (`79,4` vs `58,0 min` do `16L`) e não adiciona memória factual nos pesos.

### 3.2 Resultados fechados no Mini-Lab `22M` (3 seeds `101, 202, 303`)
1. **Bateria de controles da auditoria (`experiments/routed_loop/run_v2_controls.py`):** concluída e auditada — `D2_single512_k2fixed` (`22,67M`, `1,0×` KV) recuperou `61,2%` do salto `10L → 16L` (`3,21902` em `fresh FP32`), e `D2 + E2 (λ=0,02)` confirmou ganho sobre política aleatória em `ctx=256/768`.
2. **Linha #11 — Memória Condicional (`COUNT` em RAM + *Contextualized Gating* pós-`prelude`, ver [`experiments/count_memory/README.md`](experiments/count_memory/README.md)):**
   - **`count_dense_16L` (`31,77M`, `59,9 min`, `4,49 GiB` VRAM) firmou-se como núcleo principal candidato da `Khaos-v2`:** superou `dense_16L`, `dense_16L + interp. norm.` e `count_D2_k2fixed` nas **`3/3` seeds** com IC `t` 95% estritamente negativo em `fresh_clean_257` (`3,15973` vs `3,20730` / `3,19410`), `doc_heldout_200` (`3,13900`), `CALAME-PT` (`40,45% EM`, `PPL 23,53`, `BPB 0,9374` — contra `38,76% / 26,44` no `16L + interp.`) e troca de cartucho `SciELO_clean` (`2,98024`).
   - **`count_D2_k2fixed` (`22,97M`, `1,0×` KV)** permanece como desafiante específico para cenários com teto rígido de KV-cache ou parâmetros.
   - **Linha #11c (multi-cartucho `50/50`):** replicação em 3 seeds (`101, 202, 303`) confirmou que misturar `GigaVerbo + SciELO` reduz a NLL no `SciELO_clean` em `−0,0141` nat (`3/3` seeds) vs. `SciELO` isolado; controles de tamanho igualado (`gv_matched`), Python e ENEM em andamento.

---

## 4. Plano de Dados, Tokenizador v2 & Geração Sintética Local

### 4.1 Tokenizador v2 (`BPE 32.768`)
- Substituir o BPE `16.384` puramente PT-BR do v1 por um **BPE `32.768`** treinado em amostra balanceada de **PT-BR + Python + Inglês técnico**.
- Requisitos explícitos:
  - Preservar indentação (`    `, `\n\n`) e operadores comuns de código (`==`, `!=`, `->`, `def `, `return `);
  - Separação de dígitos individuais (`0–9`) para melhorar aritmética e manipulação numérica;
  - Auditoria de fertilidade (*tokens/palavra* em PT-BR e *tokens/linha* em Python) antes de tokenizar qualquer shard.

### 4.2 Mistura de Pré-Treinamento (100% aberta, licenças auditadas e deduplicada)
Alvo mínimo para `350M–500M`: **`10B–20B` tokens** (com *annealing* de alta qualidade nos `10%` finais):

| Fatia | Proporção alvo | Fontes abertas candidatas (verificar licença por subset) | Papel |
| :--- | :---: | :--- | :--- |
| **PT-BR curado** | `55% – 60%` | `GigaVerbo v2 (edu_high)` + fatia educacional do `ClassiCC-PT` + Wikipédia PT + SciELO / livros em domínio público | Base linguística, escrita clara e vocabulário PT-BR |
| **Código limpo** | `20% – 25%` | `The Stack v2` (fatia permissiva deduplicada) / `StarCoderData` — foco em **Python**, SQL, Bash e Markdown técnico | Sintaxe, lógica algorítmica e estruturação |
| **Inglês técnico & Mat.** | `10% – 15%` | Fatia top-score de `FineWeb-Edu` + `FineMath` / `OpenWebMath` | Ponte para bibliotecas/erros em inglês e raciocínio matemático |
| **Sintético verificado** | `5% – 10%` | Gerado localmente com modelo aberto permissivo (*annealing* + SFT) | Densidade didática em PT-BR + Python + RAG ancorado |

Para os 10% finais do pré-treino, queremos testar [documentos integrais em pt-BR](docs/experimentos-futuros.md#51-documentos-integrais-em-pt-br) como complemento ao GigaVerbo. A lista inclui a busca de edições abertas dos títulos do MEC Livros e a possibilidade de gerar exemplos de SFT a partir dos textos.

> **Higiene obrigatória (lição da auditoria):** aplicar **deduplicação cruzada por n-grama** (ex.: 13–32 tokens) entre treino, validação e benchmarks públicos para eliminar contaminação parcial.

### 4.3 Geração Sintética Local com Verificação Automática (*Rejection Sampling*)
Usar modelos abertos rodando localmente na RTX 5060 Ti **não** para volume bruto de pré-treino, mas para gerar dados de **altíssima densidade** para *annealing* e *SFT*:
1. **Python explicado em PT-BR (verificado por `pytest`):** gerar `(enunciado PT-BR → explicação curta → função Python → testes assert)` e executar cada exemplo em sandbox; **só entra no dataset o que passa nos testes**.
2. **Lógica & Matemática curta em PT-BR:** problemas passo a passo com checagem programática da resposta final.
3. **Leitura ancorada (RAG) & Extração JSON em PT-BR:** a partir de parágrafos reais (GigaVerbo/SciELO/Wikipédia), gerar perguntas/respostas e extrações JSON estritamente sustentadas pelo texto, validando o schema JSON automaticamente.

*Sempre registrar: nome/revisão/licença do modelo gerador, prompts exatos, seed e taxa de aprovação dos filtros.*

---

## 5. Suíte de Benchmarks v2 (Evolução Objetiva em 4 Degraus)

Todos os benchmarks são executados pelo avaliador unificado em [`src/khaos_core/eval/`](src/khaos_core/eval/__init__.py) via [`scripts/eval_suite.py`](scripts/eval_suite.py) (backends `hf`, `lab` e `openai`; documentação e primeiros resultados de referência em [`docs/eval-suite.md`](docs/eval-suite.md)):

| Degrau | Benchmarks | Métrica | O que mede |
| :---: | :--- | :--- | :--- |
| **1. Língua PT-BR** | `CALAME-PT` + BPB fora de domínio (`SciELO`, notícias, `Python`) | `EM%`, `PPL`, `BPB` | Modelagem de linguagem e generalização limpa |
| **2. Compreensão PT-BR** | `HellaSwag-PT`, `ASSIN2`, `FaQuAD` / `SQuAD-PT`, `ARC-PT`, `ENEM` / `BLUEX` | `Acc PMI`, `F1`, `EM` | Compreensão textual, leitura com contexto e comparação com SLMs PT-BR |
| **3. Código & Lógica** | `MBPP` (+ enunciados em PT-BR: `MBPP-PT`), `HumanEval`, `GSM8K-PT` | **`pass@1` / `pass@10`** (execução real), `EM` numérico | Utilidade real em Python e raciocínio passo a passo |
| **4. Instrução & Eficiência** | `CAPITU`, validação determinística de JSON/restrições + benchmark de latência | `%` restrições cumpridas, `ms/tok`, `tok/s`, `KV MB` | Utilidade prática em chat/RAG e custo de inferência |

---

## 6. Roadmap Prático do `Khaos-v2`

- [x] Estruturar separação limpa `llama_khaos` (v1) / `khaos_core` (compartilhado) / `khaos_v2` (v2)
- [x] Fechar bateria de controles da auditoria (`run_v2_controls.py`) + 3 seeds nos finalistas
- [x] Prototipar e avaliar Linha #11 (`COUNT` + cartucho `SciELO` + controle decisivo `dense_16L + COUNT` em 3 seeds) no Mini-Lab `22M`
- [x] Implementar e rodar a suíte unificada de 4 degraus (`src/khaos_core/eval/` + `scripts/eval_suite.py` + `docs/eval-suite.md`) nos 5 modelos locais
- [x] Congelar decisão arquitetural em [`docs/v2/01-decisao-arquitetura-v2.md`](docs/v2/01-decisao-arquitetura-v2.md) (`dense + COUNT post_prelude` + `normalized_log_rate` em `src/khaos_core/nn/count_memory.py` + validação multi-cartucho nas 3 seeds do `count_dense_16L`)
- [ ] Implementar `src/khaos_v2/model/` (`KhaosV2Config` + montagem top-down + KV-cache) e promover `Muon + FP8` para `src/khaos_core/optim/`
- [ ] Treinar e auditar Tokenizador v2 (`BPE 32.768`, PT-BR + Python + EN técnico)
- [ ] Construir pipeline deduplicado de pré-treino + gerador sintético local com *rejection sampling*
- [ ] Pré-treino `Khaos-v2` (`350M–500M`) + *annealing* + SFT + relatório completo na suíte de 4 degraus
