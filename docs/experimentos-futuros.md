# Laboratório de Ideias — Experimentos Futuros (`v2` e Mini-Lab `20M`)

> **Objetivo deste documento:** registrar ideias arquiteturais e de escala que surgiram durante o desenvolvimento do `llama-khaos-0.1-br` para testarmos **depois** de concluir a v1 (pré-treino + SFT + GGUF de `100M`).

---

## 1. Metodologia do Mini-Lab `20M`

Antes de gastar 12 horas (ou créditos de nuvem) numa arquitetura nova, a regra de ouro de pesquisa é testar em escala reduzida e controlada:

- **Tamanho de bancada:** **`~20M` parâmetros** (ex.: `hidden_size = 384`, `num_hidden_layers = 8..10`, `vocab_size = 16.384`).
- **Orçamento de tokens (Chinchilla `20×`):** **`~400M` tokens** (usando exatamente o mesmo `train.bin` e o mesmo `val.bin` fixo!).
- **Tempo estimado na RTX 5060 Ti (`bf16` + `--compile`):** **~25 a 40 minutos por experimento**.
- **Critério de comparação justa:** mesma `seed`, mesmos lotes de validação (`val_loss` e `val_ppl` fixos), medindo **perplexidade por FLOP** e **perplexidade por parâmetro**.

---

## 2. Fila de Experimentos Arquiteturais (`experiments/`)

### Experimento 0 — *Baseline* (`llama-khaos-20m` padrão)
- Nossa arquitetura Llama atual (`RMSNorm`, `RoPE`, `GQA`, `SwiGLU`, residual simples `x + f(x)`).
- Serve de régua para saber se cada ideia abaixo realmente ganha da arquitetura clássica.

### Experimento 1 — *Looped Transformer* com `k` fixo *(inspirado em Dory 1/2, Inkling 2 Mini e MobileLLM)*
- **Ideia:** dividir a rede em **entrada + bloco central em loop fixo (`k = 2` ou `k = 3`) + saída**, reutilizando os mesmos pesos no miolo para multiplicar a profundidade lógica sem aumentar o número de parâmetros físicos.
  - Exemplo na escala `100M` (`14` camadas físicas): `2` entrada + `10` meio (`×2`) + `2` saída = **`24` camadas lógicas** (ou `3 + 8×3 + 3 = 30` camadas lógicas!).
- **Consciência da volta (parâmetro extra):**
  - **Opção A (*Loop Embedding*):** somar `loop_emb[volta]` (`hidden_size` números por volta) ao vetor `x`.
  - **Opção B (`RMSNorm` separado por volta — preferida para GGUF!):** compartilhar as matrizes pesadas (`Q/K/V/O` e `MLP`, `99,9%` dos pesos), mas dar a cada volta os **seus próprios `RMSNorm`** (`< 0,05%` de params extras). Permite que cada volta enfatize canais diferentes **e ainda permite "desenrolar" (*unroll*) o loop em camadas sequenciais na exportação para rodar 100% nativo no `llama.cpp` oficial!**
- **Hipótese a medir:** melhora de `val_loss` com mesmo número de parâmetros vs. custo extra de ~`1,7×`–`2,5×` em FLOPs.

### Experimento 2 — Link direto da entrada `x0` para camadas ocultas *(estilo `modded-nanogpt` / U-Net)*
- **Ideia:** sem loop — misturar o embedding inicial `x0` diretamente na entrada de cada camada (ou de camadas selecionadas):
  ```python
  x = a * x + b * x0
  ```
- **Custo:** apenas **2 escalares aprendíveis por camada** e quase zero FLOPs extras.
- **Hipótese a medir:** convergência mais rápida (*gradient highway* direto para o embedding) e melhor preservação de detalhes finos (pontuação, números, grafia) nas camadas profundas.
- **Trade-off:** sai do formato padrão Llama no `llama.cpp`.

### Experimento 3 — Conexão residual de 2ª ordem (`L → L+1` e `L → L+2`)
- **Ideia:** cada camada `L+2` recebe explicitamente uma combinação ponderada da saída da camada anterior (`L+1`) e da retrasada (`L`):
  ```python
  entrada = w1 * x_{L+1} + w2 * x_L
  ```
- **Hipótese a medir:** controle explícito entre o estado mais "cru" (`L`) e o mais processado (`L+1`), funcionando como um integrador numérico de 2ª ordem (*DenseFormer* / *Leapfrog*).
- **Trade-off:** custo quase zero no PyTorch, mas sai do formato padrão Llama no `llama.cpp`.

### Experimento 4 — *Depth-wise RNN* (GRU compartilhada ao longo das camadas)
- **Ideia:** adicionar um estado oculto `s` ("caderno de rascunho") gerenciado por uma **mini-GRU com pesos compartilhados** por todas as camadas:
  ```text
  Camada 0 ──► [GRU compartilhada] ──(s0)──► Camada 1 ──► [GRU compartilhada] ──(s1)──► ...
  ```
- **Por que é diferente do `+` residual:** a GRU tem portões de **escrever e apagar** (lápis + borracha), permitindo limpar informação intermediária já usada em vez de só somar tudo no mesmo vetor.
- **Vantagem na GPU:** como a recorrência acontece ao longo das `N` camadas (e **não** dos `1.024` tokens), os tokens continuam **100% paralelos na GPU**!

### Experimento 5 — Atenção Híbrida (*Sliding Window* + *Full Attention*), `p-RoPE` e *KV Sharing*
- **Ideia:** intercalar camadas de janela local (ex.: `5:1` ou `3:1`, janela de `512`–`1.024` tokens com `RoPE` base `10k`) com camadas esporádicas de atenção global usando **`p-RoPE`** (*partial RoPE*, base `1M`) e reuso **`V = K` / compartilhamento de KV-Cache** (técnicas do Gemma 4, ~37,5% menos memória de KV-Cache).
- **Objetivo principal:** destravar treinos com **contexto maior (`4.096`–`32.768` tokens)** sem explodir a VRAM.

### Experimento 6 — *Mixture-of-Experts* (MoE) no MLP
- **Ideia:** manter `Attention (Q/K/V/O)` compartilhada e substituir o `MLP` de cada camada por `Router (Linear + Softmax) → Top-K` de `N` MLPs (opcionalmente + 1 *Shared Expert* fixo).
- **Nota:** mais indicado para escalas maiores (`>= 300M–1B` totais), mas vale um protótipo didático no mini-lab para estudar *load balancing loss* na prática.

### Experimento 7 — *Reasoning* (`<|think|>`) e *Reasoning Effort* (esforço controlável)
- **Ideia (Raciocínio explícito):** ensinar o modelo a "pensar no rascunho" antes de responder, separando o raciocínio da resposta final com tags dedicadas (`<|think|> ... </|think|>`), via **SFT de raciocínio** (lógica, aritmética e interpretação passo a passo em pt-BR) e, futuramente, **GRPO / RLVR** (*Reinforcement Learning* com gabarito verificável automaticamente, ex.: contas matemáticas).
- **Ideia (*Reasoning Effort* — `low` / `medium` / `high`):** controlar quanto o modelo "pensa" antes de responder usando 3 técnicas complementares:
  1. **Tag de esforço no SFT:** treinar com exemplos curtos, médios e longos de `<|think|>` condicionados a um sinal no prompt (ex.: `<|effort:low|>`, `<|effort:medium|>`, `<|effort:high|>`).
  2. ***Budget Forcing* na inferência:** impor um limite de tokens de pensamento (no modo `low`, força o fechamento `</|think|>` cedo; no modo `high`, se tentar parar cedo demais, injeta `"Espere, vamos conferir..."` para continuar raciocinando).
  3. **Integração com o Experimento 1 (*Looped Transformer*):** combinar pensamento em texto (`<|think|>`) com esforço latente (`k` voltas no bloco recorrente).

### Experimento 8 — Suporte a Visão (*Vision-Language Model* / Multimodal)
- **Ideia (arquitetura estilo LLaVA / `mmproj`):** adicionar "olhos" ao `llama-khaos` sem precisar re-treinar o modelo de linguagem do zero:
  1. **Encoder visual congelado** (ex.: **SigLIP** ou **CLIP ViT** leve) que transforma uma imagem em uma sequência de vetores (*visual patches*).
  2. **Projetor multimodal (`mmproj` — um MLP simples de 2 camadas)** que projeta esses vetores visuais para o `hidden_size` (`768`) do nosso Llama, entrando como "tokens de imagem" antes do texto do usuário.
- **Treino em 2 estágios (factível na RTX 5060 Ti!):**
  - *Estágio 1 (Alinhamento):* congela encoder visual e LLM; treina **só o `mmproj`** em pares `(imagem, legenda em pt-BR)`.
  - *Estágio 2 (SFT visual):* ajusta `mmproj` + LLM em perguntas e respostas sobre imagens em pt-BR.
- **Compatibilidade `llama.cpp`:** esse é exatamente o padrão suportado nativamente pelo `llama.cpp` com arquivo **`mmproj-f16.gguf`** acoplado ao `.gguf` do LLM!

### Experimento 9 — MTP (*Multi-Token Prediction*) e *Speculative Decoding*
- **Ideia:** adicionar uma cabeça auxiliar leve que prevê não apenas `t+1`, mas também `t+2` (e opcionalmente `t+3`).
- **Duplo ganho:** no pré-treino, a *loss* auxiliar força o modelo a planejar um passo adiante (melhorando a `val_loss`); na inferência, a cabeça MTP vira um ***drafter* gratuito para *speculative decoding***, acelerando a geração de tokens!

### Experimento 10 — *Tool Calling* / Saída JSON Estruturada (via SFT)
- **Ideia:** sem alterar nada na arquitetura do `model.py`, adicionar tokens especiais de ferramenta e treinar uma etapa de SFT com exemplos sintéticos/abertos de chamada de função (`tool_call` / `tool_response`) e JSON estruturado em pt-BR.

### Experimento 11 — Treino em `NVFP4` (4 bits nativo na Blackwell `sm_120`)
- **Ideia:** aproveitar os Tensor Cores **`NVFP4` (4 bits)** nativos da RTX 5060 Ti (mantendo pesos mestres em `fp32` e usando *stochastic rounding* nos gradientes), medindo no Mini-Lab `22M` o ganho real de `tok/s` e VRAM vs. o impacto em `val_loss` comparado com `bf16` e `FP8`.

### Experimento 12 — **`Muon-Gate`** *(experimento autoral: Noise-Gated Muon com Cosine Schedule)*
- **Hipótese:** o `Muon` padrão amplifica até a cauda de chiado estatístico (menores valores singulares) para volume `1`, o que pode atrapalhar o ajuste fino na reta final do treino.
- **Ideia:** usar `Muon` **100% puro** durante o warmup / fase inicial (`β = 0`) e, conforme o `lr` entra no *cosine decay*, subir suavemente `β` (`0 → β_max`) ativando um **Noise Gate espectral cúbico** antes do Newton-Schulz (`X_gated = (1 - β) * X + β * (X @ (Xᵀ @ X))`), silenciando o chiado sem SVD e sem memória extra!
- **Calibração Fase 2 (`gate_max = 0,5`):** os testes da Fase 1 mostraram que `gate_max = 1,0` vence com folga em arquiteturas ruidosas (`depth_rnn`, `-0,0117`), mas pode ser agressivo demais acima de `0,75` em redes limpas (`looped_k2 + x0_skip`, onde vencia até `gate=0,45` e perdia no final). Testar `gate_max = 0,5` cirurgicamente nos casos em que perdeu e ganhou!

### Experimento 13 — **`depth_mhc` / Rascunho 2-Pistas Linear (sem `tanh`)**
- **Motivação:** o teste da GRU clássica (`depth_rnn`) mostrou que `tanh` + combinação convexa `(1 - z) * s + z * h` estrangula a pista residual.
- **Ideia (inspirada em DeepSeek `mHC` e `minGRU`):** manter a pista principal `x = x + delta` **100% intacta** e rodar em paralelo um **embedding de rascunho `m`** (`384` dims, inicializado num vetor aprendível `m0`), atualizado ao longo das 10 camadas **apenas com multiplicação + soma (sem `tanh`!)**: `m = apagar * m + escrever * delta`, entrando nas camadas seguintes via `x + ler * m`.

---

## 3. Mapa de Escala Futura (além do `0.1B`)

Referência prática baseada na RTX 5060 Ti (16 GB) e em créditos do Google Colab:

| Modelo alvo | Tokens (Chinchilla) | Hardware sugerido | Tempo estimado | Observações |
| :---: | :---: | :--- | :---: | :--- |
| **`0.1B`** *(atual)* | `2B` | RTX 5060 Ti (local) | ~11–12 h | Ponto doce local (`5,44 GiB` VRAM) |
| **`0.3B`** | `6B` | RTX 5060 Ti (local) **ou** Colab H100 | ~4–5 d *(local)* / ~9 h *(H100)* | Cabe em 1 única sessão de H100 (~160 créditos) |
| **`0.5B`** | `10B` | Colab H100 | ~20–25 h | Cabe em ~360–450 créditos, mesmo código PyTorch |
| **`1.0B`** | `20B` | Colab TPU v6e-1 *(ou cluster 4–8× H100)* | ~75–85 h *(TPU v6e-1)* | ~310–350 créditos na TPU v6e-1 (requer port para PyTorch/XLA ou JAX) |

---

## 4. Receita `Khaos-v2` sob medida para a RTX 5060 Ti (16 GB Blackwell + 31 GiB RAM)

Como escalar capacidade, contexto e volume de dados **sem sair da nossa máquina local**, atacando os 3 gargalos ao mesmo tempo (VRAM fixa, VRAM de contexto e tempo/FLOPs):

1. ***Deep & Thin* + Loop fixo (`k = 2`) com `RMSNorm` por volta:** ~`300M–350M` parâmetros físicos com profundidade lógica de `24–28` camadas (desenrolável para GGUF se mantivermos blocos Llama puros).
2. **Atenção Híbrida (`3:1` *Sliding Window* `512` + *Full Attention*) + `QK-Norm`:** destrava contexto de `2.048–4.096` tokens sem explodir VRAM e estabiliza *learning rates* mais altos.
3. **Skip direto `x0` + Otimizador `Muon` (matrizes 2D) + `AdamW 8-bit` (embeddings):** reduz o estado fixo de `~16 B/param` para `~6–8 B/param` e acelera a convergência em tokens (~30–50%).
4. **Treino em `FP8` nativo da Blackwell (`sm_120`, via `torchao`):** aproveita os Tensor Cores FP8 da RTX 5060 Ti para ganhar ~`1,5×–1,8×` em `tok/s` e absorver muito mais dados no mesmo tempo de relógio.
5. **Tabela de *N-gram / Per-Layer Embeddings* na RAM da CPU (`31 GiB`):** uma tabela esparsa de memória factual/lexical (`~500M` params de lookup) morando na RAM do sistema — quase zero custo em VRAM e FLOPs, turbinando memória enciclopédica de nomes próprios e fatos!

| Dimensão | `llama-khaos-0.1-br` (`v1`) | `Khaos-v2` (alvo na 5060 Ti) |
| :--- | :---: | :---: |
| **Parâmetros físicos na GPU** | `100M` | **`300M–350M`** *(+ lookup N-gram na RAM)* |
| **Profundidade efetiva** | `14` camadas | **`24–28` camadas** *(loop `k = 2`)* |
| **Contexto** | `1.024` tokens | **`2.048–4.096` tokens** |
| **Dados de treino** | `2B` tokens | **`6B–10B` tokens** |
| **VRAM estimada** | `5,44 GiB` | **`~10–12 GiB`** |
| **Tempo estimado** | ~`11–12 h` | **~`2 a 3 dias`** |

---

## 5. Fontes Abertas pt-BR para Escalar (`v2` e Contexto Longo `4k–32k`)

Para ir além dos `2,2B` tokens da v1 e alimentar contextos longos (`4k–32k`) mantendo a regra de **dados 100% abertos e limpos**:

1. **CAPES — Catálogo de Teses e Dissertações (`dadosabertos.capes.gov.br`, 2021–2024):**
   - **Ganho imediato (sem scraper):** os CSVs oficiais já trazem os **resumos completos (`DS_RESUMO`)** em português acadêmico impecável e texto puro!
   - **Textos integrais (`4k–32k`):** coletar PDFs via **OAI-PMH / BDTD** (protocolo aberto padrão dos repositórios universitários brasileiros, mais limpo e respeitoso que scraping HTML), respeitando licenças e *rate-limit*, e converter `PDF → texto limpo` (`pymupdf` / `docling`, removendo cabeçalhos, paginação e referências quebradas).
2. **Livros em domínio público:**
   - O [Portal Domínio Público](http://www.dominiopublico.gov.br/) e a [Coleção Digital Machado de Assis](https://machado.mec.gov.br/obra-completa-lista) são pontos de partida para literatura brasileira histórica.
   - No [Project Gutenberg](https://www.gutenberg.org/ebooks/offline_catalogs.html), filtrar o CSV por `Type = Text` e `Language = pt`. Conferir a variante do português e a data da obra ou tradução. O ano do GUTINDEX e o campo `Issued` indicam a entrada do eBook no catálogo. Verificar o domínio público no Brasil para a edição escolhida.
3. **Legislação Federal Brasileira (LexML / Dados Abertos do Senado):**
   - Documentos longos, estruturados e em português jurídico formal (verificando sempre os termos abertos por fonte; evitar scraping sem licença clara).

### 5.1 Documentos integrais em pt-BR

Queremos complementar o `GigaVerbo v2 (edu_high)` com textos que preservem a sequência de ideias de uma obra inteira. A prioridade é prosa brasileira contemporânea, incluindo ficção, crônicas, ensaios e divulgação científica. As fontes abaixo são candidatas para uma coleta futura.

| Fonte | Como encontrar textos para avaliar |
| :--- | :--- |
| [MEC Livros](https://meclivros.mec.gov.br/) | Usar o catálogo para identificar títulos e procurar edições abertas em outros acervos. A [política do acervo](https://meclivros.mec.gov.br/institucional/politica-do-acervo) inclui obras com direitos reservados. |
| [Desleituras](https://desleituras.com.br/desleituras/issue/archive) | Procurar a seção de contos e crônicas em cada edição. [*Dormente*, de Susan Blum (2021)](https://desleituras.com.br/desleituras/article/view/32) oferece texto completo sob CC BY 4.0. |
| [Directory of Open Access Books (DOAB)](https://doabooks.org/) | Combinar [filtros de idioma, ano, editora e licença](https://doabooks.org/en/researchers/faq). Começar por português, editoras brasileiras, publicações a partir de 2015 e CC BY 4.0. Priorizar ensaios e divulgação científica. |
| [Conta pra Mim (MEC)](https://alfabetizacao.mec.gov.br/contapramim) | Usar a literatura infantil como complemento. A [coleção anunciada](https://abrelivros.org.br/site/mec-lanca-a-colecao-conta-pra-mim/) tem 40 títulos. A ficha de [*Curupira* (2020)](https://alfabetizacao.mec.gov.br/images/conta-pra-mim/livros/versao_digital/curupira_versao_digital.pdf#page=2) indica CC BY 4.0. Conferir a disponibilidade e a licença de cada livro. |

**Busca de versões abertas dos títulos do MEC.** Trabalhar com a lista pública de títulos, autores, tradutores, editoras, anos e ISBNs disponíveis. Buscar pelo ISBN e por título + autoria nos sites das editoras, dos autores e em repositórios institucionais. Uma edição aberta pode ter outra tradução ou revisão. Registrar a ficha do MEC como referência de descoberta e a fonte da edição efetivamente obtida como origem do texto.

**Curadoria por edição.** Conferir a licença na ficha e no próprio arquivo, inclusive para traduções e material editorial. Aplicar a [política de licenças do projeto](32-curadoria-dados-e-licencas.md) e deixar pendentes os casos com informações divergentes. Registrar autoria, edição, URLs, licença, data de coleta, SHA-256, filtros e contagens de documentos e tokens. Verificar se o texto está completo e preservar a ordem dos capítulos, parágrafos e diálogos.

**Pré-treino e SFT.** Separar obras inteiras para avaliação antes de dividir os textos em janelas ou gerar exemplos. Agrupar edições da mesma obra e verificar sobreposição com o GigaVerbo, os demais dados de treino e os benchmarks.

- **Etapa final do pré-treino.** Testar uma proporção maior de documentos integrais nos últimos 10% dos tokens. Comparar com a mistura original a partir do mesmo checkpoint e com o mesmo orçamento de tokens. Medir a perda em obras reservadas e na validação geral em pt-BR.
- **SFT opcional.** Usar trechos das obras de treino para gerar perguntas de compreensão, resumos e exercícios de reescrita. Vincular cada exemplo à obra e ao trecho de origem, preservar a atribuição e verificar se a resposta se sustenta no texto.
