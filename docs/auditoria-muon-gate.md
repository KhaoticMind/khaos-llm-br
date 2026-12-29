# Auditoria do estudo Spectral-Gated Muon

Comparei o [dossiê original](../experiments/muon_gate/README.md) no commit `2a03349` com o [repositório independente](../../spectral-gated-muon/README.md) no commit `8ff23b5`. A avaliação cobre o [manuscrito](../../spectral-gated-muon/paper/main.tex), os resultados, o código de treino, os testes e a documentação. Os links entre repositórios pressupõem dois clones vizinhos.

## Parecer

O estudo tem material para um artigo sobre resultados negativos em otimização. A contribuição mais sólida é mostrar que o filtro forte, aplicado após o aquecimento, pode prejudicar o treino e que a escolha da taxa de aprendizado muda substancialmente o resultado no Llama-22M. O controle M2 e a repetição em novas sementes tornam o estudo especialmente informativo.

Recomendo **revisão maior antes da submissão**. Os resultados agregados são verificáveis e o pacote executa o otimizador. Para repetir os treinos, um terceiro ainda precisa reconstruir o ambiente, localizar o código original e descobrir parâmetros ausentes. A explicação causal e a alegação de equivalência no LLM excedem a evidência disponível.

| Dimensão | Avaliação | Evidência |
| --- | --- | --- |
| Fidelidade dos resultados | Alta | 11 JSONs idênticos byte a byte, 266 treinos e quatro sondas M1. |
| Desenho experimental | Bom | Pareamento, controle de norma, novas sementes e distinção entre exploração e confirmação. |
| Interpretação | Revisão maior | A comparação direta M2–Gate é inconclusiva. O horizonte curto e o longo usam sementes diferentes. |
| Reprodução das análises | Parcial | O script cobre os resultados centrais da v2. Há números e afirmações fixos no texto e nas figuras. |
| Reprodução do treino | Incompleta | Faltam os executores, a configuração dos dados e a correspondência entre implementações. |
| Apresentação | Boa estrutura | O artigo explica a hipótese e o controle. Precisa de revisão de precisão, referências e diagramação. |

## Inventário e rastreabilidade

| Série | Treinos | Cobertura |
| --- | ---: | --- |
| CIFAR-100 v1 | 72 + 24 | Três variantes da família Muon e EchoMuon, dois níveis de ruído, quatro taxas e três sementes. |
| Tiny ImageNet v1 | 64 | 32 combinações na semente 42 e 32 execuções adicionais nas sementes 43–46. A semente de seleção entra na média de cinco. |
| Llama v1 | 24 | Oito taxas para três métodos, semente 42. |
| Tiny ImageNet v2 | 40 + 20 | Quatro métodos em dez sementes e quatro variantes adicionais em cinco das mesmas sementes. |
| Llama v2 | 13 + 9 | Nove combinações de método e taxa, quatro variantes adicionais e três métodos em três novas sementes. |

Os dois JSONs ausentes são o parcial de 33 execuções de CIFAR e o resumo de um treino BF16 separado. A exclusão é razoável se o escopo for explicitado. O total de 266 contabiliza registros de treino, com reutilização de controles em análises posteriores. A sonda M1 usa quatro estados do modelo, inclusive um AdamW externo à bateria. O artigo deve listar essa procedência.

O [guia de reprodução](../../spectral-gated-muon/benchmarks/README.md) oferece uma sonda sintética e um link genérico para o projeto original. Os executores de [CIFAR](../experiments/muon_gate/bench_vit_cifar.py), [Tiny ImageNet](../experiments/muon_gate/bench_tiny_imagenet.py), [LLM](../experiments/muon_gate/bench_llm_sweep.py) e [M1](../experiments/muon_gate/probe_gradient_snr.py) estão no projeto original. O benchmark de MLP-Mixer também ficou fora e não há série correspondente entre os 266 registros.

## Resultados recalculados

Calculei diferenças por semente, com a primeira variante menos a segunda. Usei o desvio padrão amostral das diferenças, intervalo bilateral de Student de 95% e teste t pareado bilateral. Os intervalos são individuais, sem correção por multiplicidade. Em acurácia, valores positivos favorecem a primeira variante. Em perda, valores negativos a favorecem.

| Comparação | n | Diferença média | IC 95% | p |
| --- | ---: | ---: | ---: | ---: |
| Tiny v1, Gate − Muon, Top-1 | 5 | +0,236 pp | [+0,110, +0,362] | 0,00655 |
| Tiny v2, Gate − Muon, Top-1 | 10 | +0,083 pp | [−0,175, +0,341] | 0,4846 |
| Tiny v2, M2 − Muon, Top-1 | 10 | +0,190 pp | [−0,046, +0,426] | 0,1014 |
| Tiny v2, M2 − Gate, Top-1 | 10 | +0,107 pp | [−0,219, +0,433] | 0,4764 |
| Tiny v2, M2 − Gate, perda | 10 | −0,00045 | [−0,00682, +0,00592] | 0,8766 |
| Tiny v2, EchoMuon − Gate, perda | 10 | −0,00724 | [−0,01473, +0,00025] | 0,0565 |
| Tiny v2, constante s³ − Muon, Top-1 | 5 | −5,826 pp | [−6,340, −5,312] | 6,08 × 10⁻⁶ |
| Tiny v2, constante s⁵ − Muon, Top-1 | 5 | −9,010 pp | [−9,419, −8,601] | 4,27 × 10⁻⁷ |
| Llama v2, Gate − Muon, perda BF16 | 3 | −0,000217 nat | [−0,002801, +0,002368] | 0,7529 |
| Llama v2, EchoMuon − Muon, perda BF16 | 3 | +0,000473 nat | [−0,006619, +0,007566] | 0,8010 |

### O que o M2 permite concluir

O M2 calcula dois updates sobre o **mesmo momentum da própria trajetória** e redimensiona a direção do Muon. Depois que os pesos divergem, o M2 e o Gate recebem gradientes diferentes. A norma do M2 acompanha a do Gate hipotético naquele estado, não a do treino separado do Gate.

Contra o Muon, o M2 vence em 9/10 sementes. O teste de sinais bilateral dá p = 0,0215 e o teste da diferença média dá p = 0,1014. Os testes respondem a perguntas diferentes. Contra o Gate, o M2 vence em 6/10 na acurácia e 7/10 na perda. Os dois intervalos abrangem zero. A hipótese de que a escala contribui para o resultado é plausível. A frase de que todo o ganho veio da contração escalar deve sair do resumo e da conclusão.

A comparação de 5/5 vitórias do M2 na ablação usa um subconjunto das dez sementes. A diferença de +0,32 pp nesse subconjunto é uma análise secundária. Declare o desfecho primário, os contrastes planejados, a família de testes e a correção escolhida. Por exemplo, com três testes de sinais contra Muon na acurácia, o primeiro p ajustado por Holm seria 0,0645. Esse exemplo ilustra a sensibilidade à escolha da família.

O artigo usa “pre-registered” sem apresentar protocolo datado, registro ou commit anterior à coleta. A taxa fixa e as sementes novas estão documentadas. Publique o registro se existir. Caso contrário, descreva o protocolo como avaliação com taxa fixada após a exploração. A menor entropia cruzada do EchoMuon também não basta para afirmar melhor calibração. Essa afirmação exige métricas próprias de calibração.

### O que o M1 mede

O código calcula a projeção assinada `(uᵢᵀ G_B vᵢ) / σᵢ` usando a SVD de outro lote. Esse quociente pode ultrapassar 1 em módulo e é sensível a valores singulares pequenos. No passo zero publicado, a média da cauda é −4,5624. Convém definir a medida explicitamente e tratá-la como indicador de concordância, sem lhe atribuir uma estimativa direta de sinal sobre ruído.

O rank efetivo vem da EMA dos quatro primeiros lotes, com coeficiente 0,05 e inicialização pelo primeiro gradiente. Os quatro restantes formam a referência para o cosseno. O artigo perdeu uma informação central do dossiê. No início, o cosseno sobe de 0,10859 para 0,22128 e 0,25021 enquanto o rank cai de 270,6 para 40,8 e 12,0. O gradiente bruto tem cosseno 0,38200. Essa tensão entre alinhamento e diversidade merece uma figura conjunta.

O M1 mede um Llama em CPU com Newton–Schulz FP32. A ablação mede um ViT. Além disso, o gate constante começa depois de 300 passos de aquecimento em Tiny e de 200 no LLM. A associação com o rank inicial é uma hipótese mecanística. Para testá-la diretamente, registre rank, razão de normas e alinhamento no próprio ViT imediatamente antes e depois da ativação, em várias sementes. Compare também um controle M2 com gate constante.

A grade publicada contém cinco variantes de gate, com dois expoentes, duas intensidades constantes e uma rampa. Falta a célula p = 2, constante 0,5 para uma grade completa de dois expoentes por três regimes. O nome “2 × 3” precisa ser definido ou substituído. As quedas de 5,83 e 9,01 pp são grandes em todas as cinco sementes. O teste de sinais bilateral para 5/5 dá 0,0625, o que ajuda a contextualizar os valores muito pequenos do teste t.

### Llama e taxa de aprendizado

Na v1, a perda do Muon foi 3,52907 em 1e-3, 3,39053 em 6e-3 e 3,38913 em **8e-3**. O artigo atribui o último valor a 6e-3. Corrigir o texto e a legenda da figura 4. Na v2, 6e-3 foi a melhor das três taxas testadas para os três métodos principais a 2.000 passos. A seleção usou a semente 42, também presente na v1. As sementes 101–103 são novas para a etapa longa.

A comparação de 3,20709 com 3,15894 combina uma referência externa do [estudo de modelos recorrentes](../experiments/routed_loop/README.md) com a média de três sementes da v2. O primeiro valor aparece na documentação, sem registro correspondente no pacote independente. A v2 mede o melhor checkpoint selecionado em FP8, reavaliado em BF16. A seleção usa janelas dependentes da semente e a reavaliação usa uma referência fixa. Para atribuir −0,04815 nat exclusivamente à taxa, repetir 1e-3 e 6e-3 nas mesmas sementes, com seleção e avaliação idênticas. Isso também testa se o ótimo curto se mantém no horizonte longo.

Os 2.000 e 6.700 passos correspondem a 131.072.000 e 439.091.200 tokens. O resultado curto do EchoMuon vem de uma semente e o longo de outras três, com cronogramas diferentes. A diferença observada muda de sinal. Uma trajetória pareada ao longo do treino permitiria testar o efeito do horizonte. A razão de 20 tokens por parâmetro é uma referência inspirada em Chinchilla. O ótimo para este modelo de 22M e este corpus não foi estimado. [Hoffmann et al.](https://arxiv.org/abs/2203.15556)

As médias 3,15894, 3,15872 e 3,15941 diferem na quarta casa decimal. Os intervalos mostram a incerteza. Para afirmar equivalência, definir margem prática antes da análise e dimensionar a amostra. A razão de cerca de sete entre os desvios padrão corresponde a cerca de 50 entre as variâncias. O Muon teve maior throughput médio e empatou com Gate no pico registrado de 3,38 GiB. Gate teve a menor perda média. A dominância estrita de Pareto não decorre desses resultados.

## Código, memória e paridade

Executei os seis testes do pacote em CPU com Python 3.13.5 e PyTorch 2.16.0+cu132. Todos passaram. A paridade com Muon vale para β = 0 nos casos testados. O teste de M2 usa tolerância de 0,1% e o de EchoMuon verifica finitude. O pacote declara torch ≥ 2.6, sem demonstrar compatibilidade dessa faixa com os testes. Fixar a versão validada e publicar uma matriz de compatibilidade. [API do Muon no PyTorch](https://docs.pytorch.org/docs/2.16/generated/torch.optim.Muon.html)

Comparei ainda [experiments/common.py](../experiments/common.py) com [optimizers.py](../../spectral-gated-muon/src/spectral_muon/optimizers.py) usando parâmetros FP32 zerados de 64 × 128, semente 42, gradientes normais idênticos, LR 0,006, decay 0,1 e cinco passos. A diferença relativa foi medida como norma da diferença dividida pela norma do parâmetro original.

| Variante | Passo 1 | Passo 5 |
| --- | ---: | ---: |
| Muon nativo versus β = 0 | 0 | 0 |
| Gate β = 1, p = 1 | 0 | 0 |
| M2 β = 1 | 0,2513% | 0,1857% |
| EchoMuon com intervalo 100 em ambos | 0,3066% | 0,2613% |

O M2 do pacote calcula a razão em FP32, enquanto o original do LLM usa a precisão da saída de Newton–Schulz. O EchoMuon original do LLM atualiza a base antes de incorporar o gradiente a cada 100 passos. O pacote começa no primeiro passo, usa intervalo padrão 25 e outra regra de normalização. O Tiny usa ainda outra implementação, com Newton–Schulz em FP32 na T4. Essas diferenças impedem atribuir todos os resultados à classe publicada. Preservar as versões históricas e testar cada uma contra a implementação de referência.

O filtro não acrescenta um buffer persistente de momentum. Ele aloca temporários, incluindo a matriz de Gram e o produto filtrado. Com Gram novo, p = 1 requer dois produtos matriciais e p = 2 requer três. Substituir “zero-extra-VRAM” por “sem estado persistente adicional do otimizador”. O pico arredondado do treino inteiro não mede o custo isolado do passo. Em Tiny v2, o tempo médio sobe de 271,65 s para 297,57 s com Gate e 411,29 s com M2.

O polinômio de Newton–Schulz com cinco iterações aproxima a ortogonalização. A monotonicidade do pré-filtro em aritmética exata não garante monotonicidade da composição nem redução universal da norma. O [teste sintético](../../spectral-gated-muon/benchmarks/probe_synthetic_svd.py) com semente 42 produziu cauda 0,825 → 0,129 em p = 1, β = 1. A média intermediária foi 1,158. O artigo cita 0,719 → 0,105 e 0,86. O valor 0,105 apareceu em p = 2. A ordem do rank também muda nesta sonda, de 37,42 em p = 1 para 39,62 em p = 2. Registrar precisão, semente, método e resultados gerados pelo código efetivamente distribuído.

## Reprodução e publicação

O script de análise executou e os quatro SVGs regenerados foram idênticos aos publicados. Os títulos e subtítulos incluem conclusões fixas. O LaTeX contém tabelas e uma figura PGFPlots preenchidas manualmente. A reprodução dos números da v1, a comparação direta M2–Gate, os intervalos do LLM e a geração das tabelas LaTeX não estão no [script de análise](../../spectral-gated-muon/scripts/analyze_all.py). A integração de Simpson aproxima o p do teste t. A saída arredonda valores pequenos a 0,0000. Recomendo uma função de sobrevivência de Student, notação científica e validação de chaves únicas, sementes, taxas e pares completos.

O [Makefile](../../spectral-gated-muon/paper/Makefile) requer pdflatex e BibTeX. O ambiente não tinha pdflatex e o PDF não estava presente. A compilação e o ajuste das tabelas à largura da página permanecem por verificar. O artigo tem uma figura própria e o README apresenta quatro SVGs. A legenda da figura 4 repete a atribuição incorreta da taxa da v1.

### Roteiro mínimo para uma reprodução independente

1. Publicar um manifesto por execução com versão do código, comando, semente, hardware, precisão, parâmetros, métricas, checkpoint selecionado e hashes. Distinguir a versão histórica da versão corrigida. O benchmark atual de LLM inclui 1e-2 por padrão, ausente nos 13 registros da v2.
2. Incluir executores ou fixar uma dependência do projeto original por commit com comandos completos. Fornecer um ambiente resolvido com PyTorch, CUDA, bibliotecas de dados, FP8 e compilação. Documentar as diferenças de precisão e as regras de atualização do EchoMuon.
3. Documentar o [corpus real](10-etapa-3-shards.md). O treino combina GigaVerbo v2 edu_high 00000–00002 e seis shards de Wikipédia pt 20231101. A validação usa edu_high 00004. O BPE de 16.384 tokens foi treinado no shard 00000. Informar revisões, licenças, hashes, ordem dos shards, EOS, janelas de avaliação e como obter os checkpoints M1. O artigo menciona apenas GigaVerbo.
4. Explicitar a arquitetura e os grupos de parâmetros. O Llama tem 22.028.160 parâmetros, 10 camadas, dimensão 384, intermediária 1.024, seis cabeças de consulta e duas KV, embeddings compartilhados. Usa 16 × 4 × 1.024 tokens por passo, clipping 1, aquecimento 200, decay 0,1 e AdamW para os demais parâmetros. A taxa do AdamW acompanha a do Muon. Descrever também os ViTs, aumentos, ruído, particionamento e regras de seleção. Em CIFAR, a perda citada é de teste em 4e-3 e o melhor Top-1 pode vir de outra taxa. A seleção no teste torna essa análise exploratória.
5. Gerar tabelas e figuras a partir de uma única análise. Verificar o PDF em ambiente limpo e anexar um guia com resultados esperados, tolerâncias, tempo e memória por etapa. Oferecer um teste rápido sem GPU e uma receita completa para cada bateria.

### Verificações locais

No repositório independente, com o ambiente Python do projeto original ativo, executei os equivalentes de:

```bash
PYTHONPATH=src OMP_NUM_THREADS=2 python -m pytest -q -p no:cacheprovider
python scripts/analyze_all.py
PYTHONPATH=src OMP_NUM_THREADS=2 python benchmarks/probe_synthetic_svd.py
python scripts/generate_figures.py
```

A geração de figuras e a tentativa de compilação ocorreram em cópia temporária. No projeto original, o teste sintético do Tiny completou os nove métodos. A sonda M1 no passo zero reproduziu os valores de rank, cosseno EMA e concordância do top 10% publicados. A cauda variou de −4,5624 para −4,4246. O comando exige acumulação 2, pois o padrão 4 produz 16.384 tokens por lote. Os três checkpoints locais indicam os passos esperados de 2.000 e 6.700. Não foram repetidos os treinos nem as três sondas de checkpoints.

```bash
OMP_NUM_THREADS=2 .venv/bin/python experiments/muon_gate/bench_tiny_imagenet.py --smoke-test
OMP_NUM_THREADS=6 .venv/bin/python experiments/muon_gate/probe_gradient_snr.py \
  --init-only --grad-accum 2 --out /tmp/muon-m1-init.json
```

## Conclusão sugerida para o artigo

Nos modelos e orçamentos avaliados, a filtragem espectral forte após o aquecimento reduziu a acurácia no Tiny ImageNet e aumentou a perda no Llama-22M em uma execução curta. A rampa cosseno evitou as grandes quedas observadas com o filtro constante. A vantagem exploratória do Gate em visão ficou incerta nas dez novas sementes. O controle de norma sugere que a escala do passo merece investigação, e a comparação direta com o Gate deixa em aberto a contribuição da direção. No Llama-22M, a escolha da taxa teve grande efeito na varredura curta. Em aproximadamente 20 tokens por parâmetro, as três sementes disponíveis permitem recomendar o Muon pela velocidade observada, com incerteza sobre diferenças pequenas de perda.
