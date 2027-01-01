# 03a — Manifesto de Fontes (`configs/v2/datasets_manifest.json`)

> **Arquivo documentado:** [`configs/v2/datasets_manifest.json`](../../configs/v2/datasets_manifest.json)  
> **Etapa pai:** [03 — Dados Abertos da `Khaos-v2`](03-dados-abertos-v2.md)

---

## 1. Papel deste arquivo
Concentra em um único JSON versionado no Git **todas** as decisões sobre fontes de dados, licenças, orçamentos de download e fronteiras de isolamento entre treino e avaliação. Nenhum script de download ou tokenizador tem caminhos ou proporções *hardcoded* — todos leem este arquivo.

---

## 2. Estrutura do JSON (seção por seção)

1. **`mixture_weights`:** declara a meta oficial da `Khaos-v2` (`pt_br: 0.55`, `python: 0.30`, `en_tech: 0.15`). Validado em runtime para somar exatamente `1.0`.
2. **`presets`:** define dois orçamentos de bytes brutos UTF-8:
   - `tokenizer` (`~350 MB` totais): `130 MB` GigaVerbo + `35 MB` SciELO + `17 MB` Wiki + `8 MB` BDTD + `105 MB` Python + `55 MB` EN técnico.
   - `pretrain`: expande apenas as fontes remotas (`3,4 GB` brutos Python + `2,1 GB` EN ≈ `2,5 GB` no disco em Parquet `zstd`) para o piloto `60M` e o `150M`.
3. **`sources`:** registra cada uma das `6` fontes com:
   - `origin`: `"local"` (PT-BR já coletado via `v1`/`curation/`) ou `"huggingface_stream"` (Python/EN);
   - `reproduce_with`: qual script reproduz cada fonte local do zero (`scripts/download_data.py`, `curation/collect_scielo.py`, `curation/collect_bdtd.py`);
   - `license`, `text_column`, `max_fraction` (`0.8` no SciELO para isolar a cauda final de `20%`) e `eval_reserved_note`.
4. **`eval_excluded_benchmarks`:** lista explícita dos `7` benchmarks oficiais (`calame-pt`, `mbpp`, `enem_challenge`, `bluex`, `assin2`, `m_hellaswag`, `m_arc`) que jamais podem vazar para o treino.

---

## 3. Como é validado
Os invariantes do manifesto (soma de pesos `= 1.0`, licenças preenchidas, `text_column` presente e benchmarks na lista de exclusão) são testados automaticamente em [`tests/v2/test_data_sources.py`](../../tests/v2/test_data_sources.py).
