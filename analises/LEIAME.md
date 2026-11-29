# Análises exploratórias

Medições feitas **fora do notebook** para decidir, com números, o que entra nele. Cada script lê os dados reais de `dados/` (sem Spark) e o resultado fica gravado ao lado, em `resultados_*.txt`.

| Script | Decisão | O que mede |
|---|---|---|
| `imputacao_por_faixa.py` | D2 | acerto da imputação de gênero por número de avaliadores: chute (Drama), contagem com peso 1/N^α e kNN; média e desvio-padrão entre as 5 partes; mínimo de avaliadores pelo critério de 10 pontos |
| `imdb.py` | D2 e D4 | cobertura do IMDb, concordância de gêneros e de ano com o MovieLens, teste externo do kNN nos filmes sem gênero |
| `chave_imdb.py` | D2 (proposta 2-C) | conferência automática da chave MovieLens → IMDb em todos os filmes: título, ano e tipo, validados pela concordância de gêneros contra uma chave sorteada; margem de erro dos gêneros e dos anos preenchidos; efeito por usuário; lista dos filmes sem gênero mais avaliados que a regra não confirma (substitui a conferência à mão) |
| `casos_sem_tratamento.py` | D6 (proposta 3) | o que continua sem tratamento depois do IMDb (filmes sem gênero, sem ano e títulos repetidos), o peso de cada caso em avaliações e por usuário, e o teste do kNN nos curtas |
| `pca_criterios.py` | D7 (proposta 4) | PCA como no método da disciplina (min-max, centralizado, covariância) e o d′ de cada critério: % acumulada, broken-stick, Kaiser em escala, D2 e MLE; distribuição das distâncias no min-max e no PCA de cada d′ (`--com-dp-genero` acrescenta o desvio por gênero) |
| `atributos_por_genero.py` | D7 (proposta 4) | cobertura e redundância da média e do desvio-padrão da nota por gênero em cada usuário, com e sem encolhimento |
| `dimensao_por_genero.py` | D7 (proposta 4, item 10) | dimensionalidade intrínseca e d′ do PCA no público de cada gênero (10% mais altos), com n igual, pareamento por atividade, usuários sorteados e placebo; prévia num vetor revisado aproximado, com a regra antiga ⌈D2⌉ + 1; o estudo final está na 3.5-c do notebook |
| `preencher_genero_distribuicao.py` | D8 (proposta 5) | se preencher o gênero dos filmes sem gênero (1/√N, versões fracionárias, gênero mais comum, distribuição do catálogo) mantém a distribuição: em curtas com gênero conhecido, escondido, mede a distância da distribuição verdadeira e o erro no perfil de cada usuário |
| `confiabilidade_desvio_relativo.py` | D9 | quanto do desvio relativo por grupo é sinal: confiabilidade metade-metade (avaliações sorteadas em duas metades, Spearman-Brown) dos 13 desvios relativos, das 13 proporções fracionárias e do desvio geral da nota; zeros do desvio bruto por gênero e quantos vêm de 2 ou 3 avaliações |
| `custo_p2_excluidos.py` | D8 | custo para a P2 da exclusão dos 240 filmes sem gênero: quantos têm avaliações positivas (nota ≥ 4,0), quais passam dos suportes de 0,1% e 1% dos usuários e, para comparar, quantos filmes do catálogo chegam a esses suportes (cauda longa) |

Para rodar (da raiz do repositório):

```bash
.venv/bin/python scripts/baixar_dados.py --imdb
```

```bash
cd analises && ../.venv/bin/python imputacao_por_faixa.py && ../.venv/bin/python imdb.py && ../.venv/bin/python chave_imdb.py && ../.venv/bin/python casos_sem_tratamento.py
```

Os das revisões de 26/11 a 29/11/2026 (D7 a D9); `preencher_genero_distribuicao.py` e `custo_p2_excluidos.py` usam o recorte do IMDb:

```bash
cd analises && ../.venv/bin/python pca_criterios.py && ../.venv/bin/python atributos_por_genero.py && ../.venv/bin/python dimensao_por_genero.py && ../.venv/bin/python preencher_genero_distribuicao.py && ../.venv/bin/python custo_p2_excluidos.py && ../.venv/bin/python confiabilidade_desvio_relativo.py
```

Arquivo do IMDb usado nos resultados gravados: `title.basics.tsv.gz` baixado em 18/11/2026, MD5 `694fa9cd5bad4d6f3f94384b7ed61c74`. O IMDb atualiza o arquivo todo dia, então um download novo pode mudar os números na última casa.
