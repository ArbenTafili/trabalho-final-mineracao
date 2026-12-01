# MovieLens 25M — Trabalho Final de Mineração de Dados

Trabalho final da disciplina de Mineração de Dados, organizado pelo processo KDD (seleção → pré-processamento → transformação → mineração → interpretação) sobre o [MovieLens 25M](https://grouplens.org/datasets/movielens/25m/).

- **P1:** agrupamento de usuários por perfil (proporções de gêneros, nota média etc.).
- **P2:** recomendação de filmes por padrões frequentes (A-Priori e regras de associação), dentro de cada perfil da P1.

O notebook vai da seleção à **seção 6 (interpretação)**: P1 na seção 4 e P2 na seção 5, desde 30/11/2026. O relatório curto está em `relatorio/` (gerado do notebook por `scripts/gerar_relatorio.py` e conferido por `scripts/conferir_relatorio.py`), e o roteiro da apresentação em `docs/roteiro_apresentacao.md`.

## Estrutura

```
fonte/                fontes do notebook, um arquivo .py por seção  ← só aqui se edita
notebook/             notebook montado, com as saídas da última execução completa
notebook/por_etapa/   o mesmo notebook separado por etapa do KDD (só para leitura; gerado por separar_por_etapa.py)
relatorio/            relatório curto em PDF, gerado do notebook
scripts/              montar, executar, baixar dados, dados sintéticos, números de controle, recorte do IMDb,
                      gerar e conferir o relatório (gerar_relatorio.py, conferir_relatorio.py), conferir as leituras
tests/                testes (estrutura e execução com dados sintéticos)
analises/             medições exploratórias que embasam as decisões (fora do notebook)
docs/justificativas.md justificativas de todas as decisões, em linguagem simples
docs/decisoes.md      registro das decisões e dos votos da mesa de avaliação
dados/                MovieLens 25M e arquivo do IMDb (fora do git)
execucoes/            execuções locais (fora do git)
```

## Regra de ouro: edita-se só em `fonte/`

O `.ipynb` é sempre **gerado** a partir de `fonte/*.py` por `scripts/montar_notebook.py`. Uma edição feita direto no `.ipynb` (inclusive no Colab) se perde na próxima montagem.

Os arquivos de `fonte/` estão no formato *percent* do jupytext: cada célula começa com `# %%` (código) ou `# %% [markdown]` (texto, com as linhas comentadas). O VS Code mostra um botão **Run Cell** em cada `# %%`, e o Jupyter abre esses arquivos como notebook com a extensão jupytext.

## Preparar o ambiente (macOS)

O ambiente local reproduz o Colab: Python 3.13, Spark 4.0.5 (exige Java 17 ou mais) e pandas 2.2.3.

```bash
brew install python@3.13 openjdk@21
```

```bash
/opt/homebrew/opt/python@3.13/bin/python3.13 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/python scripts/baixar_dados.py
```

O último comando baixa o arquivo oficial do GroupLens (262 MB), confere o MD5 e descompacta em `dados/ml-25m`. Com `--imdb`, baixa também o `title.basics` do IMDb (231 MB), usado para os gêneros e anos que faltam no MovieLens, e grava a data e o MD5 do download. Em Linux ou Windows: Python 3.13, Java 17 ou 21 e a variável `JAVA_HOME` apontando para o Java.

## Fluxo de trabalho

1. **Editar** as fontes em `fonte/`.
2. **Teste de estrutura** (segundos): o notebook monta, toda célula de código tem cabeçalho, o material não cita slides, aulas, versões anteriores nem o professor, tem as seções 4 (P1), 5 (P2) e 6 (interpretação), e o notebook entregue corresponde às fontes e está completo.
   ```bash
   .venv/bin/pytest -m "not lento"
   ```
3. **Teste com dados sintéticos** (cerca de 2 minutos no M1 Pro, pico de 1,8 GB de memória): gera um MovieLens pequeno com os casos de borda (filmes sem gênero, com 9 e 10 avaliadores, sem ano, títulos repetidos, IMAX) e executa o notebook inteiro.
   ```bash
   .venv/bin/pytest
   ```
4. **Execução completa local, opcional** (cerca de 14 minutos no M1 Pro, pico de cerca de 10 GB; no Colab gratuito, a execução final levou cerca de 72 minutos): os dados reais, no Mac. Mostra o tempo de cada célula e o pico de memória. Com `--nucleos 2`, o Spark usa 2 núcleos, como no Colab.
   ```bash
   .venv/bin/python scripts/executar_notebook.py --dados dados/ml-25m
   ```
5. **Execução final no Colab**, a que vai para a entrega (passo a passo abaixo).
6. **Conferir** que Mac e Colab deram os mesmos números:
   ```bash
   .venv/bin/python scripts/numeros_controle.py execucoes/<execução local>.ipynb notebook/MovieLens25M_KDD.ipynb
   ```
7. **Relatório:** `scripts/gerar_relatorio.py <notebook> relatorio/Relatorio_MovieLens25M.pdf` e `scripts/conferir_relatorio.py <notebook>` (cada número do texto tem de aparecer no notebook; o contexto é conferido à mão).
8. **Partes por etapa:** `scripts/separar_por_etapa.py notebook/MovieLens25M_KDD.ipynb notebook/por_etapa` gera um notebook por etapa do KDD, com as mesmas saídas, e confere que as partes juntas são o notebook completo.
9. **Entrega:** `scripts/montar_entrega.py <pasta>` monta a pasta e o zip para o professor (relatório, notebook completo, partes por etapa e LEIA-ME) e confere, por MD5, que cada arquivo do zip é igual ao original.
10. **Commit** das fontes, do notebook executado, das partes e do relatório.

## Execução final no Colab

A execução roda em segundo plano na própria máquina do Colab, com `jupyter nbconvert`. Assim as saídas não se perdem se a aba do navegador ficar em segundo plano.

1. Monte o notebook sem saídas:
   ```bash
   .venv/bin/python scripts/montar_notebook.py --destino execucoes/para_colab.ipynb
   ```
2. No Colab, abra um notebook qualquer, conecte o ambiente de execução e envie pelo painel **Arquivos** (eles vão para `/content`):
   - `para_colab.ipynb`;
   - `imdb_recorte_movielens.tsv.gz`, o recorte fixo do IMDb (ver abaixo). Sem ele, o notebook baixa a versão do dia do IMDb, e os números podem mudar na última casa.
3. Numa célula, inicie a execução:
   ```
   !nohup jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output executado /content/para_colab.ipynb > /content/execucao.log 2>&1 &
   ```
4. Acompanhe, de vez em quando, numa outra célula. A execução terminou quando o log mostrar `Writing ... executado.ipynb`:
   ```
   !tail -c 300 /content/execucao.log; ls -la /content/executado.ipynb
   ```
5. Baixe o resultado:
   ```
   from google.colab import files; files.download('/content/executado.ipynb')
   ```
6. No Mac, grave as saídas no notebook do repositório. O script avisa se alguma célula ficou sem saída:
   ```bash
   .venv/bin/python scripts/montar_notebook.py --saidas ~/Downloads/executado.ipynb
   ```

## Recorte do IMDb

O gênero e o ano que faltam no MovieLens vêm do arquivo público `title.basics` do IMDb (seção 2.2-b). O IMDb publica só a versão do dia, então o notebook usa um **recorte fixo** com as 62.294 linhas dos filmes do MovieLens (1 MB):

```bash
.venv/bin/python scripts/baixar_dados.py --imdb
```

```bash
.venv/bin/python scripts/recortar_imdb.py
```

O recorte fica em `dados/imdb/` (fora do git: o IMDb é para uso não comercial), com a data e o MD5 do arquivo de origem em `imdb_recorte_movielens.info`. A dupla guarda uma cópia num local privado (por exemplo, no Drive) para que as duas execuções usem o mesmo recorte. O recorte usado da v6 à v10 tem MD5 `f041a014c94b30678e0d4e9a18bc9c6d`.

## Decisões e justificativas

- [`docs/justificativas.md`](docs/justificativas.md): cada decisão do trabalho, com o que foi decidido, por quê, com que números, as alternativas descartadas e as limitações.
- [`docs/decisoes.md`](docs/decisoes.md): o registro das decisões, com os votos da revisão feita por sete pontos de vista (estatística, KDD, engenharia de dados, domínio, avaliação, texto e ceticismo), os ajustes pedidos e as pendências.
- [`docs/revisao_mesas_2026-11-30.md`](docs/revisao_mesas_2026-11-30.md): a revisão final, célula por célula, e o que mudou por causa dela.
- [`analises/chave_imdb.py`](analises/chave_imdb.py): conferência automática da chave MovieLens → IMDb em todos os filmes, com a margem de erro dos gêneros e dos anos preenchidos (proposta 2-C). Substituiu a conferência à mão dos 38 filmes sem gênero mais avaliados.
- [`analises/casos_sem_tratamento.py`](analises/casos_sem_tratamento.py): o que continua sem tratamento depois do IMDb e o peso de cada caso (D6). Com essa medição, a regra passou a ser: o que nenhuma regra automática trata e não pesa é excluído com justificativa, e os títulos cadastrados duas vezes são fundidos por regra, sem conferência à mão.
- [`analises/pca_criterios.py`](analises/pca_criterios.py), [`analises/atributos_por_genero.py`](analises/atributos_por_genero.py) e [`analises/dimensao_por_genero.py`](analises/dimensao_por_genero.py): medições da revisão pedida pelo professor (D7): o PCA em min-max com os critérios para d′, o desvio-padrão da nota por gênero e a dimensão intrínseca do público de cada gênero.

## Reprodutibilidade

Os números de controle não dependem da máquina nem do número de núcleos. O Spark devolve as linhas numa ordem que muda com os núcleos, então:

- antes de qualquer sorteio com semente (amostras da 3.5 à 3.9 e validação cruzada da 2.2-c), os dados são ordenados por `userId` ou `movieId`;
- a amostra de notas (1.5-b, 2.4) é sorteada pelo hash de `userId` e `movieId`, e não pela divisão interna do Spark;
- os quantis da seção 1 são exatos, não aproximados.

Conferido em 18/11/2026 (v5): com os dados reais, as execuções com 8 e com 2 núcleos deram os números de controle idênticos. Da v6 à v10 (19/11 a 26/11/2026), o Mac (8 núcleos) e o Colab (2 núcleos) deram os números de controle idênticos (16 na v6, 21 na v7, 22 na v8 e na v9, 31 na v10). Na v10, só mudam os tempos da 3.9, que dependem da máquina, os caminhos e avisos do download (1.1-a), um aviso da biblioteca do MDS que só aparece no Mac (3.6) e a ordem em que aparecem os votos empatados do exemplo da 2.2-c. Na execução final (30/11/2026), os 44 números de controle do Colab e do Mac são iguais; fora deles mudam as versões das bibliotecas (1.1-b), os tempos (3.9), o Hopkins da nuvem normal na quarta casa (3.7-b) e um ponto do DBSCAN na borda do raio (ruído de 2,62% ou 2,64%, 4.3-c); o texto usa valores que valem nos dois casos.

## Números de controle

`scripts/numeros_controle.py` extrai 44 números que resumem a execução (31 das seções 1 a 3; 7 da entrada principal e da P1, incluindo o Monte Carlo e o ε² do ano da primeira avaliação; 6 da P2) (avaliações, usuários, IMAX, fusão e exclusão, preenchimento pelo IMDb, kNN, seleção de atributos, critérios do PCA, atípicos, Hopkins, grupos do perfil etc.) e compara duas execuções célula a célula. Na v10 executada em 26/11/2026: 24.998.518 avaliações nos dados tratados (das 25.000.095 originais), 162.541 usuários, 62.176 filmes no catálogo, IMAX retirado de 195 filmes (o único só com IMAX recebe gênero do IMDb), 7 cópias fundidas, 240 filmes sem gênero excluídos, 4.823 filmes com gênero do IMDb, acerto do kNN de 83,37% nos filmes com 10 ou mais avaliadores; vetor base com 19 atributos (limiar de 0,8), PCA em min-max com D2 = 6,17 e d′ = 7 (85,73%), broken-stick 3, e 1.156 usuários atípicos; vetor revisado com 17 grupos de gênero, desvio relativo por grupo, 32 atributos e PCA com 9 componentes (67,32%). Na v11 (29/11/2026), com as mesmas seções 1 a 3: entrada principal de P1 sem os desvios relativos (19 atributos, PCA com 7 componentes, 80,34%) e P1 com k = 6 (silhueta 0,1662). Na execução final (30/11/2026), depois da revisão das sete mesas: fusão ampliada para 10 cópias (187 avaliações repetidas), 24.998.502 avaliações e 62.173 filmes nos dados tratados, acerto do kNN de 83,32%, média podada com p = 33% de 3,6320 e V-Optimal pelas frequências; P1 com k = 6 (silhueta 0,1662) e P2 com precisão@10 de 0,1807 (regras do grupo) contra 0,1620 (regras da população).

## Dados e licença

O MovieLens 25M é do [GroupLens](https://grouplens.org/datasets/movielens/) e não pode ser redistribuído; por isso fica fora do repositório e é baixado por `scripts/baixar_dados.py`. Os arquivos públicos do IMDb (quando usados) também ficam fora.

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems 5, 4: 19:1–19:19.
