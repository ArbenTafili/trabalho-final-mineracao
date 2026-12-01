# %% [markdown]
# # Trabalho Final — MovieLens 25M
#
# **Mineração de Dados (TIC10027) · Arben Hajrullah Silva Tafili e Arthur Alves Poustka**
#
# ## Resumo
#
# - Perguntas: P1, perfis de usuários (agrupamento), e P2, recomendação de filmes por padrões frequentes, que usa os perfis da P1.
# - Dados: MovieLens 25M (25.000.095 avaliações de 162.541 usuários, num catálogo de 62.423 filmes, dos quais 59.047 avaliados). O ETL corrige títulos repetidos, traz do IMDb o gênero e o ano que faltam, exclui 240 filmes sem gênero (0,006% das avaliações) e grava os dados tratados (2.7).
# - P1: os usuários se dividem em 6 perfis (drama; comédia e romance; ação, aventura e ficção; suspense e crime; notas variadas e baixas; muito ativos e ecléticos). A partição é estável (ARI 0,961 entre metades dos usuários) e tem mais estrutura do que uma nuvem única com a mesma covariância (teste de Monte Carlo, p = 0,01), mas a separação é fraca (silhueta 0,167): os perfis são regiões de um núcleo contínuo.
# - P2: com suporte mínimo de 2%, o A-Priori encontra na população 8.850 pares e 16.365 trios de filmes frequentes. Nesta separação treino/teste, as regras mineradas dentro de cada perfil recomendam melhor que as da população inteira e que a popularidade no próprio perfil: precisão@10 de 0,181, contra 0,162 e 0,141 (diferenças com IC 95% acima de zero, 5.7). Os perfis foram calculados também com as avaliações de teste, o que pode favorecer os métodos por perfil (5.8).
#
# ## Onde está cada requisito do trabalho
#
# | Requisito | Onde está |
# |---|---|
# | Estatísticas descritivas | 1.5 a 1.7 (nota, volume, gêneros, consultas), 2.6 (depois do tratamento), 3.1-b (perfil), 4.5 (grupos) |
# | ETL completo, com valores faltantes | 1.1 (extração), 2.1 a 2.6 (qualidade, limpeza, integração com o IMDb, ausentes), 2.7 (resumo do ETL, valores faltantes e carga) |
# | Análises de correlação | 1.8 (covariância, Pearson, Spearman, razão de correlação), 3.2 e 3.8-a (redundância), 2.5 (correlação entre usuários) |
# | Testes validados estatisticamente | 1.8-d (IC das correlações, ANOVA, Kruskal-Wallis, qui-quadrado), 2.4 (aderência das amostras), 2.6 (d) (qui-quadrado depois do tratamento), 3.7-b (Hopkins com controles), 4.2 e 4.2-c (conjuntos nulos, estabilidade, teste de Monte Carlo), 4.5-b (validação externa), 5.7 (comparação pareada dos métodos de recomendação) |
# | Justificativa das escolhas | as leituras ("Leitura dos resultados", "Limitação", "Consequência") de cada etapa e as regras fixadas antes de executar (4.1 e 5.1) |
# | Critérios de avaliação e medidas | critérios: seção 0, 4.1 (P1) e 5.1 (P2); medidas: 4.2, 4.2-c, 4.3, 4.5-c, 5.6 e 5.7; resumo na seção 6 |
#
# ## Roteiro segundo o processo KDD
#
# O notebook segue o processo KDD (Fayyad et al., 1996):
#
# **Dados → Seleção → dados-alvo → Pré-processamento → dados pré-processados → Transformação → dados transformados → Mineração → padrões → Interpretação/Avaliação → conhecimento.**
#
# O processo é iterativo: um resultado pode exigir retorno a uma etapa anterior. A qualidade dos dados de entrada limita a qualidade dos padrões obtidos.
#
# | Etapa | O que é feito aqui |
# |---|---|
# | 0. Problema e tarefa | P1 = agrupamento de usuários; P2 = associação; P2 depende de P1; não há classe/meta |
# | 1. Seleção | fontes, grão, instância × atributos, tipos e domínios; exploração univariada com histogramas de todos os atributos (média e DP marcados), consultas por gênero, por objeto e com filtro, e exploração multivariada com atributos em escala [0, 1] sobre os dados-alvo, antes de qualquer tratamento |
# | 2. Pré-processamento | qualidade (completude, unicidade, validade, integridade), limpeza (com o IMAX, que é formato de exibição, fora da lista de gêneros), fusão dos títulos cadastrados duas vezes, gênero e ano que faltam preenchidos pelo IMDb (com o gênero também previsto pelo público, por kNN, como validação), exclusão dos filmes sem gênero que nada resolve, integração das tabelas, amostragem, valores ausentes, distribuições depois do tratamento e resumo do ETL com a carga em Parquet (2.7) |
# | 3. Transformação | perfil por usuário em proporções e desvio-padrão da nota por gênero, seleção de características, normalização, PCA com quatro critérios para d′, concentração de distâncias, dimensionalidade intrínseca global e por gênero, visualização, valores atípicos, tendência de agrupamento, vetor revisado com atributos derivados e solução indexada |
# | 4. Mineração (P1) | k-médias em todos os usuários, com k escolhido contra conjuntos nulos e pela estabilidade; agrupamento hierárquico (ligação simples, completa e média) com silhueta; comparação das partições (Rand, Jaccard); teste de Monte Carlo da silhueta; DBSCAN; robustez a atípicos e a outras entradas; descrição dos grupos, validação externa com atributos fora da entrada e filmes característicos; medoides dos grupos nas projeções FastMap e PCA clássico; dimensão intrínseca dentro dos grupos e por usuário |
# | 5. Mineração (P2) | transações de filmes avaliados positivamente; A-Priori com poda (pares e trios), global e em cada grupo da P1; regras com suporte e confiança; recomendação por classificação baseada em regras; avaliação com separação treino/teste, linhas de base de popularidade e comparação pareada |
# | 6. Interpretação e avaliação | respostas às duas perguntas, uso dos resultados, limitações e ameaças à validade |
#
# > Cinco grupos de nota: 0,5 e 1,0 → grupo 1; 1,5 e 2,0 → 2; 2,5 e 3,0 → 3; 3,5 e 4,0 → 4; 4,5 e 5,0 → 5. Histogramas e resumos mostram média e desvio-padrão, e cada proporção declara seu denominador.
#
# **Execução:** notebook executado integralmente no Google Colab em 01/12/2026 (2 núcleos e 12,7 GB de RAM), em segundo plano com `jupyter nbconvert` na máquina do Colab, em cerca de 72 minutos, com as 69 células de código concluídas sem erro. Os dados são o MovieLens 25M, obtido de uma cópia hospedada no Hugging Face; as contagens conferem com a documentação oficial (25.000.095 avaliações, 162.541 usuários, 62.423 filmes). Os 44 números de controle são os mesmos de uma execução num Mac com o arquivo oficial do GroupLens.

# %% [markdown]
# ## 0. Problema e tarefa de mineração
#
# - P1 (perfis de usuários): tarefa de agrupamento (aprendizado não supervisionado). A instância analítica é o usuário.
# - P2 (padrões frequentes): tarefa de associação. A transação é o usuário e os itens são filmes avaliados positivamente. P2 é construída a partir do resultado de P1.
# - Por que as duas perguntas: a P2 usa os perfis da P1 e pergunta se minerar as regras dentro de cada perfil melhora a recomendação; essa comparação (D × C, 5.7) só existe com as duas.
# - Como cada tarefa é avaliada: P1 é avaliada por índices internos (WSS, BSS e silhueta), pela comparação com conjuntos nulos, que mostram o que o algoritmo encontraria em dados sem grupos, e pela estabilidade da partição (4.1). P2 minera as regras dentro de cada grupo de P1 e na população geral, com suporte e confiança, e avalia as recomendações numa separação treino/teste, por precisão, revocação e taxa de acerto, contra linhas de base de popularidade (5.1).
# - Sem classe/meta: o MovieLens não traz um atributo-alvo. Por isso, a classificação e os filtros de seleção de características que dependem de classe (CFS, Fisher e ReliefF em sua forma completa) não se aplicam diretamente antes de P1.
# - População: 162.541 usuários anônimos, todos com pelo menos 20 avaliações nos dados originais (depois da limpeza da 2.2, um fica com 19), entre 1995 e 2019, sem dados demográficos. Os perfis descrevem comportamento observado de avaliação, não características pessoais.
