# %% [markdown]
# ## 6. Interpretação e avaliação
#
# #### Respostas às perguntas
#
# P1. Os 162.541 usuários se dividem em 6 perfis. Cinco são de gosto ou de forma de dar notas (drama; comédia e romance; ação, aventura e ficção; suspense e crime; notas variadas e baixas) e um é de atividade (muito ativos e ecléticos). A partição é estável (ARI 0,961 entre metades dos usuários), quase não muda sem os atípicos (ARI 0,985) e tem mais estrutura do que uma nuvem única com a mesma covariância (p = 0,01). A separação, porém, é fraca (silhueta 0,167): o hierárquico e o DBSCAN mostram um núcleo contínuo, sem regiões vazias, e os perfis são regiões desse núcleo. Os perfis também diferem na época de entrada: a mediana do ano da primeira avaliação é 2015 no perfil de ação e ficção, e 2002 e 2003 nos de drama e de comédia.
#
# P2. Nesta separação treino/teste, as regras de associação recomendam melhor quando mineradas dentro de cada perfil da P1 (os grupos foram calculados também com as avaliações de teste, o que pode favorecer os métodos por perfil). A precisão@10 é de 0,181, contra 0,162 com as regras da população e 0,141 com a popularidade do grupo, e as recomendações ficam mais variadas (289 filmes distintos, contra 185). As regras da população vêm, sobretudo, dos usuários muito ativos.
#
# #### Como os resultados podem ser usados
#
# - Um usuário novo é atribuído ao perfil do centróide mais próximo (`modelo_final`, 4.7), e as recomendações vêm das regras desse perfil. Enquanto ele tem poucas avaliações, vale a regra default do perfil (os filmes mais populares nele).
# - As regras de maior confiança ligam uma continuação ao filme anterior (The Matrix Reloaded → The Matrix; The Godfather: Part II → The Godfather), e as de maior lift ligam os últimos filmes da série Harry Potter, nos dois sentidos. Elas servem para completar uma série: sugerir o filme da série que o usuário ainda não viu.
# - Minerar por perfil põe na recomendação filmes que a população não deixaria passar (1.735 filmes frequentes em algum grupo, contra 718).
#
# #### Limitações e ameaças à validade
#
# - Dados: são avaliadores do MovieLens, não espectadores em geral. A nota é ordinal e foi tratada como numérica nas médias e nos desvios. O gênero é multirrótulo, e o gênero vindo do IMDb tem uma margem de erro estimada em cerca de 5% dos filmes preenchidos. 240 filmes sem gênero foram excluídos (0,006% das avaliações).
# - P1: a separação é fraca, e k = 4, 5 e 6 quase empatam no critério (a regra, fixada antes, escolheu 6). Um dos perfis é de atividade. A época de entrada mistura gosto e catálogo. O hierárquico e o DBSCAN rodaram numa amostra de 5.000 usuários.
# - P2: a separação é aleatória, e não temporal. Os grupos da P1 usaram também as avaliações de teste. Há um sorteio só. Nenhuma confiança mínima da lista cumpriu a regra dos 90%.
# - Testes: com milhares ou milhões de observações, quase todo p sai próximo de zero. Por isso as decisões usam tamanhos de efeito e diferenças mínimas fixadas antes (4.1, 4.2-c, 4.5-b, 4.6-b e 5.1).
#
# #### Reprodutibilidade
#
# As regras de decisão foram registradas antes de cada execução. As amostras usam sementes fixas, e o recorte do IMDb é identificado pelo MD5. Os 44 números de controle são os mesmos em duas execuções com configurações diferentes do Spark (2 núcleos e todos os núcleos).
