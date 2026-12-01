# %% [markdown]
# ## 6. Interpretação e avaliação
#
# ### Respostas às perguntas
#
# P1. Os 162.541 usuários se dividem em 6 perfis. Cinco são de gosto ou de forma de dar notas (drama; comédia e romance; ação, aventura e ficção; suspense e crime; notas variadas e baixas) e um é de atividade (muito ativos e ecléticos). A partição é estável (ARI 0,961 entre metades dos usuários), quase não muda sem os atípicos (ARI 0,985) e tem mais estrutura do que uma nuvem única com a mesma covariância (p = 0,01), o que não prova grupos naturais: marginais assimétricas também afastam a nuvem normal. A separação, porém, é fraca (silhueta 0,167): o hierárquico e o DBSCAN mostram um núcleo contínuo, sem regiões vazias, e os perfis são regiões desse núcleo. Cada grupo tem um medoide, um usuário real perto do centroide, que em cinco dos seis grupos tem o traço principal do grupo; em duas dimensões, o PCA clássico mostra os grupos com mais fidelidade que o FastMap. Os perfis também diferem na época de entrada: a mediana do ano da primeira avaliação é 2015 no perfil de ação e ficção, e 2002 e 2003 nos de drama e de comédia.
#
# P2. Nesta separação treino/teste, as regras de associação recomendam melhor quando mineradas dentro de cada perfil da P1 (os grupos foram calculados também com as avaliações de teste, o que pode favorecer os métodos por perfil). Em média, a precisão@10 é de 0,181, contra 0,162 com as regras da população e 0,141 com a popularidade do grupo; a vantagem sobre as regras da população aparece em 5 dos 6 perfis (no grupo 0, as da população ficam um pouco à frente). As recomendações também ficam mais variadas (289 filmes distintos, contra 185). Os pares frequentes da população vêm, sobretudo, dos usuários muito ativos.
#
# ### Como os resultados podem ser usados
#
# - Um usuário novo, depois das primeiras avaliações, pode ser atribuído ao perfil do centroide mais próximo (`modelo_final`, 4.7), e as recomendações vêm das regras desse perfil; enquanto ele tem poucas avaliações, vale a regra default do perfil (os filmes mais populares nele). Essa atribuição com poucas avaliações não foi avaliada aqui.
# - As regras de maior confiança ligam uma continuação ao filme anterior (The Matrix Reloaded → The Matrix; The Godfather: Part II → The Godfather), e as de maior lift ligam os últimos filmes da série Harry Potter, nos dois sentidos. São regras previsíveis: só recomendam algo a quem gostou de um filme da série e ainda não viu o outro.
# - Minerar por perfil amplia os filmes que podem ser recomendados (1.735 filmes frequentes em algum grupo, contra 718 na população), e o método D recomendou 289 filmes distintos, contra 185 do C.
#
# ### Limitações e ameaças à validade
#
# - Dados: são avaliadores do MovieLens, não espectadores em geral. A nota é ordinal e foi tratada como numérica nas médias e nos desvios. O gênero é multirrótulo, e o gênero vindo do IMDb tem uma margem de erro estimada em cerca de 5% dos filmes preenchidos. Os 240 filmes sem gênero foram excluídos (0,006% das avaliações).
# - P1: a separação é fraca, e k = 4 e 6 empatam no critério, com o 5 logo abaixo (a regra, fixada antes, escolheu 6). Um dos perfis é de atividade. A época de entrada mistura gosto e catálogo. O hierárquico e o DBSCAN rodaram numa amostra de 5.000 usuários.
# - P2: a separação é aleatória, e não temporal. Os grupos da P1 usaram também as avaliações de teste. Há um sorteio só. Nenhuma confiança mínima da lista cumpriu a regra dos 90%, e os empates de voto do método D usaram a popularidade na população, e não a do grupo (5.6). O suporte de 2% foi fixado sem comparar o desempenho com outros valores (a 5.4-b mostra só o tamanho do problema), e o suporte absoluto nos grupos é de 4 a 8 vezes menor que na população, o que a comparação D × C não separa do efeito do perfil. As cestas têm tamanhos muito diferentes (25 filmes em média no grupo 0 e 160 no grupo 4), e 55,3% dos usuários avaliados têm menos de 10 filmes no teste.
# - Testes: com milhares ou milhões de observações, quase todo p sai próximo de zero. Por isso as decisões usam tamanhos de efeito e diferenças mínimas fixadas antes (4.1, 4.2-c, 4.5-b, 4.6-b e 5.1).
#
# ### Reprodutibilidade
#
# As regras de decisão foram registradas antes de cada execução. As amostras usam sementes fixas, e o recorte do IMDb é identificado pelo MD5. Os 44 números de controle da execução no Colab são iguais aos de uma execução num Mac com os dados oficiais. Fora deles, mudam entre as duas execuções os tempos (3.9), as versões das bibliotecas (1.1-b), o aviso do download (1.1-a) e o Hopkins da nuvem normal na quarta casa (3.7-b); o texto usa valores que valem nos dois casos.
