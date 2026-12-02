"""Gera o relatório curto em PDF, no formato de artigo da SBC, a partir do notebook executado.

Uso: python scripts/gerar_relatorio.py execucoes/colab_final.ipynb relatorio/Relatorio_MovieLens25M.pdf

O leiaute segue o modelo de artigos da Sociedade Brasileira de Computação (A4; margens de 3,5 cm no topo, 2,5 cm
na base e 3 cm nos lados; Times 12 em uma coluna; título em 16 pt; Resumo recuado; seções numeradas em
13 pt; legendas em 10 pt, de tabela acima e de figura abaixo; referências no fim). As figuras são tiradas das saídas
do notebook (pelo cabeçalho da célula). Os números do texto são os das saídas; `scripts/conferir_relatorio.py`
confere se cada número do texto, das tabelas, das legendas e do resumo aparece no notebook.
"""
import base64
import io
import sys
from pathlib import Path

import nbformat
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

FONTES = Path("/System/Library/Fonts/Supplemental")

REPRODUTIBILIDADE = ("O notebook roda inteiro no Google Colab gratuito em cerca de 72 minutos e baixa o MovieLens de "
                     "uma cópia no Hugging Face. Para repetir exatamente os números, é preciso o recorte do IMDb usado, "
                     "identificado pelo MD5, que os autores enviam a pedido. Sem ele, o notebook baixa a versão do dia, "
                     "avisa na saída, e os números que dependem do IMDb podem mudar um pouco. As amostras usam sementes "
                     "fixas, e os 44 números de controle do Colab são iguais aos de uma execução num Mac com os dados "
                     "oficiais do GroupLens.")
AUTORES = "Arben Hajrullah Silva Tafili e Arthur Alves Poustka"
TITULO = "MovieLens 25M: perfis de usuários (P1) e recomendação de filmes por padrões frequentes (P2)"
AFILIACAO = "Instituto de Computação – Universidade Federal Fluminense (UFF)<br/>Niterói – RJ – Brasil"
NOTA = ("Trabalho final de Mineração de Dados (TIC10027), 1º de dezembro de 2026. Notebook entregue no Google "
        "Classroom.")

RESUMO = (
    "Este trabalho aplica o processo KDD ao MovieLens 25M, com 25.000.095 avaliações de 162.541 usuários, para "
    "responder às duas perguntas propostas: a criação de perfis de usuários (P1) e a recomendação de filmes por "
    "padrões frequentes (P2), que usa os perfis da P1. O ETL integra o IMDb como segunda fonte e grava os dados "
    "tratados em Parquet. Na P1, o k-médias, com k escolhido por uma regra fixada antes da execução, encontra seis "
    "perfis estáveis (ARI 0,961) e com mais estrutura do que uma nuvem normal (p = 0,01), embora com separação fraca "
    "(silhueta 0,167). Na P2, as regras de associação mineradas pelo A-Priori dentro de cada perfil chegam a uma "
    "precisão@10 de 0,181, contra 0,162 das regras da população inteira, com IC 95% da diferença entre 0,0183 e "
    "0,0191.")

REFERENCIAS = [
    "Agrawal, R. e Srikant, R. (1994). Fast algorithms for mining association rules. In <i>Proceedings of the 20th "
    "International Conference on Very Large Data Bases (VLDB)</i>, páginas 487–499.",
    "Ester, M., Kriegel, H.-P., Sander, J. e Xu, X. (1996). A density-based algorithm for discovering clusters in "
    "large spatial databases with noise. In <i>Proceedings of the 2nd International Conference on Knowledge "
    "Discovery and Data Mining (KDD)</i>, páginas 226–231.",
    "Faloutsos, C. e Lin, K.-I. (1995). FastMap: a fast algorithm for indexing, data-mining and visualization of "
    "traditional and multimedia datasets. In <i>Proceedings of the 1995 ACM SIGMOD International Conference on "
    "Management of Data</i>, páginas 163–174.",
    "Fayyad, U., Piatetsky-Shapiro, G. e Smyth, P. (1996). From data mining to knowledge discovery in databases. "
    "<i>AI Magazine</i>, 17(3):37–54.",
    "Grassberger, P. e Procaccia, I. (1983). Measuring the strangeness of strange attractors. <i>Physica D: "
    "Nonlinear Phenomena</i>, 9(1–2):189–208.",
    "Harper, F. M. e Konstan, J. A. (2015). The MovieLens datasets: history and context. <i>ACM Transactions on "
    "Interactive Intelligent Systems</i>, 5(4):19:1–19:19.",
    "Hopkins, B. e Skellam, J. G. (1954). A new method for determining the type of distribution of plant "
    "individuals. <i>Annals of Botany</i>, 18(2):213–227.",
    "Hubert, L. e Arabie, P. (1985). Comparing partitions. <i>Journal of Classification</i>, 2(1):193–218.",
    "Levina, E. e Bickel, P. J. (2005). Maximum likelihood estimation of intrinsic dimension. In <i>Advances in "
    "Neural Information Processing Systems 17</i>, páginas 777–784.",
    "Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation and validation of cluster "
    "analysis. <i>Journal of Computational and Applied Mathematics</i>, 20:53–65.",
]

SECOES = [
    ("1. Pergunta e abordagem", [
        "O enunciado propõe duas perguntas, P1 (criação de perfis de usuários) e P2 (recomendação de filmes por "
        "padrões frequentes), e pede que se escolha uma. O trabalho responde às duas porque a P2 depende da P1 e "
        "pergunta se as regras mineradas dentro de cada perfil recomendam melhor do que as da população inteira. Como "
        "o MovieLens [Harper e Konstan 2015] não traz atributo de classe, a P1 é um problema de agrupamento, com o "
        "usuário como instância. A P2 é uma mineração de regras de associação em que cada usuário é uma transação e "
        "os itens são os filmes de que ele gostou.",
        "O notebook segue as etapas do processo KDD [Fayyad et al. 1996]: seleção (seção 1), pré-processamento com "
        "ETL (2), transformação (3), mineração (4 e 5) e interpretação (6). Ao longo do texto, números entre "
        "parênteses, como (2.7), remetem às seções do notebook. As regras de decisão da P1 e da P2 foram fixadas "
        "antes da execução, e as exceções estão declaradas no próprio notebook.",
    ]),
    ("2. Dados e estatísticas descritivas", [
        "A base tem 25.000.095 avaliações, feitas entre 1995 e 2019 por 162.541 usuários, num catálogo de 62.423 "
        "filmes, dos quais 59.047 foram avaliados. A nota vai de 0,5 a 5,0, com moda 4,0, média 3,5339, mediana 3,5 "
        "e desvio-padrão 1,0607. A distribuição é assimétrica à esquerda (assimetria de −0,70), e a média podada, "
        "sem 16,5% de cada ponta, sobe para 3,6320. O volume de avaliações é muito desigual. O usuário mediano tem "
        "71 avaliações e o mais ativo, 32.202; o filme mediano tem 6, e o mais avaliado, 81.491. Só 0,26% das "
        "células da matriz usuário × filme têm nota. Por causa dessa desigualdade, o vetor de cada usuário usa "
        "proporções em vez de contagens.",
    ]),
    ("3. ETL e valores faltantes", [
        "Na extração, além das quatro tabelas do MovieLens, lidas com esquema explícito, entra o arquivo "
        "title.basics do IMDb como segunda fonte, num recorte fixo identificado pelo MD5. A auditoria das avaliações "
        "não encontrou nulos, duplicatas nem notas inválidas, e na tabela links faltam 107 códigos tmdbId, que não "
        "entram no perfil. Dez filmes cadastrados duas vezes foram fundidos por uma regra aplicada a todos os títulos "
        "repetidos, e o IMAX, que é um formato de exibição, saiu da lista de gêneros.",
        "Na carga, os dados tratados (24.998.502 avaliações e 62.173 filmes) são gravados em Parquet e relidos com "
        "conferência de contagem, esquema e soma das notas (2.7). O perfil com o grupo da P1 passa pelo mesmo "
        "processo e é conferido pela contagem por grupo (4.7). A Tabela 1 resume os valores faltantes e o tratamento "
        "de cada um.",
    ]),
    ("4. Correlações e testes estatísticos", [
        "Pearson e Spearman ficam próximos (0,922 e 0,946 entre a nota média e a fração de notas ≥ 4), sinal de "
        "relações quase lineares. Duas correlações passam de 0,8 e tiram atributos do perfil, a da nota média com a "
        "fração de notas ≥ 4 e a de Animation com Children (0,823). Entre filmes com pelo menos 50 avaliações, a "
        "década explica 6,7% da variação da média (η\u00a0=\u00a00,2589), mais do que a parte linear do ano (Pearson "
        "−0,154; r² = 0,024).",
        "Com milhões de observações, quase todo valor-p sai perto de zero, então a leitura se apoia no tamanho de "
        "efeito, e as decisões usam limiares fixados antes. Como as avaliações de um mesmo usuário não são "
        "independentes, os valores-p dos testes por avaliação são otimistas. Os testes estão resumidos na Tabela 2.",
    ]),
    ("5. Transformação", [
        "O vetor base de cada usuário tem a nota média, o desvio-padrão da nota e a proporção de cada gênero, num "
        "total de 19 atributos depois do filtro de redundância (|r| ≥ 0,8). Os atributos foram reescalados por "
        "min-max, porque no z-score os gêneros raros chegam a 47,1 desvios-padrão. Pelos critérios broken-stick, "
        "Kaiser-Guttman, ρ-score, 80% da variância e dimensão de correlação (D2) [Grassberger e Procaccia 1983], o "
        "PCA do vetor base fica com 3, 4, 4, 6 e 7 componentes, respectivamente, e a regra fixada usa o D2.",
        "O vetor revisado usa proporções fracionárias, que somam 1, junta Animation com Children e reúne num só grupo "
        "os gêneros com menos de 2% das avaliações. Ele acrescenta o viés do usuário (a nota dele menos a média do "
        "filme), a atividade, a popularidade e o ano médio dos filmes vistos e a diversidade de gêneros. A nota média "
        "sai, por ser redundante com o viés (r = 0,903). O vetor revisado também traz o desvio relativo da nota em "
        "cada grupo de gêneros, mas esse atributo é em boa parte ruído de amostragem, já que a concordância entre "
        "metades das avaliações de cada usuário fica entre 0,17 e 0,31. Por isso, a entrada da P1 é o PCA do vetor "
        "revisado sem esses desvios, com D2 = 6,41 e, portanto, 7 componentes, que guardam 80,34% da variância.",
        "A estatística de Hopkins [Hopkins e Skellam 1954] é 0,681 na entrada da P1 e 0,678 no PCA do vetor base. "
        "Em dados uniformes ela dá 0,500, e numa nuvem normal com a mesma covariância, 0,588. Os usuários, portanto, "
        "não se distribuem de modo uniforme, mas ficam pouco acima de uma nuvem única.",
    ]),
    ("6. P1: perfis de usuários", [
        "O k-médias foi rodado em todos os usuários para k de 2 a 12. Pela regra fixada antes, o k escolhido é o de "
        "maior ganho de silhueta [Rousseeuw 1987] sobre 10 réplicas de uma nuvem normal com a mesma covariância, "
        "desde que a partição seja estável (índice de Rand ajustado, ARI [Hubert e Arabie 1985], de pelo menos 0,80 "
        "entre metades dos usuários) e que nenhum grupo tenha menos de 2% dos usuários. Saiu k = 6, com silhueta de "
        "0,1668 contra 0,1232 da nuvem normal, estabilidade de 0,961 e BSS/TSS de 0,4578 (Figura 1). O k = 4 tem "
        "ganho quase igual (0,0431 contra 0,0436), e quem decide é a regra.",
        "Num teste de Monte Carlo com 99 réplicas, a silhueta dos usuários fica acima de todas elas (média das "
        "réplicas de 0,1220; p = 0,01). Isso descarta uma nuvem única, mas não prova que os grupos sejam naturais. A "
        "partição quase não muda sem os atípicos (ARI 0,985). No hierárquico, as ligações simples e média só isolam "
        "usuários extremos, enquanto a ligação completa divide o núcleo e concorda em parte com o k-médias (ARI "
        "0,345). O DBSCAN [Ester et al. 1996] encontra um grupo só, com 2,6% de ruído. Os perfis existem e são "
        "estáveis, mas formam regiões de um núcleo contínuo, com separação fraca. Eles estão descritos na Tabela 3 e "
        "na Figura 2.",
        "Os grupos também diferem em atributos que ficaram fora da formação, como a fração de notas de meio ponto "
        "(ε²\u00a0=\u00a00,0608) e o ano da primeira avaliação (ε²\u00a0=\u00a00,0926). A mediana desse ano é 2015 no grupo de "
        "ação, aventura e ficção e fica em 2002 e 2003 nos de drama e de comédia, embora ele acompanhe em parte o ano "
        "médio dos filmes, que entrou na formação. Os filmes característicos de cada grupo, os de maior lift, ajudam "
        "a dar nome aos perfis; no grupo de ação, aventura e ficção, por exemplo, aparecem os filmes da Marvel. A "
        "dimensão intrínseca local de cada usuário, estimada pelo método de Levina e Bickel [Levina e Bickel 2005], "
        "tem mediana 7,07, perto das 7 dimensões da entrada, e quase não muda entre os grupos (ε² = 0,0005). Os "
        "perfis não são, portanto, regiões de dimensões diferentes.",
        "O medoide de cada grupo é o usuário real com a menor distância média aos demais membros. Ele fica perto do "
        "centroide do k-médias (de 0,032 a 0,053, contra 0,342 entre centroides) e, em cinco dos seis grupos, tem o "
        "traço principal do grupo. Na Figura 3, o PCA clássico preserva melhor as distâncias do que o FastMap "
        "[Faloutsos e Lin 1995], com Spearman de 0,752 contra 0,654, stress de 0,383 contra 0,474 e 50,2% contra "
        "39,1% da variância, e também preserva melhor a posição relativa dos medoides (Spearman 0,868 contra 0,425). "
        "No PCA, os medoides 1 e 2 ficam à esquerda, o 4 em cima, o 5 à direita, o 3 embaixo e o 0 no centro. No "
        "FastMap, em que três dos quatro pivôs são usuários atípicos, os medoides 0, 2, 4 e 1 ficam em fila na parte "
        "de cima do centro, com o 5 à esquerda e o 3 embaixo. Com distância euclidiana, as duas são projeções "
        "ortogonais, e o PCA é a de menor erro quadrático. Nas duas a silhueta cai, para 0,092 no PCA e 0,029 no "
        "FastMap, contra 0,166 da partição final nas 7 dimensões, ou seja, no plano os grupos se sobrepõem ainda "
        "mais (4.5-c).",
    ]),
    ("7. P2: recomendação por padrões frequentes", [
        "Na P2, o item é o filme, e a transação de cada usuário reúne os filmes a que ele deu nota 4,0 ou mais. Esse "
        "limiar abrange metade das avaliações (49,81%) e coincide com o último corte do histograma equi-depth (1.5), "
        "o que dá 12.452.054 avaliações positivas. Em cada usuário com 5 ou mais filmes positivos, 20% deles vão "
        "para o teste. O A-Priori [Agrawal e Srikant 1994] aproveita a propriedade antimonotônica. Com suporte "
        "mínimo de 2% das transações (s = 3.247), a poda deixa 718 filmes e reduz a autojunção de 922.940.711 para "
        "238.792.822 linhas, e restam 8.850 pares e 16.365 trios frequentes.",
        "O suporte de 2% foi fixado antes e vale igual nos sete escopos, a população e os seis grupos. Com 1%, a "
        "população teria 1.320 filmes e 36.156 pares frequentes; com 3%, 451 filmes e 3.311 pares (5.4-b). Quando a "
        "mineração é feita dentro de cada grupo da P1, 1.735 filmes são frequentes em pelo menos um grupo, contra 718 "
        "na população. Em 92,0% dos pares frequentes da população, mais da metade do suporte vem do grupo dos muito "
        "ativos. A recomendação soma as confianças das regras que disparam (voto ponderado) e completa as vagas com "
        "a popularidade, que funciona como regra default. A confiança mínima ficou em 0,2, o menor valor da lista, "
        "porque nenhum valor cumpriu a regra fixada. Juntar as regras de trios às de pares quase não muda a precisão "
        "(0,1621 contra 0,1620). A avaliação está na Tabela 4 e na Figura 4.",
    ]),
    ("8. Critérios de avaliação e medidas coletadas", [
        "A P1 é avaliada contra conjuntos nulos e pela estabilidade. A P2 é avaliada pela precisão@10 no mesmo "
        "usuário, com diferença mínima de 0,01 fixada antes (Tabela 5). Os valores medidos aparecem na seção 6, para "
        "a P1, e na seção 7 e na Tabela 4, para a P2; os testes estão na Tabela 2.",
    ]),
    ("9. Interpretação e limitações", [
        "A P1 encontra seis perfis interpretáveis e estáveis, com mais estrutura do que uma nuvem única, porém com "
        "separação fraca. Um deles é um perfil de atividade, e os perfis diferem também na época em que o usuário "
        "entrou na base. Na P2, nesta separação treino/teste, as regras mineradas dentro de cada perfil acertam mais "
        "e recomendam filmes mais variados do que as regras da população e do que a popularidade. A exceção é o "
        "grupo 0, de notas variadas e baixas, em que as regras da população acertam um pouco mais (0,0924 contra "
        "0,0896).",
        "Entre as limitações, a nota é ordinal e foi tratada como numérica, e o gênero vindo do IMDb tem margem de "
        "erro de cerca de 5% dos filmes preenchidos. Na P1, k = 4 e 6 empatam no critério, com o 5 logo abaixo, e o "
        "hierárquico e o DBSCAN rodaram numa amostra de 5.000 usuários. Na P2, a separação treino/teste é aleatória, "
        "porque o timestamp marca quando a nota foi dada e metade dos usuários avaliou tudo em poucas horas. Os "
        "grupos da P1 usaram também as avaliações de teste, o que pode favorecer os métodos por grupo, e houve um "
        "sorteio só. Nenhuma confiança mínima da lista cumpriu a regra dos 90% de vagas preenchidas, e ficou o menor "
        "valor, 0,2. Por fim, o suporte de 2% não foi comparado com outros valores pela precisão, e nos grupos ele "
        "equivale a um suporte absoluto de 4 a 8 vezes menor que na população.",
    ]),
    ("10. Reprodutibilidade", [
        REPRODUTIBILIDADE,
    ]),
]

TABELA_TESTES = [
    ["Teste", "Resultado", "Leitura"],
    ["Pearson, nota média × fração de notas ≥ 4", "r = 0,922 (IC 95% 0,922 a 0,923)", "redundância: um dos dois sai"],
    ["Pearson, Action × Drama (por usuário)", "r = −0,518", "proporções que competem"],
    ["ANOVA e Kruskal-Wallis, década × média do filme", "F = 104,9; H = 923,4; η² = 0,067", "efeito médio (limite inferior)"],
    ["Qui-quadrado, gênero × faixa de nota (20 testes)", "V de Cramér ≤ 0,119", "associações fracas"],
    ["Aderência da amostra de notas (2.4)", "χ² = 9,03; gl = 9; p = 0,434", "compatível com a população"],
    ["Monte Carlo, silhueta da P1 × nuvem normal", "p = 0,01 (99 réplicas)", "mais estrutura que uma nuvem única"],
    ["Wilcoxon e bootstrap, P2: D × C", "+0,0187 (IC 0,0183 a 0,0191)", "o grupo da P1 ajuda (ver limitações)"],
]

TABELA_FALTANTES = [
    ["Caso", "Quantidade", "Tratamento"],
    ["Filme sem gênero (5.062 no MovieLens e 1 só com IMAX)", "5.063 filmes",
     "gênero do IMDb (4.823); o kNN pelo público concorda com o IMDb em 67% a 75% dos filmes com 5 ou mais avaliadores"],
    ["Gênero sem nenhuma fonte", "240 filmes (0,006% das avaliações)", "excluídos: sem tratamento automático; o usuário mais afetado perde 5,0%"],
    ["Ano ausente no título", "412 filmes", "ano do IMDb (409); 3 continuam sem ano"],
    ["Nota de filmes não vistos", "99,74% da matriz", "ignorar: sem imputação (imputar inventa semelhança)"],
    ["Desvio por gênero com < 2 notas", "até 78,3% dos usuários", "fora do vetor base; forma relativa no revisado"],
]

TABELA_CRITERIOS = [
    ["Etapa", "Medida", "Para que serve", "Critério fixado antes"],
    ["P1", "silhueta e ganho sobre a nuvem normal", "qualidade da partição contra uma base sem grupos", "maior ganho, entre os k que cumprem as duas linhas abaixo"],
    ["P1", "ARI entre partições de metades dos usuários", "estabilidade", "ARI ≥ 0,80"],
    ["P1", "tamanho do menor grupo", "evitar grupos residuais", "≥ 2% dos usuários"],
    ["P1", "silhueta no k escolhido contra a maior réplica normal", "estrutura além de uma nuvem única", "silhueta acima de todas as réplicas"],
    ["P1", "medoide; Spearman, stress e variância das projeções FastMap e PCA", "representante real de cada grupo; fidelidade da visão em 2D", "descritivo"],
    ["P1", "WSS, BSS/TSS; Rand, Jaccard e ARI", "coesão, separação e concordância entre métodos", "descritivo"],
    ["P1", "Monte Carlo (99 réplicas); Kruskal-Wallis e ε²", "significância da estrutura; validação com atributos externos", "complementares, lidos pelo p e pelo ε²"],
    ["P2", "suporte; confiança; lift", "filmes e regras frequentes", "suporte ≥ 2%; confiança pela regra dos 90% de vagas"],
    ["P2", "precisão@10, revocação@10, taxa de acerto, cobertura", "qualidade e diversidade do top-10", "precisão@10 é a medida principal"],
    ["P2", "bootstrap (1.000), Wilcoxon pareado, Holm", "comparar os métodos nos mesmos usuários", "melhor se o IC exclui 0 e a diferença é ≥ 0,01"],
]

TABELA_PERFIS = [
    ["Grupo", "Usuários", "Perfil", "Nota média", "Avaliações (mediana)"],
    ["0", "13,6%", "notas variadas e baixas", "3,30", "50"],
    ["1", "14,5%", "drama", "3,77", "60"],
    ["2", "13,0%", "comédia e romance", "3,70", "50"],
    ["3", "22,4%", "suspense e crime, filmes populares", "3,82", "46"],
    ["4", "21,6%", "muito ativos e ecléticos", "3,54", "318"],
    ["5", "14,9%", "ação, aventura e ficção", "3,90", "64"],
]

TABELA_P2 = [
    ["Método", "Precisão@10", "Revocação@10", "Taxa de acerto", "Filmes distintos"],
    ["A: popularidade na população", "0,1256", "0,1033", "56,41%", "160"],
    ["B: popularidade no grupo da P1", "0,1411", "0,1222", "61,19%", "200"],
    ["C: regras da população", "0,1620", "0,1455", "66,29%", "185"],
    ["D: regras do grupo da P1", "0,1807", "0,1679", "69,72%", "289"],
]


LEGENDAS = {
    "Tabela 1": "Valores faltantes e tratamento (seção 2.7 do notebook).",
    "Tabela 2": "Correlações e testes (1.8-a, 1.8-d, 2.4, 4.2-c e 5.7).",
    "Figura 1": "Escolha de k: silhueta dos usuários contra as linhas de base (nuvem normal e pontos uniformes; faixa "
                "até o máximo das 10 réplicas), por k; linha cheia: k-médias ajustado na amostra; tracejada: em todos "
                "os usuários; linha vertical: k = 6 (seção 4.2).",
    "Tabela 3": "Os seis perfis da P1 (seção 4.5).",
    "Figura 2": "Perfil de cada grupo: média do grupo menos a média geral, em desvios-padrão de cada atributo; inclui "
                "a nota média, que ficou fora da entrada da P1 e só descreve os grupos (seção 4.5).",
    "Figura 3": "Os 5.000 usuários da amostra fixa projetados em duas dimensões pelo FastMap (pivôs A e B de cada "
                "eixo marcados) e pelo PCA clássico; estrelas M0 a M5: medoides dos grupos 0 a 5; X: centroides do "
                "k-médias; três dos quatro pivôs são usuários atípicos (seção 4.5-c).",
    "Tabela 4": "Avaliação da recomendação top-10 em 160.776 usuários (seção 5.6). Regras do grupo × regras da "
                "população: +0,0187 de precisão@10 (IC 95% de 0,0183 a 0,0191); × popularidade do grupo: +0,0396 "
                "(0,0393 a 0,0399); Wilcoxon com Holm, p ≈ 0 nas duas (seção 5.7). Os grupos da P1 foram calculados "
                "também com as avaliações de teste, o que pode favorecer B e D (limitações na seção 9 deste "
                "relatório). No grupo 0, C supera D (0,0924 contra 0,0896).",
    "Figura 4": "Precisão@10 por método (à esquerda; C2 = regras da população com pares e trios; barras de erro: IC "
                "95% com 200 reamostragens, sem parear) e por grupo da P1 (à direita; azul A, laranja B, verde C, "
                "vermelho D) (seção 5.7).",
    "Tabela 5": "Critérios de avaliação e medidas coletadas (seções 0, 4.1, 4.2-c, 4.5-b, 4.5-c, 5.1, 5.6 e 5.7).",
}

LARGURA_TEXTO = 15.0  # cm: A4 menos 3 cm de cada lado, como no modelo da SBC


def registrar_fontes():
    """Times New Roman (TrueType), com letras gregas e símbolos matemáticos; o modelo da SBC usa Times."""
    nomes = {"Times": "Times New Roman.ttf", "Times-B": "Times New Roman Bold.ttf",
             "Times-I": "Times New Roman Italic.ttf", "Times-BI": "Times New Roman Bold Italic.ttf"}
    for nome, arquivo in nomes.items():
        pdfmetrics.registerFont(TTFont(nome, str(FONTES / arquivo)))
    pdfmetrics.registerFontFamily("Times", normal="Times", bold="Times-B", italic="Times-I", boldItalic="Times-BI")


def figura(nb, cabecalho, largura_cm, recorte=None):
    """recorte: (esquerda, topo, direita, base) em fração da imagem, para ampliar um painel."""
    for c in nb.cells:
        if c.cell_type == "code" and c.source.startswith(cabecalho):
            for o in c.outputs:
                if "image/png" in o.get("data", {}):
                    dados = base64.b64decode(o["data"]["image/png"])
                    if recorte:
                        from PIL import Image as PILImage
                        im = PILImage.open(io.BytesIO(dados))
                        w, h = im.size
                        im = im.crop((int(recorte[0] * w), int(recorte[1] * h), int(recorte[2] * w), int(recorte[3] * h)))
                        buf = io.BytesIO()
                        im.save(buf, format="PNG")
                        dados = buf.getvalue()
                    img = Image(io.BytesIO(dados))
                    escala = largura_cm * cm / img.imageWidth
                    img.drawWidth, img.drawHeight = img.imageWidth * escala, img.imageHeight * escala
                    return img
    raise SystemExit(f"figura não encontrada: {cabecalho}")


def tabela(linhas, larguras, estilo, estilo_cabecalho):
    """Tabela no estilo dos artigos em LaTeX (booktabs): filetes acima, abaixo do cabeçalho e no fim, sem grade."""
    dados = [[Paragraph(str(v), estilo_cabecalho) for v in linhas[0]]]
    dados += [[Paragraph(str(v), estilo) for v in linha] for linha in linhas[1:]]
    escala = LARGURA_TEXTO / sum(larguras)
    t = Table(dados, colWidths=[w * escala * cm for w in larguras], repeatRows=1, hAlign="CENTER")
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.9, colors.black),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                           ("LINEBELOW", (0, -1), (-1, -1), 0.9, colors.black),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return t


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    nb = nbformat.read(sys.argv[1], as_version=4)
    destino = Path(sys.argv[2])
    destino.parent.mkdir(parents=True, exist_ok=True)
    registrar_fontes()

    def estilo(nome, **kw):
        base = dict(fontName="Times", fontSize=12, leading=14.5, alignment=TA_JUSTIFY)
        base.update(kw)
        return ParagraphStyle(nome, **base)

    titulo = estilo("titulo", fontName="Times-B", fontSize=16, leading=19, alignment=TA_CENTER, spaceAfter=14)
    autores = estilo("autores", fontName="Times-B", alignment=TA_CENTER)
    afiliacao = estilo("afiliacao", alignment=TA_CENTER, spaceBefore=6)
    nota = estilo("nota", fontSize=10, leading=12, alignment=TA_CENTER, spaceBefore=8)
    resumo = estilo("resumo", fontName="Times-I", leftIndent=0.8 * cm, rightIndent=0.8 * cm, spaceBefore=12)
    secao = estilo("secao", fontName="Times-B", fontSize=13, leading=16, alignment=0, spaceBefore=14)
    primeiro = estilo("primeiro", spaceBefore=6)
    seguinte = estilo("seguinte", spaceBefore=6, firstLineIndent=1.27 * cm)
    legenda = estilo("legenda", fontSize=10, leading=12, leftIndent=0.6 * cm, rightIndent=0.6 * cm)
    celula = estilo("celula", fontSize=10, leading=11.5, alignment=0)
    cabecalho = estilo("cabecalho", fontName="Times-B", fontSize=10, leading=11.5, alignment=0)
    referencia = estilo("referencia", spaceBefore=6, leftIndent=0.6 * cm, firstLineIndent=-0.6 * cm)

    def rotulo(nome):
        return Paragraph(f"<b>{nome}.</b> {LEGENDAS[nome]}", legenda)

    def marcado(nome):
        espaco = Spacer(1, 8)
        espaco._flutuante = nome  # para saber em que página o flutuante começou
        return espaco

    def flutuante_tabela(nome, linhas, larguras):  # legenda de tabela acima, como no modelo
        return lambda: KeepTogether([marcado(nome), rotulo(nome), Spacer(1, 4),
                                     tabela(linhas, larguras, celula, cabecalho), Spacer(1, 6)])

    def flutuante_figura(nome, cabecalho_celula, largura, recorte=None):  # legenda de figura abaixo
        return lambda: KeepTogether([marcado(nome), figura(nb, cabecalho_celula, largura, recorte), Spacer(1, 4),
                                     rotulo(nome), Spacer(1, 6)])

    flutuantes = {
        "3.": [("Tabela 1", flutuante_tabela("Tabela 1", TABELA_FALTANTES, [4.4, 3.8, 9.2]))],
        "4.": [("Tabela 2", flutuante_tabela("Tabela 2", TABELA_TESTES, [6.6, 4.8, 6.0]))],
        "6.": [("Figura 1", flutuante_figura("Figura 1", "# [4.2]", 9.5, (0.339, 0, 0.67, 1))),
               ("Tabela 3", flutuante_tabela("Tabela 3", TABELA_PERFIS, [1.3, 1.8, 7.3, 2.2, 3.4])),
               ("Figura 2", flutuante_figura("Figura 2", "# [4.5]", LARGURA_TEXTO, (0, 0, 0.645, 1))),
               ("Figura 3", flutuante_figura("Figura 3", "# [4.5-c]", LARGURA_TEXTO))],
        "7.": [("Tabela 4", flutuante_tabela("Tabela 4", TABELA_P2, [5.0, 2.4, 2.6, 2.3, 2.7])),
               ("Figura 4", flutuante_figura("Figura 4", "# [5.7]", LARGURA_TEXTO))],
        "8.": [("Tabela 5", flutuante_tabela("Tabela 5", TABELA_CRITERIOS, [1.5, 4.5, 4.3, 4.7]))],
    }

    # Sequência de blocos: ("texto", fábrica) ou ("flutuante", nome, fábrica). Cada montagem cria flowables novos.
    blocos = [("texto", lambda: [Paragraph(TITULO, titulo), Paragraph(AUTORES, autores),
                                 Paragraph(AFILIACAO, afiliacao), Paragraph(NOTA, nota),
                                                      Paragraph(f"<font name='Times-B'>Resumo.</font> {RESUMO}", resumo)])]
    for titulo_secao, paragrafos in SECOES:
        for i, texto in enumerate(paragrafos):
            if i == 0:  # o título não fica sozinho no pé da página, mas não arrasta o parágrafo inteiro
                blocos.append(("texto", lambda ts=titulo_secao, tx=texto: [CondPageBreak(3 * cm),
                                                                            Paragraph(ts, secao),
                                                                            Paragraph(tx, primeiro)]))
            else:
                blocos.append(("texto", lambda tx=texto: [Paragraph(tx, seguinte)]))
        for nome, fabrica in flutuantes.get(titulo_secao.split(" ")[0], []):
            blocos.append(("flutuante", nome, fabrica))
    blocos.append(("texto", lambda: [CondPageBreak(3 * cm), Paragraph("Referências", secao)]
                   + [Paragraph(r, referencia) for r in REFERENCIAS]))

    class Documento(SimpleDocTemplate):
        def afterFlowable(self, f):
            if type(f).__name__ in ("_FrameBreak", "LCActionFlowable", "CondPageBreak", "PageBreak"):
                return  # passos de controle de página, sem conteúdo
            self.registro.append((getattr(f, "_flutuante", None), self.page, self.frame._y - self.frame._y1))

    def montar(saida):
        historia = []
        for b in blocos:
            historia.extend(b[1]() if b[0] == "texto" else [b[2]()])
        doc = Documento(saida, pagesize=A4, leftMargin=3 * cm, rightMargin=3 * cm, topMargin=3.5 * cm,
                        bottomMargin=2.5 * cm, title=TITULO, author=AUTORES)
        doc.registro = []
        doc.build(historia)
        return doc.registro

    # Como os flutuantes do LaTeX: um flutuante que não cabe no resto da página deixaria um buraco; o parágrafo
    # seguinte sobe para antes dele (e dos flutuantes que vêm junto, na mesma ordem) e o documento é montado de novo,
    # até não sobrar buraco grande.
    LIMIAR = 4 * cm
    for _ in range(60):
        registro = montar(io.BytesIO())
        movido = False
        for k in range(1, len(registro)):
            nome, pagina, _sobra = registro[k]
            _, pagina_antes, sobra_antes = registro[k - 1]  # último conteúdo desenhado antes do flutuante
            if nome and pagina == pagina_antes + 1 and sobra_antes > LIMIAR:
                pos = next(i for i, b in enumerate(blocos) if b[0] == "flutuante" and b[1] == nome)
                seguinte_texto = next((i for i in range(pos + 1, len(blocos) - 1) if blocos[i][0] == "texto"), None)
                if seguinte_texto is not None:  # o texto sobe para antes do flutuante; a ordem dos flutuantes se mantém
                    blocos.insert(pos, blocos.pop(seguinte_texto))
                    movido = True
                    break
        if not movido:
            break
    montar(str(destino))
    print(f"Relatório gravado em {destino}")


if __name__ == "__main__":
    main()
