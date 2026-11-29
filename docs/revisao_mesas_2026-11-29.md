# Revisão geral antes da P1 (29/11/2026)

Pedido do aluno: "dar uma validada em tudo com as mesas até aqui, antes de prosseguir com a P1". Quatro mesas independentes revisaram a v10, que é o notebook entregue: as seções 0 a 3, as 30 figuras, o código em `fonte/`, as análises, os documentos e os testes. Nenhuma mesa editou arquivos.

| Mesa | Foco | Membros |
|---|---|---|
| 1 | números e coerência entre texto, saídas e documentos | estatístico, colega, revisor |
| 2 | seções 0 a 2 (problema, seleção, pré-processamento) | professores de Mineração, IA e Banco de Dados; cientista de dados; estatístico |
| 3 | seção 3 e prontidão para a P1 | professores de Mineração e IA; estatístico; cientista de dados; especialista em geometria de dados |
| 4 | forma, regras do material e reprodutibilidade | engenheiro de dados; professores de Banco de Dados e de Mineração; colega |

**Conferido pelo Claude depois das mesas:**
- os erros de texto (Western, mediana 71, período 0,1 dia e Q3 40,3, atípicos da 3.8, 20 gêneros, `prop_avaliacoes_total`, "base completa" na 2.4, `links` fora dos dados-alvo, referências a versões, contagem 1/√N);
- o erro de denominador da 2.6-d;
- as duplicatas por TMDb (34 códigos em 69 filmes; nenhum `imdbId` repetido);
- os números novos da mesa 3, reproduzidos com os scripts dela.

O que não foi conferido um a um (defeitos de figuras, vazamento indireto do kNN, intervalos de confiança) está marcado com o nome da mesa.

## Status (29/11/2026)

O aluno aprovou as correções de texto ("Sim, corrigir texto"). Foram aplicadas sem nova execução: o notebook foi remontado com as saídas da execução no Colab da v10, as 47 células de código ficaram com a mesma saída e os 31 números de controle continuam iguais.

- **Aplicado:**
  - A1 a A13 e as melhorias de texto menores (com uma exceção, abaixo);
  - os documentos da parte D;
  - o script `analises/custo_p2_excluidos.py`, com os números do custo para a P2 (127, 12, 382, 50, 163, 5.530 e 1.562; todos conferem);
  - um teste novo em `tests/test_notebook.py`, que barra referências a versões, ao professor e ao Claude no texto do notebook. Ele acusaria 7 trechos na versão anterior às correções.
- **Mantido:** "taxa de ruído de referência" para o erro do Naive Bayes. O termo vem das anotações do aluno sobre a disciplina, e a descrição da 2.2-c já explica que é uma referência.
- **Fica para depois:**
  - as mudanças de código (parte B), inclusive o texto impresso sobre `links` (1.4) e sobre `prop_avaliacoes_total` (3.2), que só muda numa nova execução;
  - as decisões do aluno (parte C);
  - leituras curtas na 2.1 e na 2.3;
  - o vazamento indireto do kNN medido pela mesa 2 (83,15% contra 83,37%; o mínimo de avaliadores continua 3), que ainda não tem script em `analises/`.

**Atualização (29/11/2026, v11):** o aluno seguiu a mesa e tirou os desvios relativos da entrada principal (C1), e liberou a P1, que entrou com as mudanças de código da parte B (exceto B5, dispensado porque a P1 está no mesmo notebook). Pré-registro na D9; resultado na justificativa 30. A confiabilidade dos desvios relativos está em `analises/confiabilidade_desvio_relativo.py`. Continuam pendentes: C2 (duplicatas com título diferente; a 2.1 agora as conta e a 2.2-a declara a limitação), C4 (limiar 4,0) e C5 (o que vai para o professor).

## Resultado geral

- **Código:** faz o que o texto diz. A mesa 2 replicou a validação do kNN até a primeira casa decimal (83,37%). A mesa 3 reproduziu D2, PCA, MLE e Hopkins com um script independente.
- **Execuções:** Mac e Colab dão 31 de 31 números de controle iguais.
- **Testes:** os testes rápidos passam.
- **Git:** limpo e igual ao remoto.
- **Entrega:** a cópia entregue é igual ao notebook do repositório.
- **Onde estão os problemas:** na leitura das saídas, não nos cálculos. São textos herdados de versões antigas, uma tabela lida com pressa (Western) e afirmações mais fortes que a evidência. **Nenhum muda uma decisão.**

## A. Erros de texto (só markdown; corrige sem nova execução)

| # | Local | Erro | Correção |
|---|---|---|---|
| A1 | 3.5-c (célula 105), 3.10, Estado da análise, D7, justificativa 20, resumo | "todos os 18 gêneros precisam de 7 componentes nas 5 amostras; Western é o único com uma amostra em 6". A saída dá Western com D2 mediano 5,97: d′ = 6 na mediana, de 6 a 7, em pelo menos 3 das 5 amostras. A figura marca d′ = 6. | "17 dos 18 públicos têm d′ = 7 nas 5 amostras; Western fica com 6 na mediana (6 a 7)". A conclusão se mantém: a faixa se sobrepõe à dos sorteados, e a diferença (−0,23) é menor que a do placebo (−0,36). (mesas 1, 3 e 4) |
| A2 | 1.6 (célula 26) | mediana de 70 avaliações por usuário; a saída dá 71 | 71 (mesas 1, 2 e 4) |
| A3 | 1.6-b (célula 29), tabela 1.9, justificativas, anotações, resumo | "mediana 0 dia (Q3 = 38,3)"; a saída dá mediana 0,1 dia e Q3 de 40,3 | "metade dos usuários fez todas as avaliações em até 0,1 dia (cerca de 2,4 horas); Q3 = 40,3 dias" (mesas 1, 2 e 4) |
| A4 | 3.8 (célula 115) | "gêneros raros geram [...] a maior parte dos atípicos". Na 3.7-a, os atípicos vêm de Horror, Animation e da forma de dar notas, e nenhum é raro. | "geram os valores extremos no z-score (3.3) e, no min-max, quase não pesam" (mesa 1) |
| A5 | 1.8 (célula 40) | "o perfil completo, com os 20 gêneros"; são 18 | 18 (mesa 1) |
| A6 | 3.2 (célula 89) | `prop_avaliacoes_total` "é muito assimétrica e dominaria a distância". Isso só vale no z-score. Em min-max ela pesaria cerca de 0,04% da variância. | A decisão fica, e o motivo muda: mede atividade, não gosto; a atividade entra no vetor revisado em log (mesa 3) |
| A7 | 3.5-b (célula 102), justificativa 20 | "o PCA principal fica perto da dimensão de correlação (7 para D2 = 6,17), como a regra pretendia" é verdade por construção. Medido dentro do PCA de 7, D2 cai para 4,89 e o MLE para 7,23. | "Tem ⌈D2⌉ = 7 componentes por construção; dentro dele, D2 cai de 6,17 para 4,89: guarda a estrutura média, não a fina". Recuperar D2 ≈ 6 pediria cerca de 14 componentes (conferido). (mesas 1 e 3) |
| A8 | 2.4 (célula 73), justificativa 15 | "Todas as medidas usam a base completa". A 2.5 usa um recorte de 500 × 300, e a seção 3 mede D2, ρ, distâncias, MLE, dimensão local e Hopkins em amostras. | A 2.4 vira o plano de amostragem: onde há amostra, de que tamanho, com que semente e para quê (mesa 2) |
| A9 | 1.4 (saída da célula 10) | "Tags e links ficam fora dos dados-alvo". `links` é a chave da 2.2-a (TMDb) e da 2.2-b (IMDb). | "Tags ficam fora; `links` entra só como chave". Citar o IMDb como segunda fonte na 1.1. É texto impresso por código, então só muda numa nova execução. (mesa 2) |
| A10 | 0, 2.2-c, 3.2, 3.4, 3.7, 3.8, 3.8-b; 1.8 | 7 referências a versões ("esta versão", "versão anterior", "na v7", "antes", "agora") e "como orientado pelo professor". Três números (66,84; 1,66; 2,38) não estão em nenhuma saída. | Tirar as referências; onde a comparação importa, imprimi-la na própria execução (mesas 1 e 4) |
| A11 | 2.2-d (célula 68) | Os números do custo para a P2 (127, 12, 382 e 50 positivas, 5.530 filmes) não estão em nenhuma saída nem em `analises/`. | Gravar a medição num script curto em `analises/`, com o resultado em arquivo, e citá-lo (mesa 1) |
| A12 | 2.2-c (célula 65) | "Contar os gêneros [...] quase não ajuda". Com peso 1/√N, a contagem passa de 10 pontos sobre o chute nas faixas 5–9 (+10,1) e 50+ (+14,7). | "ajuda menos que o kNN: 6 a 15 pontos acima do chute, contra 24 a 40" (mesas 1 e 2) |
| A13 | 2.2-c | O "acerto" não está definido. É top-1: o gênero previsto está entre os gêneros do filme. | Definir a métrica e escrever "acerta um dos gêneros do filme em 83%" (mesa 2) |

**Melhorias de texto menores, apontadas pelas mesas:**
- **3.1-b, zeros do desvio por gênero:** o denominador são todos os usuários. Entre quem tem o valor, a fração é 13,8% em Film-Noir e 9,1% em Animation. "Quase sempre com 2 ou 3 avaliações" não tinha saída; a mesa 3 conferiu de 84% a 92%.
- **3.5-c:** "efeito de selecionar 10% por qualquer atributo" se apoia num único placebo, a nota média.
- **3.7-b:** o limiar de Hopkins 0,75 é apresentado como referência usual.
- **2.2-b, títulos de TV:** "na amostra dos 149" só 8 aparecem; dos 750 que sobram, 586 são de TV e 149 são vídeos.
- **2.2-b, margem de erro:** "240 filmes" confunde com os 240 excluídos.
- **2.2-c:** o termo "taxa de ruído de referência" não serve para o Naive Bayes, porque o kNN erra menos que ele. Melhor "erro de referência de um classificador simples".
- **2.5:** o "primeiro gênero" é o primeiro em ordem alfabética.
- **Termos:** "outliers" e "valores atípicos" misturados; "fim estranho" entre aspas.
- **Leituras:** algumas não têm a linha de consequência para a etapa seguinte, e a 2.1 e a 2.3 não têm leitura.

## B. Mudanças de código (exigem nova execução no Colab, cerca de 41 min)

| # | Local | Problema | Proposta |
|---|---|---|---|
| B1 | 2.6-d (`fonte/02_preprocessamento.py:950`) | `fora = total_por_grupo − dentro` usa o total dos dados-alvo (25.000.095), enquanto `dentro` vem dos dados tratados (24.998.518) | Total por grupo de nota calculado em `ratings_clean`. A conclusão deve se manter, mas só se afirma depois de rodar. (mesa 2; conferido) |
| B2 | 3.7-b | Hopkins só contra dados uniformes. Uma nuvem normal com a mesma covariância já dá 0,590 no PCA (dados 0,678) e 0,663 no min-max (dados 0,752). O excesso sobre esse nulo é igual nos dois espaços (0,088 e 0,089). | Acrescentar esse nulo; não ordenar espaços pelo Hopkins bruto; qualificar o 0,75 (mesa 3; conferido) |
| B3 | figuras | **Figura 7:** os histogramas de volume viram uma barra só (faixas lineares em eixo log). **Figura 10:** rótulos sobrepostos e sem valores. **Figura 30:** séries com a mesma cor e marcador. **Célula 3:** barras de progresso do download e avisos em inglês. Histogramas sem média e desvio-padrão em algumas figuras (2, 4, 11, 13, 17, 22, 26 e 27). | Uma função já existente (`histograma_media_dp` com `log_x`), cores por espaço e silenciar o download (mesa 4) |
| B4 | 1.4 | O texto impresso sobre `links` (A9) | Junto com B1 |
| B5 | saídas para a P1 | Nada é gravado: a P1 teria de executar as seções 1 a 3 de novo. O revisado sem os desvios não tem nome nem marca de atípicos. | Gravar matrizes, marcas e parâmetros com MD5; nomear `X_rev_sem_dp_pca` e sua marca (mesa 3) |
| B6 | 1.1-b | Só imprime a versão do Spark; o sklearn do Mac difere do Colab. | Imprimir as versões das bibliotecas; fixar as 4 sem versão no `requirements.txt` (mesa 4) |

## C. Decisões do aluno

1. **Desvios relativos (`dprel`) na entrada principal da P1:** era o ponto em aberto da D7. A mesa 3 recomenda tirá-los, por 4 × 1.
   - **Entrada principal proposta:** o PCA do vetor revisado sem os desvios (7 componentes, 80,34%). O revisado com os desvios (9 componentes, 67,32%) e o vetor base (7, 85,73%) viram variantes pré-registradas, e os desvios servem para descrever os grupos.
   - **Motivo novo, medido e conferido:** confiabilidade metade-metade (cada avaliação sorteada para uma de duas metades, com correção de Spearman-Brown). Dá de 0,17 a 0,31 nos desvios relativos (mediana 0,24), contra 0,77 nas proporções e 0,84 no desvio geral. Cerca de três quartos da variação dos desvios entre usuários é ruído de amostragem, e eles ocupam 2 dos 9 componentes.
   - **Voto contrário (cientista de dados):** a P1 roda as três entradas de qualquer jeito; trocar o rótulo custa texto e não muda o que se executa.
2. **Filmes duplicados com títulos diferentes.**
   - **O que foi encontrado:** a regra da 2.2-a só funde títulos idênticos. Pelo TMDb, 34 códigos aparecem em 69 filmes. Fora os 8 pares já fundidos, alguns são o mesmo filme com outro título:
     - Pokémon 3 e Spell of the Unown;
     - Pokémon 4Ever e Celebi;
     - Force Majeure (Turist) e Force Majeure;
     - Cemetery of Splendour e Splendor;
     - David Lynch: The Art Life de 2016 e de 2017;
     - talvez Fuel.

     Outros são filmes diferentes (os dois King Lear, A Farewell to Arms de 1932 e de 1957), então TMDb igual sozinho não basta.
   - **Peso:** são 1.851 avaliações (0,007%), e David Lynch: The Art Life está entre os 240 excluídos, embora tenha uma cópia com gênero.
   - **Votos da mesa 2:** 5/5 por declarar e auditar o TMDb na 2.1; 3/5 por estender a regra antes da P2 ("mesmo TMDb + código IMDb ausente numa cópia + gênero em comum ou uma cópia sem gênero"), porque na P2 o item é o filme. Muda contagens, então exige nova execução.
3. **Quando fazer as mudanças de código (B):** já, numa nova execução no Colab, ou junto com a primeira execução da P1.
   - Texto (A): 4/4 por corrigir já.
   - Figuras: 2 × 2. O professor de Mineração e o colega querem antes, para a banca.
4. **Limiar de nota positiva (4,0):** a lista "Pendências do aluno" (`docs/decisoes.md`) diz que ele só define `prop_positivas`. Mas ele também define os itens da P2. Fica para quando a P2 começar.
5. **O que vai para o professor:** a pasta de entrega guarda as versões v4 a v10, o PDF de perguntas e o resumo de transferência (que cita o Claude e slides). A mesa 4 sugere enviar só o `.ipynb` atual.

## D. Documentos desatualizados

- **Resumo de transferência:** só o topo está na v10; o corpo (seções 3.x) descreve a v3/v4 sem aviso. Também desatualizadas a linha "A v6 termina na seção 3" e a 444(b), "aquelas avaliações… perguntar", já esclarecida.
- **`docs/decisoes.md`:**
  - "Pendências do aluno" incompleta: falta o ponto em aberto da D7, a afinidade por grupo "devolvida ao aluno" e o escopo da P1, e o texto sobre o limiar 4,0 está errado;
  - D5 sem o status do IMAX na v10;
  - "Medição complementar" (PCA com 80%, z-score) sem marca de superada.
- **`docs/justificativas.md`:**
  - decisão 10 com números da v9;
  - decisão 20 com o histórico v5–v9 errado (v5 e v6 tinham 7 componentes) e o estudo em `analises/` chamado de "completo" (é uma prévia, em outro vetor e com ⌈D2⌉+1);
  - decisão 25 com os números de pivôs e HNSW da v9.
- **`docs/anotacoes_futuro.md`:** "19 itens" de gênero na P2 (são 18) e a frase "no mesmo dia" (A3).
- **`README.md`:** tempo no Colab (32 → cerca de 41 min) e a nota "da v6 à v9", com as células que diferem entre Mac e Colab.
- **`tests/test_notebook.py`:** não pega referências a versões nem a menção ao professor. Proposta: ampliar a regra (mesa 4).

## E. Pré-registro sugerido para a P1 (mesa 3, a partir do item 7 da D7)

- **Entradas:** a principal conforme a decisão C1; as outras duas como variantes; broken-stick (3 e 4) como sensibilidade; sementes fixas.
- **Atípicos:** cada entrada usa a marca do próprio espaço (as marcas do base e do revisado concordam pouco; Jaccard 0,18). Rodar com todos e sem os marcados, e comparar as partições pelo ARI.
- **k-means:** todos os usuários; k de 2 a 15; inicialização aleatória com 20 repetições.
- **Hierárquico:** ligação média e completa sobre cerca de 1.000 microgrupos do k-means; corte no maior salto, conferido pela silhueta. Rand/ARI e Jaccard entre as partições.
- **DBSCAN:** opcional.
- **Métricas:** WSS, BSS e BSS/TSS; silhueta por objeto, grupo e partição numa amostra fixa de 10.000; estabilidade pelo ARI entre metades das avaliações ou por bootstrap.
- **Linhas de base:** dados uniformes e normal com a mesma covariância (mais exigente).
- **Regras fixadas antes:**
  - "há grupos" só se a silhueta passar do percentil 95 do nulo;
  - k pela maior silhueta acima do nulo, com desempate pela estabilidade;
  - entre entradas, vence a mais estável e com mais ganho sobre o nulo, nunca a de silhueta bruta maior, que favorece espaços compactos.
- **Depois:** descrever os grupos (atividade, desvio por gênero, gênero dominante); a dimensão dentro de cada grupo contra subconjuntos sorteados.
- **Atividade (3 × 2):** a atividade em log é cerca de 10% da variância do revisado e o 2º eixo do PCA. Registrar que o perfil inclui atividade e medir a relação entre grupo e quintil de atividade.

## F. Checklist da D7 (mesa 3)

- **Atendidos:**
  - IMAX fora;
  - desvio por gênero na figura da 3.1-b e no vetor revisado;
  - limiar de 0,8;
  - PCA em min-max com covariância;
  - um PCA por critério;
  - distâncias sem o z-score;
  - coordenadas paralelas com 100 usuários;
  - dimensionalidade intrínseca global e local por gênero.
- **Diferenças:**
  - o critério gráfico só com 80%; o item 1 citava também 90%, que daria 9 componentes (91,40%);
  - o broken-stick usa os primeiros autovalores acima da curva; a regra do "último acima" daria 3 no base e 31 no revisado, e o notebook não diz por que não a usa;
  - a LID por usuário resumida por gênero dominante (item 2) não está no notebook;
  - o desenho do item 10 mudou sem registro: 5 amostras em vez de 10, sem o placebo de atividade, 18 públicos em vez de 13, subseção em vez de resumo.
