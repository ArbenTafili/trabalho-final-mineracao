# Planejamento da entrega final (30/11/2026)

Levantamento feito antes da última consultoria, revisado por duas mesas de 7: uma sobre o plano de entrega e os requisitos, outra sobre o desenho da P2.

**Fontes:**
- slide da Avaliação Prática (Aula 20, `PracticalEvaluation.pptx-2.pdf`);
- recado do professor: "MUITO IMPORTANTE: análise de estatísticas descritivas; processo de ETL completo, incluindo valores faltantes; análises de correlação; testes validados estatisticamente";
- aula de padrões frequentes (Lec-18).

**Estado atual:** v11 executada no Colab; seções 0 a 4 (P1 completa); 36 números de controle iguais aos do Mac.

## 1. O que o slide pede e onde está

| Pedido | Onde está | Situação |
|---|---|---|
| Entregar o Colab no Google Classroom | `MovieLens25M_Notebook_KDD_v11_2026-11-29.ipynb` | falta subir |
| **Relatório curto em PDF** por e-mail | — | **não existe** |
| Apresentação resumida só para o professor | — | **não existe** |
| Uma pergunta, P1 **ou** P2 | P1 completa (seção 4) | atendido; a P2 é extra |
| Justificar escolhas | leituras do notebook | atendido. Só conta o que está no notebook e no PDF; `docs/` e `analises/` não vão na entrega. |
| Estatísticas descritivas | 1.5-a (moda, média, mediana, média podada, quartis, variância, DP, assimetria, curtose); 1.6; 3.1-b; 4.5 | atendido; falta uma tabela-resumo **no relatório** |
| ETL completo, com valores faltantes | extração em 1.1 e 2.2-b (IMDb); transformação de 2.1 a 2.3 e 3.1; a tabela da 2.2 já decide os ausentes com as alternativas da aula | **em partes:** "ETL" e "faltante" não aparecem no notebook; falta juntar os faltantes numa tabela; **não há carga** |
| Análises de correlação | 1.8-a a 1.8-d, 2.5, 3.2, 3.8-a, 4.5 | atendido |
| Testes validados estatisticamente | 1.8-d (IC de Fisher, ANOVA, Kruskal-Wallis, qui-quadrado com V de Cramér), 2.6-d, 3.7-b (Hopkins com controles), 4.2 (nulos e estabilidade) | **em partes:** a P1 não tem p-valor, e com 10 réplicas o menor p possível é 0,09; falta a ressalva de independência nos qui-quadrados de 25 milhões de avaliações |
| Detalhar critérios de avaliação | seção 0 e 4.1 (pré-registro D9) | atendido; a seção 0 ainda promete a P2 |
| Reportar medidas | 4.2 a 4.7, conferidas contra as saídas | atendido |
| Identificar o grupo | — | **faltam os nomes da dupla** |

**O escopo está desatualizado em 4 lugares:**
- a célula 0 diz que P2 e interpretação "vêm na próxima entrega";
- a seção 0 promete a P2;
- o título da 4.7 é "entrada de P2";
- o "Estado da análise" diz o mesmo.

**Falta a última etapa do KDD,** interpretação e avaliação, que deve ser uma seção 5 da P1, independente da P2.

## 2. Plano em ordem (decisão das mesas)

### Passo 0. Consultoria (hoje)
Perguntar primeiro o prazo; as demais perguntas estão na seção 5.

### Passo 1. Versão de segurança, só em texto, sem executar (1 a 2 h)
Montada sobre as saídas da v11, como em 29/11. Fica pronta para subir mesmo que nada mais dê certo.
1. **Nomes da dupla** na célula 0.
2. **Resumo e mapa no topo:** cerca de 10 linhas com a resposta à P1 e uma tabela "requisito → seção".
3. **Escopo** corrigido nos 4 lugares.
4. **Nova 2.7, "ETL e valores faltantes (ausentes)":**
   - tabela E/T/L com as contagens: 25.000.095 → 24.998.518; 7 fusões e 171 avaliações; 4.823 gêneros e 409 anos vindos do IMDb; 240 filmes e 1.406 avaliações excluídos;
   - tabela de faltantes que parte da tabela da 2.2, com as colunas atributo, quantidade, causa, alternativa da aula (ignorar, adaptar, descartar, substituir), tratamento e efeito;
   - linhas que faltavam:
     - 3 filmes continuam sem ano;
     - 123 sem correspondência no IMDb (12.283 avaliações);
     - zeros estruturais das proporções de gênero (não são imputação);
     - 48.406 dos 59.047 filmes entram na 1.8-b;
     - 3.369 filmes sem avaliação fora da P1;
     - desvio por gênero fora do vetor base e, no revisado, na forma relativa com 0;
     - a regra da mediana do ano médio, que não se aplicou a nenhum usuário;
   - validações já feitas: 0 nulos, 0 duplicatas, 0 avaliações órfãs, cobertura de 100% no join, IMDb 1:1 com MD5;
   - carga: as views do Spark SQL, em memória.
5. **Seção 5, Interpretação e avaliação:**
   - a resposta à P1: 6 perfis estáveis, com separação fraca, que superam uma nuvem única;
   - o que se pode fazer com os perfis;
   - limitações e ameaças à validade;
   - a defesa do k\*: regra fixada antes; 4, 5 e 6 quase empatam; com 6, todos os grupos têm ≥ 13% e são interpretáveis.
6. **Frases sobre independência e comparações múltiplas** na 1.8-d e na 2.6-d. Avaliações do mesmo usuário não são independentes, então os p-valores saem otimistas; com p ≤ 2×10⁻¹³⁷, passam até em Bonferroni, e a leitura continua pelo V de Cramér.
7. **Linguagem:** não usar "grupos naturais" no relatório nem na apresentação. Dizer "supera uma nuvem normal única com a mesma covariância; separação fraca (silhueta 0,167)".
8. **Repositório:** testes e README atualizados (aceitar a 2.7 e a seção 5; 53 minutos no Colab).

### Passo 2. Relatório em PDF e roteiro (começar já, com os números da v11)
- Relatório de 4 páginas (A4, 11 pt, 3 figuras), estrutura na seção 3.
- Roteiro de 7 minutos, na seção 4.
- Conferir por script que todo número do PDF está nas saídas do notebook.

### Passo 3. Uma execução limpa no Colab, só se houver folga (cerca de 1 dia útil)
Um lote pequeno, só de acréscimos, sem mudar nada do que já existe. Os 36 números de controle têm de ficar **iguais**. Se mudar algum, ou se a execução falhar, entrega-se a versão de segurança.
1. **Monte Carlo no k\*** (prioridade 1): célula nova depois da 4.2, só no k\* = 6, com 99 réplicas da nuvem normal e sementes próprias, sem mexer na varredura (senão o k\* pode virar 4). Reporta o p (mínimo 0,01) e o z. Registra que a silhueta supera a maior réplica normal em todos os k de 2 a 12.
2. **Carga em Parquet:**
   - o que gravar: avaliações tratadas, filmes tratados com `origem_genero` e `origem_ano`, mapa de fusão e o perfil com `grupo_p1`, num caminho relativo;
   - reler e conferir com assert (contagem, soma das notas, esquema);
   - as células seguintes não passam a ler do Parquet.
3. **2.4:** qui-quadrado de aderência da amostra de notas e KS nos atributos da amostra de 3.000 usuários. H0 é verdadeira por construção; o teste confere o sorteio.
4. **Opcional:** ICs do kNN na 2.2-c. Wilson por faixa; a diferença kNN − chute é pareada (McNemar).

**Ordem de corte dentro do lote:** ICs do kNN → qui-quadrado e KS → Parquet → Monte Carlo, que é o último a sair.

**Sai:** o Kruskal-Wallis por atributo nos grupos da P1 (1 × 6). Os grupos foram formados com esses atributos, então o p ≈ 0 é garantido.

### Passo 4. P2, só se o professor disser que vale nota e o passo 1 estiver pronto
Votos: mesa do plano, 1 × 6 contra entrar sem essa condição; mesa da P2, a favor da versão mínima, que é viável (seção 6).

Se entrar, vai na mesma execução do passo 3 (cerca de 5 minutos a mais no Colab).

Se não entrar, o relatório traz a D10 como trabalho futuro, num parágrafo.

### Passo 5. Entrega
- Classroom: o `.ipynb` com as saídas. A primeira célula traz as instruções: o recorte do IMDb, cerca de 53 minutos de execução e quais números mudam sem o recorte.
- E-mail: o PDF.
- Pasta de entrega: só o `.ipynb` final e o PDF.
- O recorte do IMDb não fica público (licença não comercial); se o professor precisar, vai por link privado.

**Nunca se corta:** relatório, nomes, escopo, interpretação e entrega. **O primeiro a sair é a P2.**

## 3. Relatório curto (4 páginas, A4, 11 pt)

| Seção | O que mostra | Tabela / figura | Espaço |
|---|---|---|---|
| Cabeçalho | título, nomes, disciplina, link do Colab | — | 3 linhas |
| 1. Pergunta e abordagem | P1; instância = usuário; sem classe, logo agrupamento; KDD; a resposta numa frase | — | 8 linhas |
| 2. Dados e descritivas | 25.000.095 avaliações, 162.541 usuários, 62.423 filmes; nota assimétrica; volume muito assimétrico; matriz com 0,26% preenchida | Tab. 1 (descritivas); Fig. 1 (nota com média e DP; avaliações por usuário em escala log) | ½ pág. |
| 3. ETL e faltantes | E/T/L com contagens; validação do preenchimento (97,7% de concordância com o IMDb; kNN 83%); critério de "não pesa" | Tab. 2 (E/T/L); Tab. 3 (faltantes) | ¾ pág. |
| 4. Correlações e testes | com n grande, a leitura é pelo efeito; independência; comparações múltiplas | Tab. 4 (teste, H0, estatística, p, efeito, leitura) | ½ pág. |
| 5. Transformação | perfil revisado; redundância 0,8; min-max × z-score; d′ por critério (3, 4, 4, 6, 7); entrada com 7 componentes (80,34%); Hopkins 0,68 contra 0,59 (normal) e 0,50 (uniforme) | no texto | ⅓ pág. |
| 6. P1 | regra fixada antes; k\* = 6; silhueta 0,167 contra 0,127; estabilidade 0,961; BSS/TSS 0,458; robustez (ARI 0,985 sem atípicos; 0,345 com a ligação completa) | Fig. 2 (silhueta × nulos e estabilidade); Tab. 5 (6 perfis); Fig. 3 (mapa dos perfis) | 1 pág. |
| 7. Interpretação e limitações | núcleo contínuo; grupo de atividade; nota ordinal; chave do IMDb; hierárquico em amostra; k\* entre 4 e 6; P2 como trabalho futuro | — | ⅓ pág. |
| 8. Reprodutibilidade | Colab (~53 min), sementes, MD5 do recorte, 36 controles iguais no Mac e no Colab | — | 3 linhas |

## 4. Roteiro da apresentação (7 minutos)

1. **0:30 — Pergunta e resposta numa frase.**
2. **1:00 — Descritivas.** A assimetria e a esparsidade levam a proporções por usuário.
3. **1:30 — ETL e faltantes.** Cada faltante tem causa, alternativa e efeito medido. A matriz não é imputada, porque a imputação inventa semelhança: a correlação média vai de 0,12 para 0,54.
4. **1:00 — Correlações e testes.** 0,92 indica redundância; −0,52 entre ação e drama; V ≤ 0,12.
5. **1:00 — Transformação.** Do perfil ao PCA com 7 componentes; o Hopkins com controles prevê separação fraca.
6. **1:30 — P1.** Regra fixada antes, silhueta contra os nulos, k\* = 6, perfis e robustez.
7. **0:30 — Limitações, P2 e reprodutibilidade.**

**Perguntas prováveis:**
- Por que P1?
- Por que 6 e não 4?
- Silhueta de 0,17 não é baixa?
- Por que min-max?
- Por que excluir 240 filmes?
- O que é a carga?
- Os testes valem com 25 milhões de avaliações?
- O grupo de atividade é um problema?
- Como reproduzir?

Dividir as telas entre os dois da dupla.

## 5. Perguntas para a consultoria (não entram no material)

1. **Qual o prazo?** Quando e como é a apresentação (presencial, tempo, slides ou o próprio Colab)?
2. A P1 basta? A P2 vale nota extra?
3. Testes: mostrar a 1.8-d e a 4.2 e perguntar se atendem, ou se ele espera um teste específico nos grupos da P1.
4. ETL: o que ele espera da carga? Gravar as tabelas tratadas (Parquet) basta? A tabela de faltantes, em rascunho, atende?
5. Relatório e apresentação: tamanho, formato, modelo e idioma; pode ter link para o repositório?
6. Colab: anexar o `.ipynb` com as saídas ou o link do Drive? Precisa rodar até o fim (cerca de 53 minutos)? E o recorte do IMDb?
7. "Grupos estáveis, com separação fraca, que superam uma nuvem única" é uma resposta aceitável para a P1?
8. A disciplina tem regra para declarar as ferramentas usadas?
9. O limiar 4,0 para "gostou" está bom? Só importa se a P2 entrar.

## 6. P2: desenho revisado pela mesa (D10, a pré-registrar se entrar)

**Viabilidade medida** (Mac; Colab de 2 a 3 vezes mais lento):
- **mineração no treino:** 2,3 s para 714 filmes, 8.827 pares, 177.409 candidatos a trio e 16.372 trios;
- **por grupo, com a recomendação:** cerca de 18 s;
- **avaliação:** os 160.776 usuários, em segundos;
- **custo no Colab:** cerca de 5 minutos.

Trios em SQL ficam de fora (389 milhões de linhas no global, 4 bilhões nos muito ativos). O SQL da aula fica só nos pares globais, com assert contra a matriz esparsa.

**Achados que a P2 precisaria mostrar:**
- **Viés de popularidade:** com confiança ≥ 0,5, o treino global dá 915 regras com só 69 consequentes, e 80% deles estão entre os 20 filmes mais populares.
- **As regras globais vêm dos muito ativos:** em 94,5% dos pares frequentes, o grupo dos muito ativos dá mais da metade do suporte.
- **Confiança de 0,5 é alta demais:** nos grupos que não são de muito ativos, as regras preenchem só 18 a 20% das vagas do top-10.

**Texto da D10, proposto pela mesa:**
1. **Dados:** avaliações tratadas da seção 2 (sem os 240 filmes da D6). Item = filme; transação = usuário; positiva = nota ≥ 4,0 (fixo). Baskets(userId, movieId).
2. **Separação:** em cada usuário com ≥ 5 positivas, round(0,2·n) positivas sorteadas (semente 42) vão para o teste. Mineração, confiança e popularidade usam só o treino.
3. **A-Priori (aula):**
   - Baskets1 = filmes com suporte ≥ s;
   - pares com b1.item < b2.item, GROUP BY e HAVING ≥ s;
   - trios só de candidatos com os três pares frequentes (k ≤ 3).
4. **Contagem:** por matriz esparsa (XᵀX faz o papel do GROUP BY). A autojunção dos pares globais em Spark SQL tem de dar os mesmos pares (assert).
5. **Suporte:** s = ⌈0,02·n⌉, com n = transações de treino, global e por grupo da P1.
   - Tamanho: itens, pares, candidatos e trios, antes e depois da poda; cesta média por grupo.
   - Ligação com a P1 e a D8: filmes frequentes num grupo e não no global; parte do suporte vinda dos muito ativos.
6. **Regras:** X → y, com |X| ≤ 2 e y um filme. Confiança mínima: o maior valor de {0,5; 0,4; 0,3; 0,2} com que as regras de pares preenchem ≥ 90% das vagas do top-10 em todos os métodos, medido no treino.
7. **Recomendação:**
   - disparam as regras com X ⊆ positivas de treino; voto = soma das confianças; candidatos = filmes sem avaliação no treino;
   - top-10 por voto; vagas sem voto e empates vão para a regra default (popularidade no treino, global ou do grupo); depois, movieId.
8. **Métodos:** A, popularidade global; B, popularidade no grupo; C, regras globais; D, regras por grupo. Principal: regras de pares; pares + trios como variante.
9. **Medidas:**
   - por usuário: precisão@10 (principal), revocação@10 e acerto;
   - por método: cobertura, vagas preenchidas por regras e parte das recomendações nos 20 filmes mais populares.
10. **Comparações principais, pareadas:** D × C (os grupos da P1 ajudam?) e D × B (as regras superam a popularidade do grupo?). IC 95% por bootstrap de usuários (1.000 reamostragens) e Wilcoxon, com Holm.
11. **Decisão:** "melhor" se o IC exclui 0 e a diferença é ≥ 0,01; "empate prático" se o IC fica dentro de ±0,01; senão, "inconclusivo".
12. **Conferência à mão:** suporte e confiança de uma regra (pandas e SQL) e o top-10 de um usuário, regra a regra.
13. **Extra declarado (fora da aula):** lift, só descritivo.
14. **Limitações:**
    - separação aleatória (o `timestamp` é a data da avaliação);
    - os grupos da P1 usaram todas as avaliações, inclusive as de teste;
    - um sorteio só;
    - cestas de tamanhos diferentes por grupo.
15. **Fora:** GSP. Regras de gênero, outros suportes e o limiar pela média do usuário entram como extras, se sobrar tempo.

## 7. Decisões pendentes do aluno

- **P2:** entra ou não, conforme a resposta do professor e o tempo.
- **Limiar 4,0:** a mesa da P2 recomenda manter, porque é o mesmo tratamento de `prop_positivas` e dá para conferir à mão.
- **Duplicatas com título diferente:** ficam declaradas.
- **Repositório:** precisa ser acessível ao professor se o notebook continuar citando `analises/`. Decidir o que fica público: `docs/` registra as mesas e o uso do Claude.
- **Recorte do IMDb:** enviar por fora ao colega de dupla.
