# Revisão final pelas sete mesas (30/11/2026)

Objeto: o notebook executado no Colab em 30/11/2026 (`notebook/MovieLens25M_KDD.ipynb`), as fontes, o relatório em PDF, o roteiro, a nota da consultoria, o README e os scripts. Cada mesa teve sete pontos de vista (estatística, KDD conforme os slides, engenharia de dados, recomendação e domínio, avaliador exigente, texto em português, ceticismo) e só leu, sem alterar arquivos.

| Mesa | Escopo | Conferido |
|---|---|---|
| A | célula 0 e seção 1 | ~200 resultados, 14 figuras, 15 valores recalculados nos dados brutos |
| B | seção 2 (ETL) | ~270 números, 4 figuras, arquivos de `analises/`, recontas nos dados |
| C | seção 3 | ~540 números, 12 figuras, fórmulas testadas em dados sintéticos |
| D | seção 4 (P1) | ~300 números, 8 figuras, funções testadas em dados sintéticos |
| E | seções 5 e 6 | ~200 números, teste de força bruta da P2 refeito (zero diferenças) |
| F | relatório, roteiro, nota, README | ~290 números, com o contexto conferido à mão |
| G | scripts, testes, reprodutibilidade, repositório | testes, controles Mac × Colab (44 de 44), histórico do git |

**Conclusão comum:** nenhum erro de cálculo. As funções conferem, os números citados batem com as saídas e os 44 controles são iguais entre Mac e Colab. Os apontamentos são de afirmação (texto que diz mais ou diferente do que a saída mostra), de coerência entre seções e de definição em dois pontos da seção 1.

## 1. Exigem nova execução (código)

| # | Mesa | Ponto | Votos |
|---|---|---|---|
| X1 | A | Média podada: o código corta 33% em cada cauda; o slide define p e elimina p/2 em cada extremidade (com p = 33%: 3,6320, 16.750.065 notas mantidas) | 5/7 |
| X2 | A | V-Optimal: o código minimiza a variância dos valores (quebras naturais); a definição usa a variância das frequências. O ótimo correto é 0,5–2,5 / 3,0–4,0 / 4,5–5,0 (17,89%, 58,86%, 23,25%), e a frase "a fronteira coincide com o limiar 4,0" passa para a equi-depth | 5/7 |
| X3 | D | Rótulo impresso "Grupos naturais: sim" contradiz o texto; trocar por "silhueta acima de todas as réplicas da nuvem normal" | 5/7 |
| X4 | D | Rótulo "D2 de todos os usuários na entrada principal: 6.41" está errado (6,41 é do min-max de 19 atributos) | 7/7 |
| X5 | A | Opcional: Pearson ano × média na mesma população do η (−0,15) na 1.8-c | 6/7 |
| X6 | A, G | Aviso do Hugging Face na 1.1-a (vem do logging, não do warnings) | 5/7 |
| X7 | B, G | Aviso quando o recorte do IMDb falta ou tem outro MD5; carga gravando `imdbId`, `genres_movielens`, `ano_titulo` e o mapa de fusão como inteiro | 4/7 |
| X8 | A, C, D | Figuras com formato inglês ("5,000", "0.166") e outros detalhes de rótulo | 3–4/7 |
| X9 | G | `multivariate_normal(method="cholesky")` e ordenação estável dos votos (diferenças entre ambientes) | 3/7 |

## 2. Só texto (sem nova execução)

### Erros de afirmação ou de número
- **A:** 1.8-c atribui o Pearson ≈ 0 à não linearidade, mas compara populações diferentes; "cerca de 2 horas" (mediana 1,2 h); maior covariância fora da diagonal é média × DP (−0,0031); Western 1,93%; DP 268,05; participações sobre a expansão somam 100%; "alguns com avaliações"; promessa velha sobre as tags.
- **B:** 3 dos 90 títulos repetidos são o mesmo filme (uma cópia sem `tmdbId`); 2.2, 2.5 e 2.7 se contradizem sobre os pares não avaliados (no slide: "ignorar"); "6 a 15 pontos acima do chute" só vale para 1/√N; "um ou dois usuários não diz nada"; o efeito do ano na 2.7 (os 2 filmes avaliados sem ano saem na 2.2-d).
- **C:** Hopkins mais alto é o do revisado sem desvios em min-max (0,762); sete espaços na 3.9, não seis; 3.10 promete broken-stick em P1 e manda tirar os atípicos do vetor base; 3.4 diz que a entrada é escolhida em P1; "21% dos filmes" é o Jaccard de Animation × Children.
- **D:** D2 de 6,41 vem de outro espaço (na entrada, 4,98); a rejeição da nuvem normal em todos os k só tem p = 1/11 fora do k\*; "p de no máximo 1/11" (é no mínimo); a figura CP1 × CP2 não separa os grupos 0, 1 e 2.
- **E:** consequência da 5.7 sem a ressalva do vazamento; "empates exatos são raros" sem saída; seção 6 confunde filmes frequentes com recomendados; "qualquer diferença tem p ≈ 0".
- **F (relatório e roteiro):** resposta do roteiro diz que o critério de "não pesa" foi escrito antes (foi depois); critérios do PCA ligados ao vetor errado; Hopkins de outro espaço e leitura mais forte que a do notebook; 83% do kNN não é a conferência dos preenchidos; η² 0,067 "pequeno" contra "médio" na régua da 4.5-b; "0 nulos" (há 107 `tmdbId` nulos em links); roteiro manda mostrar células erradas.
- **G:** o notebook não diz como rodá-lo (recorte, RAM, tempo); `numeros_controle.py` conta "—" = "—" como igual; `montar_notebook.py` não avisa célula sem saída como o README diz; `requirements.txt` com versões diferentes das do Colab e sem `reportlab`; `.gitignore` não cobre `carga/`; README desatualizado.

### Riscos e melhorias de texto (resumo)
- Justificar o suporte de 2% (E, F) e dizer no relatório por que o trabalho responde às duas perguntas (F).
- Declarar que os complementos da P1 (D11) foram definidos depois do k\*, antes de rodá-los (D).
- Empate k = 4, 5 e 6 na quarta casa, abaixo do erro das réplicas (D).
- Leitura do meio ponto: parte é época de entrada (D); lift do grupo 4 mistura atividade e gosto (D).
- Definir precisão@10, revocação@10 e taxa de acerto na 5.1 (E); lift < 1 é associação negativa (E); limitações da 5.8 alinhadas ("pode favorecer"; tamanhos das cestas) (E).
- Tabela de faltantes da 2.7 com o efeito medido em cada linha (B); 2.4 com todas as amostras (B); 2.1 e 2.3 sem leitura (B).
- 3.10: dizer que até 3.7 os números são do vetor base (C); Kaiser-Guttman "em escala" (C); consequência da 3.9 sem usos que a P1 não faz (C).
- Relatório: ressalva do vazamento junto da Tabela 4; correlações mais completas na seção 4; figuras maiores; reprodutibilidade com o recorte e o espelho (F).
- Ortografia e uniformidade: "centroide", "valor-p", títulos de filmes em uma língua, níveis de título na seção 6.

## 3. Decisões do aluno

1. Nova execução para X1 a X4 (e os opcionais X5 a X9), ou só texto.
2. Justificativa do suporte de 2%.
3. Os 3 títulos repetidos sem `tmdbId`: declarar no texto ou ampliar a regra de fusão (muda os dados e todos os números).

## 4. O que foi decidido e feito

- O aluno escolheu corrigir o código e rodar de novo (X1 a X4, X5, X6, X7 e X8; X9 ficou de fora, porque mudaria as réplicas nulas da P1, que decidem o k\* por uma diferença de 0,0005).
- Suporte de 2%: o aluno pediu a sensibilidade com 1% e 3% (contagem de filmes e pares, nova célula 5.4-b), sem mudar a P2.
- Títulos repetidos: o aluno quis juntar os que são o mesmo filme. Uma mesa própria votou 6 a 1 pela regra ampliada com salvaguarda (D12 em `docs/decisoes.md`).
- As correções de texto das sete mesas foram aplicadas, menos as de 2 votos ou menos que pediriam nova medição.

Os scripts de conferência das mesas ficaram na pasta temporária da sessão; os apontamentos estão resumidos acima.
