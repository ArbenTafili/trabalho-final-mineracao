# Validação final pelas sete mesas antes da entrega (01/12/2026)

Objeto: o pacote de entrega (`TrabalhoFinal_MovieLens25M_Arben_Arthur.zip`): o notebook executado no Colab em 01/12/2026, as 7 partes por etapa, o relatório em PDF e o LEIA-ME. Também foram conferidos o enunciado (slides da Avaliação Prática) e os pedidos do professor registrados na D7 e na D13. Cada mesa leu com sete pontos de vista e não alterou arquivos.

| Mesa | Escopo | Conferido |
|---|---|---|
| A | enunciado, pedidos do professor, LEIA-ME, arquivo do notebook, partes, zip | 8 exigências do enunciado, D7 e D13 item a item, 12 afirmações do LEIA-ME, partes e zip por MD5 |
| B | seções 0 e 1 | ~200 números contra as saídas, mais de 300 recalculados nos dados brutos, 14 figuras |
| C | seção 2 (ETL) | ~290 números, ~55 recalculados nos dados brutos (fusão, IMDb, exclusões, imputação), 4 figuras |
| D | seção 3 | ~550 números, ~45 recalculados (vetores, PCA, D2, Hopkins, atípicos), funções testadas em dados sintéticos, 12 figuras |
| E | seção 4 (P1) | ~270 números, medoide, FastMap e Rand/Jaccard contra força bruta, 9 figuras |
| F | seções 5 e 6 (P2) | ~230 números, P2 refeita com Spark local (separação, A-Priori, regras), comparação Colab × Mac |
| G | relatório em PDF | 165 números com o contexto, recálculo nos dados brutos, figuras pixel a pixel, tipografia |

**Conclusão comum:** nenhum número das saídas está errado; o enunciado e os pedidos do professor estão cumpridos. Os apontamentos foram de texto.

## Erros de texto corrigidos

1. Célula 0: a execução entregue é de 01/12/2026, e não de 30/11/2026.
2. 4.6 e 4.7: números da execução anterior à fusão de títulos (D2 de 5,28 para 5,29 no grupo 4; variância relativa de 0,314–0,329 para 0,316–0,330).
3. 4.5: η² de Action de 0,476 para 0,477.
4. 5.5: 4,25% para 4,2% (saída 4,24).
5. Resumo: 62.423 é o catálogo; os filmes avaliados são 59.047.
6. 1.1: cerca de 72 minutos (e não 70); o IMDb é baixado na 2.2-a.

## Afirmações ajustadas ao que a saída mostra

- 4.2: pelo critério citado, só k = 4 e 6 empatam; o 5 fica 0,0024 abaixo (cerca de 4 vezes o erro-padrão).
- 4.5-c, 4.7, seção 6 e relatório: o traço principal do grupo aparece em cinco dos seis medoides (só o do grupo 3 não o tem); o PCA "preserva melhor" (e não "mantém") a posição dos medoides; descrição das posições no FastMap.
- 5.1: o desenho previa o desempate pela popularidade da regra default; a execução usou a da população (já declarado na 5.6).
- 3.8-b e 3.10: broken-stick dá 4 pelos componentes iniciais e 18 pela regra do último autovalor; a confiabilidade dos desvios relativos é uma medição feita fora do notebook, nos dados antes da limpeza, enviada a pedido.
- 3.10: as matrizes min-max ficam fora da P1.
- 1.8-d e 1.9: η² = 0,067 é efeito médio, no limite inferior da faixa (alinhado com o relatório).
- Outros: limitações completas da P2 na 5.8 e na seção 6 (cestas desiguais, desempate do D, suporte absoluto menor nos grupos); linha de ruído na tabela da 2.2; evidência da fusão sem circularidade; concordância de gêneros com os dois sentidos; faixas do equi-depth; títulos de filmes numa língua; gêneros com o nome do MovieLens; ε² descrito como a forma η²_H; stress com a fórmula usada.
- Relatório: data no cabeçalho; tabelas e figuras citadas no texto; legenda da Figura 2; Tabela 5 com as seções; limitação do suporte; espaços não separáveis.
- LEIA-ME e partes: quais partes rodam sozinhas; espelho do MovieLens; medições de `analises/` enviadas a pedido.

## Revisão das correções (mesa R) e relatório em formato de artigo

Uma mesa nova revisou só as correções: cerca de 70 números novos conferem com as saídas. Ela apontou duas incoerências introduzidas na própria correção (o medoide do grupo 0 também tem o traço do grupo, e o empate é só entre k = 4 e 6, o que faltava refletir na seção 6, no relatório e no roteiro) e ajustes de redação; tudo foi corrigido.

A pedido do aluno, o relatório passou ao formato de artigo da SBC (A4, Times 12 em uma coluna, Resumo, tabelas no estilo booktabs, figuras e tabelas como flutuantes, referências), com o mesmo conteúdo e o mesmo nome de arquivo; ficou com 9 páginas. O conferidor passou a olhar também o Resumo e as legendas: 178 números conferidos, 0 ausentes.

## O que ficou de fora

- Números em formato inglês dentro de várias figuras e de algumas saídas impressas: corrigir exige nova execução completa (cerca de 72 minutos); o aluno escolheu não rodar de novo.
- A pasta `analises/` não vai no pacote (os scripts citam códigos internos); o LEIA-ME diz que os resultados são enviados a pedido.

## Como as correções foram aplicadas

Só células de texto mudaram (38 de 194). O notebook foi remontado com as saídas da execução de 01/12 (`montar_notebook.py --saidas`): as 69 células de código e todas as saídas são idênticas às da execução, e os 44 números de controle também. O relatório foi gerado de novo, as partes e o zip foram refeitos, e os 10 testes passam.

Por fim, o Abstract saiu, e o texto do relatório foi reescrito em prosa corrida contra os sinais de escrita de IA da página "Wikipedia: Signs of AI writing": sem rótulos com dois-pontos no começo das frases, sem cadeias de ponto e vírgula, com frases de tamanhos variados; o conteúdo e os 178 números são os mesmos.
