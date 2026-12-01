"""Gera o relatório curto em PDF a partir do notebook executado.

Uso: python scripts/gerar_relatorio.py execucoes/colab_final.ipynb relatorio/Relatorio_MovieLens25M.pdf

As figuras são tiradas das saídas do notebook (pelo cabeçalho da célula). Os números do texto são os das saídas;
`scripts/conferir_relatorio.py` confere se cada número do texto aparece no notebook.
"""
import base64
import io
import sys
from pathlib import Path

import nbformat
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, KeepTogether

REPRODUTIBILIDADE = ("O notebook roda inteiro no Google Colab gratuito, em cerca de 72 minutos, e baixa o MovieLens de "
                     "uma cópia no Hugging Face. Para repetir exatamente os números, precisa do recorte do IMDb usado "
                     "(identificado pelo MD5), enviado à parte; sem ele, baixa a versão do dia do IMDb, avisa na saída, e "
                     "alguns números mudam pouco. As amostras usam sementes fixas, e os 44 números de controle da execução "
                     "no Colab são iguais aos de uma execução num Mac com os dados oficiais do GroupLens.")
AUTORES = "Arben Hajrullah Silva Tafili e Arthur Alves Poustka"
TITULO = "MovieLens 25M: perfis de usuários (P1) e recomendação de filmes por padrões frequentes (P2)"

SECOES = [
    ("1. Pergunta e abordagem", [
        "O enunciado pede uma das duas perguntas. O trabalho responde às duas porque a P2 usa os perfis da P1 para "
        "perguntar se minerar dentro de cada perfil melhora a recomendação: P1, criação de perfis de usuários, e P2, "
        "recomendação de filmes por padrões frequentes. O MovieLens não tem atributo de classe; por isso P1 é um "
        "agrupamento (a instância é o usuário) e P2 é uma mineração de regras de associação (a transação é o usuário, e "
        "os itens são os filmes de que ele gostou). O notebook segue o processo KDD: seleção (seção 1), "
        "pré-processamento com ETL (2), transformação (3), mineração (4 e 5) e interpretação (6). As regras de decisão "
        "de P1 e P2 foram fixadas antes de executar; os desvios estão declarados no notebook.",
    ]),
    ("2. Dados e estatísticas descritivas", [
        "A base tem 25.000.095 avaliações, feitas de 1995 a 2019 por 162.541 usuários, para 62.423 filmes. A nota (0,5 a "
        "5,0) tem moda 4,0, média 3,5339, mediana 3,5 e desvio-padrão 1,0607, com assimetria negativa (−0,70); a média "
        "podada com p = 33% é 3,6320. O volume é muito assimétrico: por usuário, a mediana é de 71 avaliações e o máximo "
        "de 32.202; por filme, a mediana é 6 e o máximo 81.491. Só 0,26% das células da matriz usuário × filme têm nota. "
        "Essas formas levam o perfil a usar proporções por usuário, e não contagens.",
    ]),
    ("3. ETL e valores faltantes", [
        "Extração: as quatro tabelas do MovieLens, com esquema explícito, e o arquivo title.basics do IMDb como segunda "
        "fonte (recorte fixo, identificado pelo MD5). Transformação: a auditoria encontrou 0 nulos, 0 duplicatas e 0 notas "
        "inválidas nas avaliações (em links, faltam 107 códigos tmdbId, que não entram no perfil); 10 filmes cadastrados "
        "duas vezes foram fundidos por uma regra aplicada a todos os títulos repetidos; o IMAX, que é formato de "
        "exibição, saiu da lista de gêneros. Carga: os dados tratados (24.998.502 avaliações e 62.173 filmes) são "
        "gravados em Parquet e relidos com conferência de contagem, esquema e soma das notas (2.7); o perfil com o grupo "
        "da P1 é gravado do mesmo jeito e conferido pela contagem por grupo (4.7).",
    ]),
    ("4. Correlações e testes estatísticos", [
        "Pearson e Spearman ficam próximos (0,922 e 0,946 para nota média × fração de notas ≥ 4): as relações são quase "
        "lineares. Duas correlações acima de 0,8 tiram atributos do perfil: nota média × fração de notas ≥ 4 e Animation "
        "× Children (0,823). Entre filmes com pelo menos 50 avaliações, a década explica 6,7% da variação da média "
        "(η = 0,2589), mais que a parte linear do ano (Pearson −0,154; r² = 0,024). Com milhões de observações, quase todo "
        "valor-p sai próximo de zero; por isso a leitura se apoia no tamanho de efeito, e as decisões usam limiares "
        "fixados antes. As avaliações de um mesmo usuário não são independentes, o que torna otimistas os valores-p dos "
        "testes por avaliação.",
    ]),
    ("5. Transformação", [
        "O perfil por usuário reúne a nota média, o desvio-padrão da nota e as proporções de cada gênero (vetor base, 19 "
        "atributos depois do filtro de redundância com |r| ≥ 0,8). Com re-escala min-max (no z-score, gêneros raros "
        "chegam a 47,1 desvios-padrão), o PCA do vetor base dá 3, 4, 4, 6 e 7 componentes pelos critérios broken-stick, "
        "Kaiser-Guttman, ρ-score, 80% da variância e dimensão de correlação; a regra fixada usa a dimensão intrínseca. O "
        "vetor revisado usa proporções fracionárias (somam 1), junta Animation e Children e os gêneros raros, e acrescenta "
        "viés, atividade, popularidade, época e diversidade. A entrada de P1 é o PCA desse vetor sem os desvios relativos "
        "por gênero, que são em boa parte ruído de amostragem: D2 = 6,41 no vetor min-max, logo 7 componentes, com 80,34% "
        "da variância. A estatística de Hopkins é 0,681 na entrada de P1. No PCA do vetor base, é 0,678, contra 0,500 em "
        "dados uniformes e 0,588 numa nuvem normal com a mesma covariância: os usuários não são uniformes, mas o excesso "
        "sobre uma nuvem única é pequeno.",
    ]),
    ("6. P1: perfis de usuários", [
        "O k-médias foi rodado em todos os usuários para k de 2 a 12. A regra fixada antes escolhe o k de maior ganho de "
        "silhueta sobre 10 réplicas de uma nuvem normal com a mesma covariância, entre os k estáveis (ARI ≥ 0,80 entre "
        "partições de metades dos usuários) e com grupos de pelo menos 2%. Resultado: k = 6, silhueta 0,1668 (nuvem normal: "
        "0,1232), estabilidade 0,961 e BSS/TSS 0,4578; k = 4 tem ganho quase igual (0,0431 contra 0,0436), e quem decide "
        "é a regra. Num teste de Monte Carlo com 99 réplicas, a silhueta dos usuários supera todas as réplicas (média "
        "0,1220; p = 0,01); isso afasta uma nuvem única, mas não prova grupos naturais. A partição quase não muda sem os "
        "atípicos (ARI 0,985). O hierárquico com ligação simples e média só separa usuários isolados; a ligação completa "
        "divide o núcleo e concorda em parte com o k-médias (ARI 0,345); o DBSCAN acha um grupo só, com 2,6% de ruído. A "
        "conclusão: há perfis estáveis, com mais estrutura do que uma nuvem única, mas eles são regiões de um núcleo "
        "contínuo, com separação fraca.",
        "Os grupos também diferem em atributos que não entraram na formação: a fração de notas de meio ponto "
        "(ε² = 0,0608) e o ano da primeira avaliação (ε² = 0,0926), com mediana de 2015 no grupo de ação, aventura e ficção "
        "e de 2002 e 2003 nos de drama e de comédia; o ano da primeira avaliação, porém, acompanha em parte o ano médio "
        "dos filmes, que entrou na formação. Os filmes característicos de cada grupo (maior lift) ajudam a nomear os "
        "perfis, por exemplo os filmes da Marvel no grupo de ação, aventura e ficção. A dimensão intrínseca local de cada "
        "usuário (estimador de Levina-Bickel; média 7,42, mediana 7,07) quase não muda entre os grupos (ε² = 0,0005).",
        "O medoide de cada grupo, o usuário real com a menor distância média aos outros do grupo, fica perto do centroide "
        "do k-médias (0,032 a 0,053, contra 0,342 entre centroides) e tem o perfil do grupo. Projetando os usuários em "
        "duas dimensões, o PCA clássico preserva melhor as distâncias que o FastMap (Spearman 0,752 contra 0,654; 50,2% "
        "contra 39,1% da variância) e mantém a posição relativa dos medoides (Spearman 0,868 contra 0,425); com a "
        "distância euclidiana, os dois são projeções ortogonais, e o PCA é a de menor erro. Nas duas, a silhueta cai "
        "(0,092 e 0,029, contra 0,166): no plano, os grupos se sobrepõem ainda mais (4.5-c).",
    ]),
    ("7. P2: recomendação por padrões frequentes", [
        "O item é o filme, e a transação de cada usuário reúne os filmes a que ele deu nota ≥ 4,0, limiar que reúne metade "
        "das avaliações (49,81%) e coincide com o último corte do histograma equi-depth (1.5). São 12.452.054 avaliações "
        "positivas. Em cada usuário com 5 ou mais filmes positivos, 20% deles vão para o teste. O A-Priori segue a "
        "propriedade antimonotônica: com suporte mínimo de 2% das transações (s = 3.247), a poda deixa 718 filmes e reduz "
        "a autojunção de 922.940.711 para 238.792.822 linhas; há 8.850 pares e 16.365 trios frequentes. A autojunção em "
        "Spark SQL e a matriz esparsa dão os mesmos pares. O suporte de 2% foi fixado antes, a mesma régua nos sete "
        "escopos; com 1%, a população teria 1.320 filmes e 36.156 pares frequentes, e com 3%, 451 filmes e 3.311 pares (5.4-b). Minerando dentro de cada grupo da P1, 1.735 filmes são frequentes em pelo menos "
        "um grupo, contra 718 na população; em 92,0% dos pares frequentes da população, mais da metade do suporte vem do "
        "grupo dos muito ativos. As regras (confiança mínima 0,2, abaixo da regra fixada; seção 9) recomendam por voto "
        "ponderado pela confiança, com a popularidade como regra default. Acrescentar as regras de trios às de pares "
        "quase não muda a precisão (0,1621 contra 0,1620).",
    ]),
    ("8. Critérios de avaliação e medidas coletadas", [
        "P1 é avaliada contra conjuntos nulos (uma nuvem normal com a mesma covariância e pontos uniformes) e pela "
        "estabilidade entre metades dos usuários; P2, pela precisão@10 no mesmo usuário, comparando métodos com uma "
        "diferença mínima de 0,01 fixada antes. A Tabela 5 lista as medidas e os critérios.",
    ]),
    ("9. Interpretação e limitações", [
        "P1 encontra seis perfis interpretáveis, estáveis e acima de uma nuvem única, mas com separação fraca; um deles é de "
        "atividade, e os perfis diferem também na época de entrada do usuário. Em P2, nesta separação treino/teste, as "
        "regras mineradas dentro de cada perfil acertam mais e diversificam mais que as regras da população e que a "
        "popularidade; a exceção é o grupo 0 (notas variadas e baixas), em que as regras da população acertam um pouco "
        "mais (0,0924 contra 0,0896). Limitações: a nota é ordinal e foi tratada como numérica; o gênero vindo do IMDb tem "
        "margem de erro de cerca de 5% dos filmes preenchidos; k = 4, 5 e 6 quase empatam no critério; o hierárquico e o "
        "DBSCAN rodaram numa amostra de 5.000 usuários; em P2, a separação treino/teste é aleatória (o timestamp é a data "
        "da avaliação), os grupos da P1 usaram também as avaliações de teste, o que pode favorecer os métodos por grupo, "
        "há um sorteio só, e nenhuma confiança mínima da lista cumpriu a regra dos 90% de vagas preenchidas (ficou o "
        "menor valor, 0,2).",
    ]),
    ("10. Reprodutibilidade", [
        REPRODUTIBILIDADE,
    ]),
]

TABELA_TESTES = [
    ["Teste", "Resultado", "Leitura"],
    ["Pearson, nota média × fração de notas ≥ 4", "r = 0,922 (IC 95% 0,922 a 0,923)", "redundância: um dos dois sai"],
    ["Pearson, Action × Drama (por usuário)", "r = −0,518", "proporções que competem (em parte, por serem proporções)"],
    ["ANOVA e Kruskal-Wallis, década × média do filme", "F = 104,9; H = 923,4; η² = 0,067", "diferença real; efeito médio, no limite inferior"],
    ["Qui-quadrado, gênero × grupo de nota (20 testes)", "V de Cramér ≤ 0,119", "associações fracas"],
    ["Aderência da amostra de notas (2.4)", "χ² = 9,03; gl = 9; p = 0,434", "amostra representativa"],
    ["Monte Carlo, silhueta da P1 × nuvem normal", "p = 0,01 (99 réplicas)", "mais estrutura que uma nuvem única"],
    ["Wilcoxon e bootstrap, P2: regras do grupo × da população", "+0,01873 (IC 0,01833 a 0,01913)", "o grupo da P1 ajuda (ver limitações)"],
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
    ["P1", "silhueta no k* contra a maior réplica normal", "estrutura além de uma nuvem única", "silhueta acima de todas as réplicas"],
    ["P1", "medoide; Spearman, stress e variância das projeções FastMap e PCA", "representante real de cada grupo; fidelidade da visão em 2D", "descritivo"],
    ["P1", "WSS, BSS/TSS; Rand, Jaccard e ARI", "coesão, separação e concordância entre métodos", "descritivo"],
    ["P1", "Monte Carlo (99 réplicas); Kruskal-Wallis e ε²", "significância da estrutura; validação com atributos externos", "complementares, lidos pelo p e pelo ε²"],
    ["P2", "suporte; confiança; lift", "filmes e regras frequentes", "suporte ≥ 2%; confiança pela regra dos 90% de vagas"],
    ["P2", "precisão@10, revocação@10, taxa de acerto, cobertura", "qualidade e diversidade do top-10", "precisão@10 é a medida principal"],
    ["P2", "bootstrap (1.000), Wilcoxon pareado, Holm", "comparar os métodos nos mesmos usuários", "melhor se o IC exclui 0 e a diferença é ≥ 0,01"],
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


def tabela(linhas, larguras, estilo):
    dados = [[Paragraph(str(v), estilo) for v in linha] for linha in linhas]
    t = Table(dados, colWidths=[w * cm for w in larguras], repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef4")),
                           ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#9aa7b4")),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
    return t


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    nb = nbformat.read(sys.argv[1], as_version=4)
    destino = Path(sys.argv[2])
    destino.parent.mkdir(parents=True, exist_ok=True)
    base = getSampleStyleSheet()
    corpo = ParagraphStyle("corpo", parent=base["Normal"], fontName="Helvetica", fontSize=9.4, leading=12.2,
                           alignment=TA_JUSTIFY, spaceAfter=4)
    titulo2 = ParagraphStyle("t2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=11, spaceBefore=6,
                             spaceAfter=3)
    celula = ParagraphStyle("cel", parent=corpo, fontSize=8, leading=9.6, alignment=0, spaceAfter=0)
    legenda = ParagraphStyle("leg", parent=corpo, fontSize=8, leading=10, alignment=0, textColor=colors.HexColor("#444444"))
    hist = []
    hist.append(Paragraph(TITULO, ParagraphStyle("t1", parent=base["Title"], fontSize=14, leading=17, spaceAfter=4)))
    hist.append(Paragraph(f"{AUTORES}<br/>Mineração de Dados (TIC10027), Instituto de Computação, UFF. Notebook entregue "
                          "no Google Classroom.", ParagraphStyle("aut", parent=corpo, alignment=1, fontSize=9.5)))
    hist.append(Spacer(1, 4))
    largura = 17.4
    for titulo, paragrafos in SECOES:
        bloco = [Paragraph(titulo, titulo2)] + [Paragraph(p, corpo) for p in paragrafos]
        if titulo.startswith("3."):
            bloco += [tabela(TABELA_FALTANTES, [5.0, 4.6, 7.8], celula),
                      Paragraph("Tabela 1. Valores faltantes e tratamento (seção 2.7 do notebook).", legenda)]
        if titulo.startswith("4."):
            bloco += [tabela(TABELA_TESTES, [6.6, 5.6, 5.2], celula),
                      Paragraph("Tabela 2. Correlações e testes (seções 1.8-d, 2.4, 4.2-c e 5.7).", legenda)]
        if titulo.startswith("6."):
            bloco += [figura(nb, "# [4.2]", 10.0, recorte=(0.339, 0, 0.67, 1)),
                      Paragraph("Figura 1. Escolha de k: silhueta dos usuários contra as linhas de base (nuvem normal e "
                                "pontos uniformes; faixa até o máximo das 10 réplicas), por k (seção 4.2).", legenda),
                      tabela(TABELA_PERFIS, [1.3, 1.8, 7.3, 2.2, 3.4], celula),
                      Paragraph("Tabela 3. Os seis perfis da P1 (seção 4.5).", legenda),
                      figura(nb, "# [4.5]", 15.0, recorte=(0, 0, 0.645, 1)),
                      Paragraph("Figura 2. Perfil de cada grupo: média do grupo menos a média geral, em desvios-padrão de "
                                "cada atributo (seção 4.5).", legenda),
                      figura(nb, "# [4.5-c]", 16.0),
                      Paragraph("Figura 3. Os 5.000 usuários da amostra fixa projetados em duas dimensões pelo FastMap "
                                "(pivôs A e B de cada eixo marcados) e pelo PCA clássico; estrelas: medoides de cada grupo; "
                                "X: centroides do k-médias (seção 4.5-c).", legenda)]
        if titulo.startswith("7."):
            bloco += [tabela(TABELA_P2, [6.2, 2.6, 2.8, 2.8, 3.0], celula),
                      Paragraph("Tabela 4. Avaliação da recomendação top-10 em 160.776 usuários (seção 5.6). Regras do grupo "
                                "× regras da população: +0,01873 de precisão@10 (IC 95% de 0,01833 a 0,01913); × popularidade "
                                "do grupo: +0,0396 (0,03926 a 0,03994); Wilcoxon com Holm, p ≈ 0 nas duas (seção 5.7). Os grupos da P1 foram "
                                "calculados também com as avaliações de teste, o que pode favorecer B e D (seção 9). No grupo 0, C "
                                "supera D (0,0924 contra 0,0896).", legenda),
                      figura(nb, "# [5.7]", 15.5),
                      Paragraph("Figura 4. Precisão@10 por método e por grupo da P1 (seção 5.7).", legenda)]
        if titulo.startswith("8."):
            bloco += [tabela(TABELA_CRITERIOS, [1.2, 5.4, 5.2, 5.6], celula),
                      Paragraph("Tabela 5. Critérios de avaliação e medidas coletadas (seções 0, 4.1, 4.5-c, 5.1 e 5.6).", legenda)]
        hist.append(KeepTogether(bloco[:2]) if len(bloco) > 2 else KeepTogether(bloco))
        hist.extend(bloco[2:] if len(bloco) > 2 else [])
    doc = SimpleDocTemplate(str(destino), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.5 * cm,
                            bottomMargin=1.5 * cm, title=TITULO, author=AUTORES)
    doc.build(hist, onLaterPages=lambda c, d: (c.setFont("Helvetica", 7.5),
                                               c.drawRightString(A4[0] - 1.8 * cm, 1 * cm, f"{d.page}")))
    print(f"Relatório gravado em {destino}")


if __name__ == "__main__":
    main()
