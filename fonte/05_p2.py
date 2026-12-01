# %% [markdown]
# ## 5. Mineração: P2, recomendação de filmes por padrões frequentes
#
# P2 recomenda filmes a partir de padrões frequentes: se muitos usuários que gostaram de X também gostaram de Y, a regra X → Y sugere Y a quem gostou de X e ainda não viu Y. A P2 usa a P1: as regras são mineradas na população inteira e também dentro de cada um dos 6 grupos, e a avaliação mostra se as regras de cada grupo recomendam melhor que as da população.
#
# ### 5.1 Desenho do experimento
#
# Os parâmetros e as regras de decisão foram fixados antes de medir qualquer acerto.
#
# | Item | Escolha |
# |---|---|
# | Item e transação | item = filme; transação = usuário; o usuário "gostou" do filme se deu nota ≥ 4,0 (o mesmo limiar de `prop_positivas`). Relação `Baskets(userId, movieId)` |
# | Separação para avaliar | em cada usuário com 5 ou mais filmes de que gostou, 20% deles (arredondado) são sorteados pelo hash de `userId` e `movieId` (semente 42) e vão para o teste; o restante é o treino. Mineração, confiança e popularidade usam só o treino |
# | Algoritmo | A-Priori com a propriedade antimonotônica: `Baskets1` guarda só os filmes com suporte ≥ s; os pares vêm da autojunção de `Baskets1` (`b1.item < b2.item`, `GROUP BY`, `HAVING COUNT(*) >= s`); os trios só de candidatos cujos três pares são frequentes (itemsets de até 3 filmes) |
# | Contagem | por matriz esparsa usuário × filme (XᵀX conta os pares como o `GROUP BY`); a autojunção em Spark SQL nos pares da população tem de dar o mesmo resultado |
# | Suporte mínimo | s = 2% das transações de treino, na população e em cada grupo da P1: a mesma régua relativa nos sete escopos, fixada antes de rodar, sem comparar outros valores; a sensibilidade a 1% e 3% é mostrada depois (5.4-b), sem mudar a P2 |
# | Regras | X → y, com X de 1 ou 2 filmes; suporte = fração das transações com X e y; confiança = suporte(X ∪ {y}) / suporte(X). Confiança mínima: o maior valor de {0,5; 0,4; 0,3; 0,2} com que as regras de pares preenchem pelo menos 90% das vagas do top-10 em todos os métodos de regras, medido no treino |
# | Recomendação | classificação por regras: disparam as regras com X contido nos filmes de que o usuário gostou no treino; cada filme não visto recebe a soma das confianças (voto ponderado); os 10 de maior voto são recomendados; as vagas sem voto vão para a regra default (os filmes mais populares no treino, da população ou do grupo); empates de voto vão para a mesma ordem de popularidade da regra default (da população ou do grupo) e, por fim, para o `movieId` (na execução, os empates do método D usaram a popularidade na população; ver 5.6) |
# | Métodos | A, popularidade na população; B, popularidade no grupo da P1; C, regras da população; D, regras do grupo. Principal: regras de pares; variante: pares e trios, só na população (no grupo 4, os 1.060.116 trios frequentes tornariam a variante pesada demais; restrição definida depois da contagem dos trios da 5.4) |
# | Medidas | por usuário, com acerto = filme recomendado que está no teste do usuário: precisão@10 = acertos / 10 (principal), revocação@10 = acertos / filmes do usuário no teste e taxa de acerto (pelo menos um acerto entre os 10); por método: cobertura (filmes distintos recomendados), vagas preenchidas por regras e fração das recomendações entre os 20 filmes mais populares |
# | Comparações | D × C (os grupos da P1 ajudam?) e D × B (as regras superam a popularidade do grupo?), pareadas por usuário: IC de 95% por bootstrap (1.000 reamostragens) da diferença média de precisão@10, Wilcoxon pareado e correção de Holm |
# | Decisão | "melhor" se o IC exclui 0 e a diferença é de pelo menos 0,01 (um acerto a mais a cada 10 usuários); "empate prático" se o IC fica dentro de ±0,01; senão, "inconclusivo" |
#
# O lift (confiança dividida pelo suporte do consequente) é mostrado como medida extra, fora do ranking. Ficam fora os padrões sequenciais: o `timestamp` é a data da avaliação, e metade dos usuários avaliou tudo em poucas horas (1.6-b).

# %% [markdown]
# ### 5.2 Transações e separação treino/teste

# %%
# [5.2] Transações (filmes de que o usuário gostou) e separação treino/teste
import itertools
from math import ceil
from scipy import sparse
LIMIAR_POSITIVA, FRACAO_TESTE, MIN_POSITIVAS_AVALIACAO = 4.0, 0.2, 5
SUPORTE_P2, N_TOP, CONFIANCAS = 0.02, 10, [0.5, 0.4, 0.3, 0.2]

janela_usuario = Window.partitionBy("userId")
positivas_sp = (ratings_clean.filter(F.col("rating") >= LIMIAR_POSITIVA).select("userId", "movieId")
    .withColumn("ordem", F.row_number().over(janela_usuario.orderBy(F.xxhash64("userId", "movieId", F.lit(42)), "movieId")))
    .withColumn("n_positivas", F.count("*").over(janela_usuario))
    .withColumn("n_teste", F.when(F.col("n_positivas") >= MIN_POSITIVAS_AVALIACAO,
                                  F.floor(FRACAO_TESTE * F.col("n_positivas") + 0.5)).otherwise(0))
    .withColumn("teste", F.col("ordem") <= F.col("n_teste"))
    .cache())
positivas_sp.filter(~F.col("teste")).select(F.col("userId").alias("basket"), F.col("movieId").alias("item")) \
    .createOrReplaceTempView("baskets")


def coletar_inteiros(df):
    """Traz colunas inteiras para o pandas uma partição por vez, sem a lista de Row do toPandas (economiza memória)."""
    n, colunas = df.count(), df.columns
    valores = np.fromiter(itertools.chain.from_iterable(df.toLocalIterator()), dtype=np.int64, count=n * len(colunas))
    return pd.DataFrame(valores.reshape(n, len(colunas)), columns=colunas)


positivas_p2 = coletar_inteiros(positivas_sp.select("userId", "movieId", F.col("teste").cast("int").alias("teste")))
positivas_p2["teste"] = positivas_p2["teste"].astype(bool)
indice_usuario = pd.Series(np.arange(len(perfil_rev_pd)), index=perfil_rev_pd["userId"].to_numpy())
positivas_p2["u"] = indice_usuario.reindex(positivas_p2["userId"].to_numpy()).to_numpy()
assert positivas_p2["u"].notna().all()
positivas_p2["u"] = positivas_p2["u"].astype(np.int64)
treino_p2, teste_p2 = positivas_p2[~positivas_p2["teste"]], positivas_p2[positivas_p2["teste"]]
avaliados = np.unique(teste_p2["u"].to_numpy())
tam_teste = teste_p2.groupby("u").size()
print(f"Avaliações positivas (nota ≥ {LIMIAR_POSITIVA}): {len(positivas_p2):,} de {ratings_clean.count():,}; "
      f"usuários com alguma: {positivas_p2['u'].nunique():,} de {len(perfil_rev_pd):,}")
print(f"Treino: {len(treino_p2):,} positivas em {treino_p2['u'].nunique():,} transações; "
      f"teste: {len(teste_p2):,} positivas de {len(avaliados):,} usuários avaliados (os que têm {MIN_POSITIVAS_AVALIACAO} ou mais)")
print(f"Positivas de teste por usuário avaliado: P10 {tam_teste.quantile(.1):.0f}; mediana {tam_teste.median():.0f}; "
      f"P90 {tam_teste.quantile(.9):.0f}; com menos de {N_TOP}: {100 * (tam_teste < N_TOP).mean():.1f}%")
u0 = int(avaliados[0])
n0 = int((positivas_p2["u"] == u0).sum())
print(f"Conferência: o usuário {int(perfil_rev_pd['userId'].iloc[u0])} gostou de {n0} filmes; "
      f"round(0,2 × {n0}) = {int(np.floor(FRACAO_TESTE * n0 + 0.5))} vão para o teste: "
      f"{int(teste_p2['u'].eq(u0).sum())} no teste e {int(treino_p2['u'].eq(u0).sum())} no treino")
del positivas_p2  # treino_p2 e teste_p2 são cópias

# %% [markdown]
# **Leitura dos resultados.**
#
# - 12.452.054 das 24.998.502 avaliações são positivas (nota ≥ 4,0). Elas vêm de 162.342 usuários; só 199 não deram nenhuma nota 4 ou mais.
# - O treino tem 9.962.825 positivas em 162.342 transações. O teste tem 2.489.229 positivas de 160.776 usuários avaliados; os 1.566 usuários com menos de 5 positivas entram só na mineração.
# - O teste é pequeno para muitos usuários: mediana de 8 filmes, e 55,3% têm menos de 10. Como isso limita a precisão@10 que cada um pode atingir, as comparações são feitas no mesmo usuário.
# - Na conferência, o usuário 1 gostou de 39 filmes: 8 vão para o teste e 31 ficam no treino.

# %% [markdown]
# ### 5.3 A-Priori na população: poda, pares e trios
#
# O suporte de um conjunto de filmes é o número de transações (usuários) que gostaram de todos eles. A propriedade antimonotônica diz que um conjunto só pode ser frequente se todos os seus subconjuntos forem: por isso, primeiro saem os filmes com suporte abaixo de s (`Baskets1`), depois os pares são contados só entre os filmes que ficaram, e os trios só entre pares frequentes. A célula imprime o tamanho do problema antes e depois de cada poda, conta os pares de dois jeitos (autojunção em Spark SQL, como uma consulta, e produto da matriz esparsa) e confere a contagem de um par à mão. Dividido pelo número de transações, o suporte vira a fração usada nas regras (5.5).

# %%
# [5.3] A-Priori na população: Baskets1, pares (SQL e matriz) e trios; conferência de um par à mão
def minerar(usuarios, filmes, fracao=SUPORTE_P2):
    """A-Priori até 3 filmes sobre as positivas de treino (índice do usuário, movieId)."""
    transacoes = np.unique(usuarios)
    n_trans = len(transacoes)
    s = int(ceil(fracao * n_trans))
    ids, contagem = np.unique(filmes, return_counts=True)
    itens = ids[contagem >= s]  # Baskets1: poda pela propriedade antimonotônica
    tamanho_cesta = np.bincount(np.searchsorted(transacoes, usuarios))
    dentro = np.isin(filmes, itens)
    tamanho_cesta1 = np.bincount(np.searchsorted(transacoes, usuarios[dentro]), minlength=n_trans)
    X = sparse.csr_matrix((np.ones(dentro.sum(), dtype=np.float32),
                           (np.searchsorted(transacoes, usuarios[dentro]), np.searchsorted(itens, filmes[dentro]))),
                          shape=(n_trans, len(itens)))
    sup1 = np.asarray(X.sum(axis=0)).ravel().astype(np.int64)
    C = (X.T @ X).toarray().astype(np.int64)
    np.fill_diagonal(C, 0)
    ia, ib = np.nonzero(np.triu(C, 1) >= s)
    frequente = np.zeros(C.shape, dtype=bool)
    frequente[ia, ib] = frequente[ib, ia] = True
    Xc, trios, candidatos_trios = X.tocsc(), [], 0
    for a in range(len(itens)):
        viz = np.flatnonzero(frequente[a])
        viz = viz[viz > a]
        if len(viz) < 2:
            continue
        bb, cc = np.nonzero(np.triu(frequente[np.ix_(viz, viz)], 1))  # candidatos: os três pares são frequentes
        if not len(bb):
            continue
        candidatos_trios += len(bb)
        Y = X[Xc[:, a].indices][:, viz]
        cont3 = (Y.T @ Y).toarray()[bb, cc].astype(np.int64)
        ok = cont3 >= s
        trios.extend(zip(np.full(ok.sum(), a), viz[bb[ok]], viz[cc[ok]], cont3[ok]))
    return dict(transacoes=transacoes, n_trans=n_trans, s=s, itens=itens, sup1=sup1, C=C, X=X, pares=(ia, ib),
                trios=np.array(trios, dtype=np.int64).reshape(-1, 4), candidatos_trios=candidatos_trios,
                itens_antes=len(ids), cesta_media=float(tamanho_cesta.mean()),
                juncao_antes=int((tamanho_cesta * (tamanho_cesta - 1) // 2).sum()),
                juncao_depois=int((tamanho_cesta1 * (tamanho_cesta1 - 1) // 2).sum()))


def resumo_mineracao(nome, r):
    m = len(r["itens"])
    return (nome, r["n_trans"], r["s"], r["cesta_media"], r["itens_antes"], m, r["juncao_antes"], r["juncao_depois"],
            m * (m - 1) // 2, len(r["pares"][0]), r["candidatos_trios"], len(r["trios"]))


COLUNAS_MINERACAO = ["escopo", "transações", "s (2%)", "cesta média", "filmes antes da poda", "filmes em Baskets1",
                     "linhas da autojunção antes da poda", "linhas depois da poda", "pares candidatos", "pares frequentes",
                     "trios candidatos", "trios frequentes"]
mineracao_global = minerar(treino_p2["u"].to_numpy(), treino_p2["movieId"].to_numpy())
print(pd.DataFrame([resumo_mineracao("população", mineracao_global)], columns=COLUNAS_MINERACAO).round(2).T.to_string(header=False))

s_global = mineracao_global["s"]
spark.sql(f"""CREATE OR REPLACE TEMP VIEW baskets1 AS
              SELECT b.basket, b.item FROM baskets b
              JOIN (SELECT item FROM baskets GROUP BY item HAVING COUNT(*) >= {s_global}) f ON b.item = f.item""")
pares_sql = spark.sql(f"""SELECT b1.item AS i1, b2.item AS i2, COUNT(*) AS suporte
                          FROM baskets1 b1 JOIN baskets1 b2 ON b1.basket = b2.basket AND b1.item < b2.item
                          GROUP BY b1.item, b2.item HAVING COUNT(*) >= {s_global}""").toPandas()
ia, ib = mineracao_global["pares"]
pares_matriz = pd.DataFrame({"i1": mineracao_global["itens"][ia], "i2": mineracao_global["itens"][ib],
                             "suporte": mineracao_global["C"][ia, ib]})
comparacao_sql = pares_sql.merge(pares_matriz, on=["i1", "i2"], how="outer", suffixes=("_sql", "_matriz"))
assert len(pares_sql) == len(pares_matriz) and (comparacao_sql["suporte_sql"] == comparacao_sql["suporte_matriz"]).all()
print(f"\nAutojunção em Spark SQL sobre Baskets1: {len(pares_sql):,} pares frequentes, os mesmos da matriz, com os mesmos suportes")

titulos_p2 = movies_clean.select("movieId", "title").toPandas().set_index("movieId")["title"]
k_max = int(np.argmax(mineracao_global["C"][ia, ib]))
fa, fb = int(mineracao_global["itens"][ia[k_max]]), int(mineracao_global["itens"][ib[k_max]])
usuarios_a = set(treino_p2.loc[treino_p2["movieId"] == fa, "u"])
usuarios_b = set(treino_p2.loc[treino_p2["movieId"] == fb, "u"])
print(f"Conferência à mão do par mais frequente: {titulos_p2[fa]} e {titulos_p2[fb]}")
print(f"  usuários que gostaram dos dois, contados nas transações: {len(usuarios_a & usuarios_b):,} "
      f"(matriz: {mineracao_global['C'][ia[k_max], ib[k_max]]:,}; SQL: {int(pares_sql.query('i1 == @fa and i2 == @fb')['suporte'].iloc[0]):,})")
print(f"  confiança de {titulos_p2[fa]} → {titulos_p2[fb]} = {len(usuarios_a & usuarios_b):,} / {len(usuarios_a):,} = "
      f"{len(usuarios_a & usuarios_b) / len(usuarios_a):.4f}")
_ = positivas_sp.unpersist()

# %% [markdown]
# **Leitura dos resultados.**
#
# - Com s = 3.247 transações (2% de 162.342), a poda deixa 718 dos 38.155 filmes com alguma positiva no treino. A autojunção cai de 922.940.711 para 238.792.822 linhas, uma redução de 74%.
# - Dos 257.403 pares possíveis entre os 718 filmes, 8.850 são frequentes (3,4%). Dos 178.062 trios candidatos (com os três pares frequentes), 16.365 são frequentes.
# - A autojunção em Spark SQL dá os mesmos 8.850 pares, com os mesmos suportes da matriz.
# - O par mais frequente é Pulp Fiction e The Shawshank Redemption: 24.933 usuários gostaram dos dois, contados direto nas transações, o mesmo valor da matriz e do SQL. A confiança de Pulp Fiction → The Shawshank Redemption é 24.933 / 49.739 = 0,501.

# %% [markdown]
# ### 5.4 A-Priori em cada grupo da P1
#
# O mesmo A-Priori roda dentro de cada grupo, com suporte mínimo de 2% das transações do grupo. Um filme que não é frequente na população pode ser frequente num grupo e entrar nas regras dele. A célula também mede quanto do suporte dos pares da população vem do grupo dos usuários muito ativos.

# %%
# [5.4] A-Priori dentro de cada grupo da P1; filmes que só são frequentes num grupo; peso do grupo dos muito ativos
grupo_treino = grupo_p1[treino_p2["u"].to_numpy()]
mineracao_grupo = {}
for g in range(k_estrela):
    linhas_g = grupo_treino == g
    mineracao_grupo[g] = minerar(treino_p2["u"].to_numpy()[linhas_g], treino_p2["movieId"].to_numpy()[linhas_g])
tabela_mineracao = pd.DataFrame([resumo_mineracao("população", mineracao_global)]
                                + [resumo_mineracao(f"grupo {g}", mineracao_grupo[g]) for g in range(k_estrela)],
                                columns=COLUNAS_MINERACAO)
tabela_mineracao["filmes frequentes só no grupo"] = [0] + [int(np.setdiff1d(mineracao_grupo[g]["itens"],
                                                                             mineracao_global["itens"]).size)
                                                           for g in range(k_estrela)]
print(tabela_mineracao.round(2).to_string(index=False))
uniao_grupos = np.unique(np.concatenate([mineracao_grupo[g]["itens"] for g in range(k_estrela)]))
print(f"Filmes frequentes em algum grupo: {len(uniao_grupos):,}, contra {len(mineracao_global['itens']):,} na população")

grupo_ativo = int(perfil_rev_pd.groupby(grupo_p1)["n_avaliacoes"].median().idxmax())
linhas_ativas = grupo_p1[mineracao_global["transacoes"]] == grupo_ativo
X_ativos = mineracao_global["X"][np.flatnonzero(linhas_ativas)]
C_ativos = (X_ativos.T @ X_ativos).toarray()
parte_ativos = C_ativos[ia, ib] / mineracao_global["C"][ia, ib]
print(f"\nGrupo dos muito ativos: grupo {grupo_ativo} ({100 * linhas_ativas.mean():.1f}% das transações; "
      f"{100 * (grupo_treino == grupo_ativo).mean():.1f}% das positivas de treino)")
print(f"Parte do suporte dos {len(ia):,} pares frequentes da população que vem desse grupo: mediana {100 * np.median(parte_ativos):.1f}%; "
      f"P10 {100 * np.quantile(parte_ativos, .1):.1f}%; pares com mais da metade vinda dele: {100 * (parte_ativos > .5).mean():.1f}%")

# %% [markdown]
# **Leitura dos resultados.**
#
# - As cestas têm tamanhos muito diferentes: 25 filmes por usuário em média no grupo 0 e 160 no grupo 4, o dos muito ativos. Com o mesmo suporte relativo, o grupo 4 tem 1.703 filmes frequentes, 102.979 pares e 1.060.116 trios; os outros grupos têm de 279 a 529 filmes e de 528 a 7.123 pares.
# - 1.735 filmes são frequentes em algum grupo, contra 718 na população. Entram filmes que a população não deixaria passar: 985 no grupo 4, 133 no grupo 1, 98 no grupo 5, 67 no grupo 2, 4 no grupo 3 e nenhum no grupo 0. A mineração por grupo amplia a parte do catálogo que pode ser recomendada.
# - O grupo 4 tem 21,6% das transações e 56,4% das positivas de treino. Em 92,0% dos pares frequentes da população, mais da metade do suporte vem dele (mediana de 68,1%). Os pares frequentes da população vêm, sobretudo, dos usuários muito ativos.
#
# **Consequência:** a P1 muda a P2 de dois jeitos: cada perfil tem suas regras, e as regras de um perfil não ficam encobertas pelas do grupo mais ativo.

# %% [markdown]
# #### Sensibilidade ao suporte mínimo
#
# O suporte de 2% foi fixado antes de rodar e é o mesmo nos sete escopos (população e seis grupos). A célula abaixo mostra quanto o tamanho do problema muda com 1% e 3%: filmes e pares frequentes em cada escopo. As regras e as recomendações continuam com 2%.

# %%
# [5.4-b] Sensibilidade ao suporte mínimo: filmes e pares frequentes com 1%, 2% e 3%
def contar_frequentes(usuarios, filmes, fracao):
    """Filmes e pares frequentes com o suporte relativo dado (mesma poda da 5.3, sem os trios)."""
    transacoes = np.unique(usuarios)
    s = int(ceil(fracao * len(transacoes)))
    ids, contagem = np.unique(filmes, return_counts=True)
    itens = ids[contagem >= s]
    dentro = np.isin(filmes, itens)
    X = sparse.csr_matrix((np.ones(dentro.sum(), dtype=np.float32),
                           (np.searchsorted(transacoes, usuarios[dentro]), np.searchsorted(itens, filmes[dentro]))),
                          shape=(len(transacoes), len(itens)))
    C = (X.T @ X).toarray()
    return s, len(itens), int((np.triu(C, 1) >= s).sum())


SUPORTES_SENSIBILIDADE = [0.01, 0.02, 0.03]
escopos = [("população", treino_p2["u"].to_numpy(), treino_p2["movieId"].to_numpy())] + [
    (f"grupo {g}", treino_p2["u"].to_numpy()[grupo_treino == g], treino_p2["movieId"].to_numpy()[grupo_treino == g])
    for g in range(k_estrela)]
linhas_sens = []
for nome, usuarios_e, filmes_e in escopos:
    linha = [nome]
    for fracao in SUPORTES_SENSIBILIDADE:
        s, n_itens, n_pares = contar_frequentes(usuarios_e, filmes_e, fracao)
        linha += [s, n_itens, n_pares]
    linhas_sens.append(linha)
tabela_sens = pd.DataFrame(linhas_sens, columns=["escopo"] + [f"{rotulo} ({100 * f:.0f}%)" for f in SUPORTES_SENSIBILIDADE
                                                              for rotulo in ("s", "filmes", "pares")])
# Conferência: com 2%, os mesmos filmes e pares da 5.3 e da 5.4.
assert (tabela_sens["filmes (2%)"].to_numpy() == tabela_mineracao["filmes em Baskets1"].to_numpy()).all()
assert (tabela_sens["pares (2%)"].to_numpy() == tabela_mineracao["pares frequentes"].to_numpy()).all()
print("Filmes e pares frequentes por suporte mínimo (s = número mínimo de transações):")
print(tabela_sens.to_string(index=False))

# %% [markdown]
# **Leitura dos resultados.**
#
# - Na população, passar de 2% para 1% quase dobra os filmes frequentes (718 → 1.320) e multiplica os pares por 4,1 (8.850 → 36.156); com 3%, ficam 451 filmes e 3.311 pares.
# - O grupo 4 domina em qualquer suporte: com 1%, tem 2.727 filmes e 297.137 pares; os pares do grupo 4, sozinhos, passam da soma dos outros seis escopos (82.984).
# - Com 3%, os grupos 0 e 2 ficam com 169 e 239 filmes e 204 e 126 pares: as regras cobririam ainda menos vagas nesses grupos, que já ficam abaixo dos 90% com 2% (5.5).
#
# **Consequência:** 2% fica entre um suporte que multiplica os pares (1%) e um que deixa os grupos menores com poucas regras (3%). A escolha não foi otimizada pelo desempenho da recomendação: o efeito do suporte na precisão não foi medido.

# %% [markdown]
# ### 5.5 Regras de associação e confiança mínima
#
# De cada par frequente {a, b} saem as regras a → b e b → a; de cada trio frequente {a, b, c}, as regras {a, b} → c, {a, c} → b e {b, c} → a. A confiança é a fração dos usuários que gostaram do antecedente e também gostaram do consequente. A confiança mínima é escolhida pela regra fixada: o maior valor que deixa as regras de pares preencherem pelo menos 90% das vagas do top-10 em todos os métodos de regras, medido só no treino (filmes que o usuário ainda não viu no treino). Para isso, a célula monta a matriz dos filmes vistos no treino (com qualquer nota) entre os filmes que podem ser recomendados.

# %%
# [5.5] Regras de pares e de trios, confiança mínima pela regra fixada e lift (extra)
def regras_pares(r, confianca_min):
    ia, ib = r["pares"]
    origem = np.concatenate([ia, ib]); destino = np.concatenate([ib, ia])
    conf = r["C"][origem, destino] / r["sup1"][origem]
    ok = conf >= confianca_min
    return sparse.csr_matrix((conf[ok], (origem[ok], destino[ok])), shape=(len(r["itens"]),) * 2)


popularidade_global = treino_p2["movieId"].value_counts()
popularidade_grupo = {g: treino_p2.loc[grupo_treino == g, "movieId"].value_counts() for g in range(k_estrela)}
ordem_pop = lambda contagem: contagem.sort_index().sort_values(ascending=False, kind="stable").index.to_numpy()
N_POOL = 3000
recomendaveis = np.unique(np.concatenate([mineracao_global["itens"], uniao_grupos, ordem_pop(popularidade_global)[:N_POOL]]
                                         + [ordem_pop(popularidade_grupo[g])[:N_POOL] for g in range(k_estrela)]))
pos_recomendavel = pd.Series(np.arange(len(recomendaveis)), index=recomendaveis)
recomendaveis_sp = spark.createDataFrame(pd.DataFrame({"movieId": recomendaveis.astype(int)}))
negativas_p2 = coletar_inteiros(ratings_clean.filter(F.col("rating") < LIMIAR_POSITIVA)
                                .join(F.broadcast(recomendaveis_sp), "movieId").select("userId", "movieId"))
negativas_p2["u"] = indice_usuario.reindex(negativas_p2["userId"].to_numpy()).to_numpy().astype(np.int64)
vistos_df = pd.concat([treino_p2[["u", "movieId"]], negativas_p2[["u", "movieId"]]])
vistos_df = vistos_df[np.isin(vistos_df["movieId"].to_numpy(), recomendaveis)]
vistos = sparse.csr_matrix((np.ones(len(vistos_df), dtype=bool),
                            (vistos_df["u"].to_numpy(), pos_recomendavel[vistos_df["movieId"].to_numpy()].to_numpy())),
                           shape=(len(perfil_rev_pd), len(recomendaveis)))
del negativas_p2, vistos_df
print(f"Filmes recomendáveis (frequentes em algum escopo ou entre os {N_POOL:,} mais populares): {len(recomendaveis):,}; "
      f"vistos no treino entre eles (qualquer nota): {vistos.nnz:,} pares usuário × filme")


def matriz_usuarios(r, usuarios):
    """Linhas da matriz do escopo para os usuários; quem não tem transação no escopo recebe uma linha vazia."""
    if "X_ext" not in r:
        r["X_ext"] = sparse.vstack([r["X"], sparse.csr_matrix((1, r["X"].shape[1]), dtype=np.float32)]).tocsr()
    pos = np.minimum(np.searchsorted(r["transacoes"], usuarios), len(r["transacoes"]) - 1)
    return r["X_ext"][np.where(r["transacoes"][pos] == usuarios, pos, len(r["transacoes"]))]


def votos_pares(r, R, usuarios):
    """Voto de cada filme frequente do escopo: soma das confianças das regras que disparam; filmes vistos ficam com 0."""
    V = (matriz_usuarios(r, usuarios) @ R).toarray()
    V[vistos[usuarios][:, pos_recomendavel[r["itens"]].to_numpy()].toarray()] = 0
    return V


def vagas_preenchidas(r, R, usuarios, bloco=5000):
    total = 0
    for i in range(0, len(usuarios), bloco):
        total += np.minimum((votos_pares(r, R, usuarios[i:i + bloco]) > 0).sum(axis=1), N_TOP).sum()
    return total / (N_TOP * len(usuarios))


avaliados_grupo = {g: avaliados[grupo_p1[avaliados] == g] for g in range(k_estrela)}
linhas_conf = []
for c in CONFIANCAS:
    R_global = regras_pares(mineracao_global, c)
    preench = {"população": vagas_preenchidas(mineracao_global, R_global, avaliados)}
    for g in range(k_estrela):
        preench[f"grupo {g}"] = vagas_preenchidas(mineracao_grupo[g], regras_pares(mineracao_grupo[g], c), avaliados_grupo[g])
    linhas_conf.append((c, R_global.nnz, len(np.unique(R_global.indices)), *[100 * v for v in preench.values()]))
tabela_conf = pd.DataFrame(linhas_conf, columns=["confiança mínima", "regras de pares (população)", "consequentes distintos"]
                           + [f"% vagas: {k}" for k in ["população"] + [f"grupo {g}" for g in range(k_estrela)]])
print("\nRegras de pares e vagas do top-10 preenchidas por regras (só no treino):")
print(tabela_conf.round(2).to_string(index=False))
cumpre = tabela_conf[(tabela_conf.filter(like="% vagas") >= 90).all(axis=1)]
CONF_MIN = float(cumpre["confiança mínima"].max()) if len(cumpre) else min(CONFIANCAS)
if len(cumpre):
    print(f"Confiança mínima pela regra fixada: {CONF_MIN}")
else:
    piores = tabela_conf.set_index("confiança mínima").loc[CONF_MIN].filter(like="% vagas").sort_values().head(2)
    print(f"Nenhum valor da lista preenche 90% das vagas em todos os métodos; com {CONF_MIN}, os piores são "
          + "; ".join(f"{k.replace('% vagas: ', '')} {v:.1f}%" for k, v in piores.items())
          + f". Fica o menor valor da lista, o mais próximo da regra.")
    print(f"Confiança mínima usada (desvio da regra fixada): {CONF_MIN}")

R_global = regras_pares(mineracao_global, CONF_MIN)
R_grupo = {g: regras_pares(mineracao_grupo[g], CONF_MIN) for g in range(k_estrela)}
origem, destino = R_global.nonzero()
conf_g = np.asarray(R_global[origem, destino]).ravel()
sup_rel_y = mineracao_global["sup1"][destino] / mineracao_global["n_trans"]
lift_g = conf_g / sup_rel_y
regras_tab = pd.DataFrame({"antecedente": [titulos_p2[i] for i in mineracao_global["itens"][origem]],
                           "consequente": [titulos_p2[i] for i in mineracao_global["itens"][destino]],
                           "suporte": mineracao_global["C"][origem, destino] / mineracao_global["n_trans"],
                           "confiança": conf_g, "lift (extra)": lift_g})
print(f"\nRegras de pares da população com confiança ≥ {CONF_MIN}: {len(regras_tab):,}; lift: mínimo {lift_g.min():.2f}, "
      f"mediana {np.median(lift_g):.2f}; regras com lift < 1: {int((lift_g < 1).sum())}")
print("As 8 de maior confiança:")
print(regras_tab.sort_values(["confiança", "suporte"], ascending=False).head(8).round(3).to_string(index=False))
print("As 8 de maior lift (extra):")
print(regras_tab.sort_values(["lift (extra)", "suporte"], ascending=False).head(8).round(3).to_string(index=False))
top20_global = ordem_pop(popularidade_global)[:20]
print(f"Regras cujo consequente está entre os 20 filmes mais populares: "
      f"{100 * np.isin(mineracao_global['itens'][destino], top20_global).mean():.1f}%")

# Regras de trios da população (variante): {a, b} → c com confiança ≥ CONF_MIN
t3 = mineracao_global["trios"]
regras3 = []
for a, b, c, n3 in t3:
    for x1, x2, y in ((a, b, c), (a, c, b), (b, c, a)):
        conf3 = n3 / mineracao_global["C"][x1, x2]
        if conf3 >= CONF_MIN:
            regras3.append((x1, x2, y, conf3))
regras3 = np.array(regras3, dtype=float).reshape(-1, 4)
print(f"Regras de trios da população ({{a, b}} → c) com confiança ≥ {CONF_MIN}: {len(regras3):,}; "
      f"antecedentes distintos: {len({(int(a), int(b)) for a, b in regras3[:, :2]}):,}")

# %% [markdown]
# **Leitura dos resultados.**
#
# - Com confiança mínima de 0,5, as regras de pares preenchem 58,3% das vagas na população e só 4,2% e 3,8% nos grupos 0 e 2. Com 0,2, de 85,3% a 100%. Nenhum valor da lista chega a 90% em todos os métodos (com 0,2, o grupo 0 fica em 89,9% e o grupo 2 em 85,3%), e fica o menor, 0,2, o mais próximo da regra. As vagas sem regra vão para a regra default, como fixado.
# - Com 0,2 há 12.049 regras de pares na população, com 238 consequentes distintos; 36,2% delas apontam para um dos 20 filmes mais populares.
# - As confianças são medidas no treino: como cerca de 20% das positivas de cada usuário com 5 ou mais positivas foram para o teste, elas ficam abaixo das que a base inteira daria. Isso vale igualmente para as regras da população e dos grupos.
# - Sete das oito regras de maior confiança ligam uma continuação ao filme anterior: The Matrix Reloaded → The Matrix (0,73), The Godfather: Part II → The Godfather (0,73), Back to the Future Part II → Back to the Future (0,70). O lift, medida extra, destaca os últimos filmes da série Harry Potter: entre quem gostou de um deles, a fração que gostou de outro é de 12,5 a 13,5 vezes a de todas as transações de treino.
# - O menor lift é 0,88; só 6 regras têm lift abaixo de 1. Nelas, quem gostou do antecedente gosta do consequente um pouco menos que o conjunto das transações, e a regra só passa da confiança mínima porque o consequente é muito popular (lift < 1 com confiança ≥ 0,2 exige suporte do consequente acima de 0,2).
# - Com trios, há 48.150 regras {a, b} → c com confiança ≥ 0,2, com 3.093 antecedentes distintos.

# %% [markdown]
# ### 5.6 Recomendação e avaliação
#
# Para cada usuário avaliado, cada método recomenda 10 filmes que ele não viu no treino; os acertos são os filmes do teste entre os 10. As medidas são calculadas por usuário e resumidas pela média. Empates de voto são desfeitos pela popularidade na população nos métodos de regras (C, D e C2) e, por fim, pelo `movieId`. No método D, o desenho previa a popularidade do grupo; a troca só muda a ordem entre filmes com exatamente o mesmo voto, e não foi medido quantas vezes isso decide o 10º lugar. A célula confere o top-10 de um usuário, regra por regra.

# %%
# [5.6] Recomendação top-10 pelos métodos A, B, C, D (e a variante com trios) e medidas por usuário
pop_rank = pd.Series(np.arange(len(popularidade_global)), index=ordem_pop(popularidade_global))


def recomendar(usuarios, r=None, R=None, padrao=None, regras_trio=None, bloco=5000):
    """Top-10 por voto das regras; as vagas sem voto vão para a regra default (lista de popularidade)."""
    padrao = padrao[np.isin(padrao, recomendaveis)]
    col_padrao = pos_recomendavel[padrao].to_numpy()
    saida, de_regra = np.full((len(usuarios), N_TOP), -1, dtype=np.int64), np.zeros(len(usuarios), dtype=np.int64)
    for i in range(0, len(usuarios), bloco):
        us = usuarios[i:i + bloco]
        escolhidos = np.full((len(us), N_TOP), -1, dtype=np.int64)
        n_regra = np.zeros(len(us), dtype=np.int64)
        if r is not None:
            V = votos_pares(r, R, us)
            if regras_trio is not None and len(regras_trio):
                Xu = matriz_usuarios(r, us).toarray() > 0
                for x1, x2, y, conf in regras_trio:
                    V[:, int(y)] += (Xu[:, int(x1)] & Xu[:, int(x2)]) * conf
                V[vistos[us][:, pos_recomendavel[r["itens"]].to_numpy()].toarray()] = 0
            desempate = 1e-9 * (1 - pop_rank.reindex(r["itens"]).fillna(len(pop_rank)).to_numpy() / (len(pop_rank) + 1))
            chave = np.where(V > 0, V + desempate, 0)
            topo = np.argsort(-chave, axis=1, kind="stable")[:, :N_TOP]
            validos = np.take_along_axis(chave, topo, axis=1) > 0
            escolhidos = np.where(validos, r["itens"][topo], -1)
            n_regra = validos.sum(axis=1)
        livres_bloco = ~vistos[us][:, col_padrao].toarray()
        for j in range(len(us)):
            faltam = N_TOP - n_regra[j]
            if faltam:
                candidatos = padrao[livres_bloco[j]][:N_TOP + faltam]
                candidatos = candidatos[~np.isin(candidatos, escolhidos[j, :n_regra[j]])][:faltam]
                escolhidos[j, n_regra[j]:n_regra[j] + len(candidatos)] = candidatos
        saida[i:i + len(us)], de_regra[i:i + len(us)] = escolhidos, n_regra
    return saida, de_regra


chave_teste = np.sort(teste_p2["u"].to_numpy() * 10**7 + teste_p2["movieId"].to_numpy())
n_teste_usuario = tam_teste.reindex(avaliados).to_numpy()


def medir(usuarios, recs):
    acertos = np.isin(usuarios[:, None] * 10**7 + recs, chave_teste) & (recs >= 0)
    n_ac = acertos.sum(axis=1)
    return pd.DataFrame({"precisao": n_ac / N_TOP, "revocacao": n_ac / tam_teste.reindex(usuarios).to_numpy(),
                         "acerto": (n_ac > 0).astype(float)})


resultados, recomendacoes, vagas_regra = {}, {}, {}
lista_global = ordem_pop(popularidade_global)
recs, n_r = recomendar(avaliados, padrao=lista_global)
recomendacoes["A: popularidade na população"], vagas_regra["A: popularidade na população"] = recs, n_r
recs = np.zeros((len(avaliados), N_TOP), dtype=np.int64)
for g in range(k_estrela):
    linhas = grupo_p1[avaliados] == g
    recs[linhas], _ = recomendar(avaliados[linhas], padrao=ordem_pop(popularidade_grupo[g]))
recomendacoes["B: popularidade no grupo"], vagas_regra["B: popularidade no grupo"] = recs, np.zeros(len(avaliados))
recs, n_r = recomendar(avaliados, mineracao_global, R_global, lista_global)
recomendacoes["C: regras da população"], vagas_regra["C: regras da população"] = recs, n_r
recs, n_r = np.zeros((len(avaliados), N_TOP), dtype=np.int64), np.zeros(len(avaliados))
for g in range(k_estrela):
    linhas = grupo_p1[avaliados] == g
    recs[linhas], n_r[linhas] = recomendar(avaliados[linhas], mineracao_grupo[g], R_grupo[g], ordem_pop(popularidade_grupo[g]))
recomendacoes["D: regras do grupo"], vagas_regra["D: regras do grupo"] = recs, n_r
recs, n_r = recomendar(avaliados, mineracao_global, R_global, lista_global, regras_trio=regras3)
recomendacoes["C2: regras da população, pares e trios"], vagas_regra["C2: regras da população, pares e trios"] = recs, n_r

linhas_res = []
for nome, recs in recomendacoes.items():
    resultados[nome] = medir(avaliados, recs)
    m = resultados[nome].mean()
    linhas_res.append((nome, m["precisao"], m["revocacao"], 100 * m["acerto"], len(np.unique(recs[recs >= 0])),
                       100 * np.mean(vagas_regra[nome]) / N_TOP, 100 * np.isin(recs, top20_global).mean()))
tabela_res = pd.DataFrame(linhas_res, columns=["método", "precisão@10", "revocação@10", "taxa de acerto %", "cobertura (filmes)",
                                               "vagas por regras %", "% entre os 20 mais populares"])
print(f"Avaliação nos {len(avaliados):,} usuários com teste (confiança mínima {CONF_MIN}):")
print(tabela_res.round(4).to_string(index=False))

# Conferência do top-10 de um usuário, regra por regra (método D)
u_conf = int(avaliados[np.argmin(np.abs(n_teste_usuario - np.median(n_teste_usuario)))])
g_conf = int(grupo_p1[u_conf])
r_conf, R_conf = mineracao_grupo[g_conf], R_grupo[g_conf]
gostou = set(treino_p2.loc[treino_p2["u"] == u_conf, "movieId"])
pos_u = int(np.flatnonzero(avaliados == u_conf)[0])
teste_conf = set(teste_p2.loc[teste_p2["u"] == u_conf, "movieId"])
print(f"\nConferência: usuário {int(perfil_rev_pd['userId'].iloc[u_conf])} (grupo {g_conf}), "
      f"{len(gostou)} filmes de que gostou no treino, {int(tam_teste[u_conf])} no teste")
for f in recomendacoes["D: regras do grupo"][pos_u]:
    if f < 0:
        continue
    j = np.searchsorted(r_conf["itens"], f)
    if j < len(r_conf["itens"]) and r_conf["itens"][j] == f:
        col = R_conf[:, j].toarray().ravel()
        fontes = [(r_conf["itens"][i], col[i]) for i in np.flatnonzero(col) if r_conf["itens"][i] in gostou]
    else:
        fontes = []
    origem_txt = (f"voto {sum(c for _, c in fontes):.3f} de {len(fontes)} regras, por exemplo "
                  + "; ".join(f"{titulos_p2[a]} → ({c:.2f})" for a, c in sorted(fontes, key=lambda x: -x[1])[:2])
                  if fontes else "regra default (popularidade no grupo)")
    acertou = "ACERTO (está no teste)" if f in teste_conf else ""
    print(f"  {titulos_p2[f]}: {origem_txt} {acertou}")

# %% [markdown]
# **Leitura dos resultados.**
#
# - Precisão@10: 0,126 na popularidade da população (A), 0,141 na popularidade do grupo (B), 0,162 nas regras da população (C) e 0,181 nas regras do grupo (D). Com o método D, em média, 1,8 dos 10 filmes recomendados estão no teste, e 69,7% dos usuários têm pelo menos um acerto, contra 56,4% no método A. A revocação segue a mesma ordem (de 0,103 a 0,168).
# - As regras do grupo também diversificam: 289 filmes distintos recomendados, contra 185 nas regras da população e 160 na popularidade da população. No método D, 61,0% das recomendações estão entre os 20 filmes mais populares, contra 80,3% no C e 92,0% no A.
# - As regras preenchem 96,2% das vagas no D e 98,9% no C; o resto vem da regra default. A comparação D × C avalia regras e regra default juntas.
# - A variante com trios (C2) praticamente não muda o resultado (0,1621 contra 0,1620).
# - Na conferência, o usuário 1 (grupo 1, drama) gostou de 31 filmes no treino. O top-10 do método D começa por The Shawshank Redemption, com voto 2,83 de 7 regras (por exemplo, Pulp Fiction → The Shawshank Redemption, com confiança 0,45 no grupo 1, contra 0,501 na população, 5.3), e os outros nove também vêm de regras do grupo (de 3 a 6 regras cada), nenhum da regra default; um deles, Amélie, está no teste.

# %% [markdown]
# ### 5.7 Comparações pareadas e resultado por grupo
#
# As duas comparações principais, fixadas antes, usam as diferenças de precisão@10 no mesmo usuário: o IC de 95% vem de 1.000 reamostragens de usuários (bootstrap), o Wilcoxon pareado dá o valor-p, e a correção de Holm ajusta os dois valores-p. Com 160 mil usuários, mesmo diferenças pequenas demais para importar saem com p ≈ 0; por isso a decisão usa a diferença mínima de 0,01 fixada antes.

# %%
# [5.7] D × C e D × B: bootstrap, Wilcoxon e Holm; precisão@10 por grupo (descritivo)
COMPARACOES = [("D: regras do grupo", "C: regras da população"), ("D: regras do grupo", "B: popularidade no grupo")]
diferencas = {(a, b): resultados[a]["precisao"].to_numpy() - resultados[b]["precisao"].to_numpy() for a, b in COMPARACOES}
rng_boot = np.random.default_rng(42)
medias_boot = {par: np.empty(1000) for par in COMPARACOES}
for rep in range(1000):
    idx = rng_boot.integers(0, len(avaliados), len(avaliados))
    for par, dif in diferencas.items():
        medias_boot[par][rep] = dif[idx].mean()
linhas_comp, p_brutos = [], []
for (nome_a, nome_b), dif in diferencas.items():
    ic = np.percentile(medias_boot[(nome_a, nome_b)], [2.5, 97.5])
    p_w = stats.wilcoxon(dif).pvalue if np.any(dif != 0) else 1.0
    p_brutos.append(p_w)
    linhas_comp.append([f"{nome_a[:1]} × {nome_b[:1]}", dif.mean(), ic[0], ic[1], p_w])
ordem_holm = np.argsort(p_brutos)
p_holm = np.empty(2)
p_holm[ordem_holm] = np.maximum.accumulate([min(1, p_brutos[i] * (2 - k)) for k, i in enumerate(ordem_holm)])
for linha, p_h in zip(linhas_comp, p_holm):
    media, ic_inf, ic_sup = linha[1], linha[2], linha[3]
    if (ic_inf > 0 or ic_sup < 0) and abs(media) >= 0.01:
        decisao = "melhor" if media > 0 else "pior"
    elif ic_inf >= -0.01 and ic_sup <= 0.01:
        decisao = "empate prático"
    else:
        decisao = "inconclusivo"
    linha.extend([p_h, decisao])
tabela_comp = pd.DataFrame(linhas_comp, columns=["comparação", "diferença média de precisão@10", "IC 95% inferior",
                                                 "IC 95% superior", "p Wilcoxon", "p Holm", "decisão (regra da 5.1)"])
print(tabela_comp.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

por_grupo = pd.DataFrame({nome: res["precisao"].groupby(grupo_p1[avaliados]).mean() for nome, res in resultados.items()})
por_grupo.insert(0, "usuários avaliados", pd.Series(grupo_p1[avaliados]).value_counts().sort_index())
por_grupo.insert(1, "positivas de teste (mediana)", pd.Series(n_teste_usuario).groupby(grupo_p1[avaliados]).median())
print("\nPrecisão@10 média por grupo da P1 (descritivo):")
print(por_grupo.round(4).to_string())

fig, axes = plt.subplots(1, 2, figsize=(19, 5.5))
ax = axes[0]
medias = tabela_res.set_index("método")["precisão@10"]
erros = []
for n in medias.index:  # as mesmas 200 reamostragens para cada método (mesma semente), sorteadas uma de cada vez
    rng_fig, valores_metodo = np.random.default_rng(7), resultados[n]["precisao"].to_numpy()
    erros.append(np.percentile([valores_metodo[rng_fig.integers(0, len(avaliados), len(avaliados))].mean()
                                for _ in range(200)], [2.5, 97.5]))
ax.barh(range(len(medias)), medias.to_numpy(), xerr=np.abs(np.array(erros).T - medias.to_numpy()), color="#4682a9")
ax.set_yticks(range(len(medias)), medias.index)
ax.invert_yaxis()
ax.set(title="Precisão@10 média por método (IC 95%: 200 reamostragens de usuários, sem parear)", xlabel="precisão@10")
ax.grid(axis="x", alpha=.2)
ax = axes[1]
por_grupo.drop(columns="usuários avaliados")[["A: popularidade na população", "B: popularidade no grupo",
                                              "C: regras da população", "D: regras do grupo"]].plot.bar(ax=ax, rot=0)
ax.set(title="Precisão@10 média por grupo da P1 (descritivo)", xlabel="grupo da P1 (perfis na 4.5)", ylabel="precisão@10")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=.2)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Leitura dos resultados.**
#
# - D × C: a precisão@10 do D é 0,0187 maior que a do C (IC 95% de 0,0183 a 0,0191). D × B: 0,0396 a mais (de 0,0393 a 0,0399). Os valores-p do Wilcoxon, antes e depois da correção de Holm, saem como 0: são menores que o menor número positivo que o computador representa. Pela regra fixada, D é melhor nas duas comparações: o IC exclui o zero e a diferença passa de 0,01.
# - Por grupo, o que é só descritivo, D supera C em 5 dos 6 grupos. No grupo 0 (notas variadas e baixas), as regras do grupo ficam um pouco abaixo das da população (0,090 contra 0,092). É o grupo com menos filmes frequentes (279) e cestas menores.
# - O grupo 4 tem a maior precisão em todos os métodos (de 0,29 a 0,35), e também o maior número de filmes no teste (mediana de 31 positivas de teste por usuário, contra 5 a 8 nos outros grupos). A precisão não se compara entre grupos. Na figura, o IC de cada método (à esquerda) vem de 200 reamostragens, sem parear; a decisão usa a comparação pareada da tabela.
#
# **Consequência:** nesta separação treino/teste, minerar as regras dentro de cada perfil da P1 melhorou a recomendação em média, em acerto e em diversidade; no grupo 0, as regras da população foram um pouco melhores. Como os grupos da P1 usaram também as avaliações de teste, parte da vantagem pode vir daí (5.8).

# %% [markdown]
# ### 5.8 Resultado de P2
#
# - Padrões frequentes: com suporte de 2%, a população tem 718 filmes, 8.850 pares e 16.365 trios frequentes; 1.735 filmes são frequentes em algum grupo da P1.
# - Regras: confiança mínima de 0,2, o menor valor da lista, porque nenhum valor preencheu 90% das vagas em todos os métodos; 12.049 regras de pares na população.
# - Recomendação: as regras de cada perfil (D) acertam mais que as regras da população e que a popularidade do grupo (+0,019 e +0,040 de precisão@10, com IC 95% acima de zero) e recomendam filmes mais variados.
#
# **Limitações:** a separação treino/teste é aleatória, e não temporal, porque o `timestamp` é a data da avaliação. Os grupos da P1 foram calculados com todas as avaliações, inclusive as de teste, o que pode favorecer os métodos por grupo (B e D). Há um sorteio só. As cestas têm tamanhos muito diferentes entre os grupos (25 filmes em média no grupo 0 e 160 no grupo 4), e o mesmo suporte relativo dá de 528 a 102.979 pares frequentes. Com o mesmo suporte relativo, o suporte absoluto nos grupos (423 a 729 transações) é de 4 a 8 vezes menor que na população (3.247): a comparação D × C não separa o efeito do perfil do efeito desse suporte menor. Muitos usuários têm menos de 10 filmes no teste (55,3%), o que limita a precisão@10 máxima deles.
