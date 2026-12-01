# %% [markdown]
# ## 2. Pré-processamento
#
# O objetivo é preparar os dados-alvo para a mineração. A etapa cobre:
#
# - qualidade dos dados: ruídos, valores atípicos, valores ausentes, inconsistências e redundâncias;
# - integração das tabelas por atributos comuns;
# - eliminação de atributos irrelevantes (as tags e os códigos externos ficam fora do perfil, 1.4 e 1.9; a carga da 2.7 grava só os atributos usados);
# - amostragem.
#
# As transformações de atributos ficam na Seção 3.
#
# ### 2.1 Qualidade: completude, unicidade, validade e integridade

# %%
# [2.1] Auditoria de qualidade dos dados-alvo
VALID_RATINGS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]

print("=== Completude: quantidade de nulos por atributo ===")
for nome, df in datasets.items():
    if nome == "tags":  # fora dos dados-alvo nesta fase
        continue
    nulos = df.agg(*[
        F.sum(F.when(F.col(coluna).isNull(), 1).otherwise(0)).alias(coluna)
        for coluna in df.columns
    ])
    print(f"\n{nome}:")
    nulos.show(truncate=False)

def resumo_duplicatas(df, chaves):
    repetidos = df.groupBy(*chaves).count().filter(F.col("count") > 1)
    linha = repetidos.agg(
        F.count("*").alias("chaves_duplicadas"),
        F.coalesce(F.sum(F.col("count") - 1), F.lit(0)).alias("linhas_excedentes"),
    ).first()
    return linha["chaves_duplicadas"], linha["linhas_excedentes"]

print("\n=== Unicidade no grão esperado ===")
duplicatas_por_tabela = {}
for nome, df, chaves in [
    ("ratings", ratings_df, ["userId", "movieId"]),
    ("movies", movies_df, ["movieId"]),
    ("links", links_df, ["movieId"]),
]:
    chaves_dup, linhas_excedentes = resumo_duplicatas(df, chaves)
    duplicatas_por_tabela[nome] = linhas_excedentes
    print(f"{nome}: {chaves_dup} chaves duplicadas; {linhas_excedentes} linhas excedentes")

# Chaves candidatas de links: imdbId e tmdbId deveriam identificar um filme só.
for chave in ("imdbId", "tmdbId"):
    chaves_dup, linhas_excedentes = resumo_duplicatas(links_df.filter(F.col(chave).isNotNull()), [chave])
    print(f"links, chave candidata {chave}: {chaves_dup} códigos em mais de um filme ({chaves_dup + linhas_excedentes} filmes)")
tmdb_pd = (links_df.select("movieId", "tmdbId").toPandas().dropna()
           .merge(movies_df.select("movieId", "title").toPandas(), on="movieId")
           .merge(estatisticas_filmes.select("movieId", "quantidade_avaliacoes").toPandas(), on="movieId", how="left")
           .fillna({"quantidade_avaliacoes": 0}))
tmdb_pd = tmdb_pd[tmdb_pd["tmdbId"].duplicated(keep=False)]
titulos_por_codigo = tmdb_pd.groupby("tmdbId")["title"].nunique()
print(f"  tmdbId repetido: {int((titulos_por_codigo == 1).sum())} códigos com o mesmo título nas cópias (2.2-a) e "
      f"{int((titulos_por_codigo > 1).sum())} com títulos diferentes, que ficam separados "
      f"({int(tmdb_pd[tmdb_pd['tmdbId'].map(titulos_por_codigo) > 1]['quantidade_avaliacoes'].sum()):,} avaliações)")
diferentes = tmdb_pd[tmdb_pd["tmdbId"].map(titulos_por_codigo) > 1]
mais_avaliados = diferentes.groupby("tmdbId")["quantidade_avaliacoes"].sum().sort_values(ascending=False).head(6).index
for codigo in mais_avaliados:
    grupo = diferentes[diferentes["tmdbId"] == codigo].sort_values("quantidade_avaliacoes", ascending=False)
    print("   ", " × ".join(f"{t} ({int(n)})" for t, n in zip(grupo["title"], grupo["quantidade_avaliacoes"])))

notas_invalidas = ratings_df.filter(
    F.col("rating").isNull() | (~F.col("rating").isin(*VALID_RATINGS))
).count()
filmes_sem_genero = movies_df.filter(
    F.col("genres").isNull()
    | (F.trim(F.col("genres")) == "")
    | (F.col("genres") == "(no genres listed)")
).count()
avaliacoes_orfas = ratings_df.join(
    movies_df.select("movieId").dropDuplicates(), on="movieId", how="left_anti"
).count()
print("\n=== Validade e integridade ===")
print("Notas inválidas:", notas_invalidas)
print("Filmes sem gênero informado:", filmes_sem_genero)
print("Avaliações sem filme correspondente:", avaliacoes_orfas)

# %% [markdown]
# ### 2.2 Limpeza e tratamento
#
# Para valores ausentes, há quatro alternativas: ignorar, adaptar o algoritmo, descartar ou substituir/estimar.
#
# | Ocorrência | Classificação | Decisão |
# |---|---|---|
# | `ratings`: 0 nulos, 0 duplicatas e 0 notas inválidas | qualidade verificada | nenhuma avaliação removida por qualidade; a regra de deduplicação (mais recente pelo `timestamp`) fica no código para reprodutibilidade |
# | títulos repetidos com a mesma chave externa | redundância: o mesmo filme cadastrado duas vezes | fundir as cópias pela regra automática (2.2-a) |
# | 5.062 filmes `(no genres listed)` | valor ausente em atributo usado no perfil | rótulo `Unknown`; gênero preenchido pelo IMDb, ligado pela tabela `links` (2.2-b); os que o IMDb não resolve não têm tratamento automático e são excluídos, se a exclusão não pesar (2.2-d) |
# | IMAX em 195 filmes | rótulo que não é gênero: IMAX é o formato da sala e da tela de exibição | retirado da lista de gêneros antes de qualquer outro tratamento (2.2); o único filme que só tinha IMAX fica sem gênero e segue a regra dos filmes sem gênero (2.2-b) |
# | 412 filmes sem ano no título | valor ausente em atributo usado no perfil revisado (3.8) | ano preenchido pelo IMDb (2.2-b) |
# | 34 códigos `tmdbId` em 69 filmes (`imdbId`: nenhum repetido) | chave externa repetida: 7 códigos têm o mesmo título em todas as cópias, e 27 têm títulos diferentes (5.004 avaliações, 0,02%); um destes 27 está em três filmes, dois com o mesmo título (Blackout (2007)), que a 2.2-a examina como 8º par | os de mesmo título são candidatos à fusão (2.2-a); os de título diferente ficam separados, porque o código TMDb igual sozinho não prova que é o mesmo filme: há o mesmo filme com outro título (Pokémon 3: The Movie e Pokémon: Spell of the Unown; as duas cópias de Force Majeure) e filmes diferentes (A Farewell to Arms de 1932 e de 1957) |
# | 107 links sem `tmdbId` | valor ausente em atributo pouco usado | ignorar: o `imdbId` é a chave para o IMDb (2.2-b), e o `tmdbId` só entra na regra dos títulos repetidos (2.2-a); sem ele, vale o código IMDb apagado |
# | Tags | fora dos dados-alvo | não tratadas nesta fase |
# | Notas 0,5 e 1,0 fora do whisker | valor atípico legítimo | manter |
# | Possível ruído na nota e no gênero vindo do IMDb | ruído: valor registrado diferente do verdadeiro | nota: nenhuma suavização, porque é escolhida pelo usuário numa escala fixa e não há notas inválidas (2.1); gênero do IMDb: chave conferida por código e margem de erro estimada em cerca de 5% dos filmes preenchidos (2.2-b) |
# | Pares usuário–filme não avaliados | valor ausente estrutural: o usuário só avalia o que viu (2.5) | ignorar: não imputar, porque preencher criaria avaliações artificiais |

# %%
# [2.2] Limpeza determinística e conversão de timestamps
ratings_clean = (
    ratings_df
    .filter(
        F.col("userId").isNotNull()
        & F.col("movieId").isNotNull()
        & F.col("rating").isin(*VALID_RATINGS)
    )
)

# A auditoria evita ordenar 25 milhões de linhas quando não há duplicatas.
if duplicatas_por_tabela["ratings"]:
    ordem_avaliacao = Window.partitionBy("userId", "movieId").orderBy(
        F.col("timestamp").desc_nulls_last()
    )
    ratings_clean = (
        ratings_clean
        .withColumn("_ordem", F.row_number().over(ordem_avaliacao))
        .filter(F.col("_ordem") == 1)
        .drop("_ordem")
    )

ratings_clean = ratings_clean.withColumn(
    "rating_datetime", F.from_unixtime("timestamp").cast("timestamp")
).cache()
ratings_clean.count()  # materializa o cache para as estatísticas seguintes

# IMAX é o formato da sala e da tela de exibição, e não gênero: sai da lista de gêneros antes de qualquer tratamento.
# Um filme que só tinha IMAX fica sem gênero e segue a regra dos filmes sem gênero (2.2-b).
filmes_com_imax = movies_df.filter(F.array_contains(F.split("genres", r"\|"), "IMAX"))
n_filmes_imax = filmes_com_imax.count()
ids_so_imax = [int(r["movieId"]) for r in filmes_com_imax.filter(F.col("genres") == "IMAX").select("movieId").collect()]
n_so_imax = len(ids_so_imax)
movies_clean = (
    movies_df
    .filter(F.col("movieId").isNotNull() & F.col("title").isNotNull())
    .dropDuplicates(["movieId"])
    .withColumn("genres", F.array_join(F.array_remove(F.split(F.coalesce("genres", F.lit("")), r"\|"), "IMAX"), "|"))
    .withColumn(
        "genres",
        F.when(
            (F.trim(F.col("genres")) == "")
            | (F.col("genres") == "(no genres listed)"),
            F.lit("Unknown"),
        ).otherwise(F.col("genres")),
    )
)
assert movies_clean.filter(F.array_contains(F.split("genres", r"\|"), "IMAX")).limit(1).count() == 0
print(f"IMAX retirado da lista de gêneros: {n_filmes_imax:,} filmes; só com IMAX (ficam sem gênero): {n_so_imax}")

links_clean = (
    links_df
    .filter(F.col("movieId").isNotNull())
    .dropDuplicates(["movieId"])
)

clean_datasets = {
    "ratings_clean": ratings_clean,
    "movies_clean": movies_clean,
    "links_clean": links_clean,
}
for nome, df in clean_datasets.items():
    df.createOrReplaceTempView(nome)
print("Views limpas criadas:", ", ".join(clean_datasets))

# %% [markdown]
# #### Títulos repetidos: o mesmo filme cadastrado duas vezes
#
# Alguns títulos (nome e ano) aparecem mais de uma vez na tabela `movies`. Quase sempre são filmes diferentes com o mesmo nome, com códigos IMDb e TMDb diferentes. Quando as cópias têm a mesma chave externa, podem ser o mesmo filme cadastrado duas vezes. A regra, aplicada pelo código a todos os títulos repetidos:
#
# - mesmo filme: mesmo título (com o ano), pelo menos um gênero do MovieLens em comum e a mesma chave externa: o mesmo código TMDb em todas as cópias ou, quando uma cópia não tem código TMDb, o código IMDb dela não existe mais no IMDb (o IMDb apaga um dos códigos quando descobre um cadastro em dobro; veja a chave do IMDb, abaixo). As cópias viram uma só: fica a mais avaliada, com os gêneros dela, e as avaliações das outras passam para ela. Quem avaliou mais de uma cópia fica com a avaliação mais recente;
# - filmes diferentes: sem gênero em comum, as cópias ficam separadas, mesmo com o código TMDb igual;
# - chave do IMDb: se o código IMDb da cópia que fica não existe mais no IMDb, ela herda o código da cópia fundida (2.2-b). O IMDb apaga um dos códigos quando descobre um cadastro em dobro, então um código que sumiu é mais uma evidência de duplicata.
#
# A seção 1 descreve os dados antes desta fusão. As tags estão fora dos dados-alvo; a tabela de correspondência `mapa_fusao` (movieId antigo → novo) fica pronta para elas.

# %%
# [2.2-a] Títulos repetidos: fusão das cópias do mesmo filme
import hashlib
import urllib.request

# Recorte fixo do title.basics com os filmes do MovieLens (scripts/recortar_imdb.py). Sem ele, baixa a versão do dia.
IMDB_RECORTE = Path(os.environ.get("IMDB_RECORTE", "imdb_recorte_movielens.tsv.gz"))
MD5_RECORTE = "f041a014c94b30678e0d4e9a18bc9c6d"  # recorte usado nesta execução
if not IMDB_RECORTE.is_file():
    print("AVISO: recorte do IMDb não encontrado; usando a versão do dia do title.basics (alguns números podem mudar)")
    IMDB_RECORTE = Path("title.basics.tsv.gz")
    if not IMDB_RECORTE.is_file():
        urllib.request.urlretrieve("https://datasets.imdbws.com/title.basics.tsv.gz", IMDB_RECORTE)
elif hashlib.md5(IMDB_RECORTE.read_bytes()).hexdigest() != MD5_RECORTE:
    print("AVISO: o recorte do IMDb tem outro MD5; alguns números podem mudar")

avaliacoes_filme = ratings_clean.groupBy("movieId").agg(F.count("*").alias("avaliacoes"))
catalogo = (movies_clean.select("movieId", F.trim("title").alias("titulo"), "genres")
            .join(links_clean.select("movieId", "imdbId", "tmdbId"), "movieId", "left")
            .join(avaliacoes_filme, "movieId", "left").fillna({"avaliacoes": 0})
            .orderBy("movieId").toPandas())
repetidos = catalogo[catalogo.duplicated("titulo", keep=False)].sort_values(["titulo", "movieId"]).copy()
# Códigos IMDb das cópias que ainda existem no IMDb (o IMDb apaga um dos códigos de um cadastro em dobro).
tconst_rep = "tt" + repetidos["imdbId"].astype("int64").astype(str).str.zfill(7)
vivos = set()
for parte in pd.read_csv(IMDB_RECORTE, sep="\t", usecols=["tconst"], dtype=str, quoting=3, chunksize=500_000):
    vivos |= set(parte["tconst"][parte["tconst"].isin(set(tconst_rep))])
repetidos["imdb_existe"] = tconst_rep.isin(vivos)


def mesma_chave(copias):
    """Mesmo código TMDb em todas as cópias; ou, se uma cópia não tem TMDb, o código IMDb dela não existe mais."""
    com_tmdb = copias["tmdbId"].dropna()
    return com_tmdb.nunique() == 1 and not copias.loc[copias["tmdbId"].isna(), "imdb_existe"].any()


chave = repetidos.groupby("titulo").apply(mesma_chave, include_groups=False)
todas_com_tmdb = repetidos.groupby("titulo")["tmdbId"].agg(lambda s: s.notna().all())
print(f"Títulos repetidos (nome e ano): {repetidos['titulo'].nunique():,} títulos, {len(repetidos):,} filmes; "
      f"com a mesma chave externa: {int(chave.sum())} (mesmo TMDb em todas as cópias: {int((chave & todas_com_tmdb).sum())}; "
      f"TMDb ausente numa cópia cujo código IMDb não existe mais: {int((chave & ~todas_com_tmdb).sum())})")

generos_do = lambda s: set() if s == "Unknown" else set(s.split("|"))
linhas_fusao = []
for titulo in chave[chave].index:
    copias = repetidos[repetidos["titulo"] == titulo].sort_values(["avaliacoes", "movieId"], ascending=[False, True])
    fica = copias.iloc[0]
    for _, outra in copias.iloc[1:].iterrows():
        comum = generos_do(fica["genres"]) & generos_do(outra["genres"])
        linhas_fusao.append({"título": titulo, "fica": int(fica["movieId"]), "sai": int(outra["movieId"]),
                             "avaliações (fica)": int(fica["avaliacoes"]), "avaliações (sai)": int(outra["avaliacoes"]),
                             "gêneros (fica)": fica["genres"], "gêneros (sai)": outra["genres"],
                             "gêneros em comum": "|".join(sorted(comum)) or "—",
                             "imdb_sai": int(outra["imdbId"]), "decisão": "fundir" if comum else "filmes diferentes"})
pares_repetidos = pd.DataFrame(linhas_fusao, columns=["título", "fica", "sai", "avaliações (fica)", "avaliações (sai)",
                                                      "gêneros (fica)", "gêneros (sai)", "gêneros em comum", "imdb_sai", "decisão"])
print(pares_repetidos.drop(columns="imdb_sai").to_string(index=False))
fundir = pares_repetidos[pares_repetidos["decisão"] == "fundir"]
mapa_fusao = fundir[["sai", "fica"]].rename(columns={"sai": "movieId_antigo", "fica": "movieId_novo"}).reset_index(drop=True)
codigo_imdb_alternativo = dict(zip(fundir["fica"], fundir["imdb_sai"]))  # usado na 2.2-b

# Avaliações: a cópia que sai passa para a que fica; quem avaliou as duas fica com a avaliação mais recente.
avaliacoes_antes_fusao = ratings_clean.count()
duplicadas_fusao = 0
if len(mapa_fusao):
    de_para = F.create_map(*[F.lit(int(x)) for par in mapa_fusao.itertuples(index=False) for x in par])
    ficam = mapa_fusao["movieId_novo"].astype(int).tolist()
    remapeadas = (ratings_clean.withColumn("movieId_original", F.col("movieId"))
                  .withColumn("movieId", F.coalesce(de_para[F.col("movieId")], F.col("movieId"))))
    ordem_copia = Window.partitionBy("userId", "movieId").orderBy(F.col("timestamp").desc(), F.col("movieId_original").asc())
    envolvidas = (remapeadas.filter(F.col("movieId").isin(ficam))
                  .withColumn("_ordem", F.row_number().over(ordem_copia)).filter(F.col("_ordem") == 1).drop("_ordem"))
    fundidas = (remapeadas.filter(~F.col("movieId").isin(ficam)).unionByName(envolvidas)
                .drop("movieId_original").cache())
    duplicadas_fusao = avaliacoes_antes_fusao - fundidas.count()
    ratings_clean.unpersist()
    ratings_clean = fundidas
    movies_clean = movies_clean.filter(~F.col("movieId").isin(mapa_fusao["movieId_antigo"].astype(int).tolist()))
    links_clean = links_clean.filter(~F.col("movieId").isin(mapa_fusao["movieId_antigo"].astype(int).tolist()))
    for nome, df in [("ratings_clean", ratings_clean), ("movies_clean", movies_clean), ("links_clean", links_clean)]:
        df.createOrReplaceTempView(nome)
print(f"\nCópias fundidas: {len(mapa_fusao)}; avaliações repetidas removidas: {duplicadas_fusao:,} "
      f"(usuários que avaliaram mais de uma cópia); avaliações: {avaliacoes_antes_fusao:,} → {avaliacoes_antes_fusao - duplicadas_fusao:,}")

# %% [markdown]
# **Leitura dos resultados.**
#
# - Títulos repetidos: 98 títulos (nome e ano) aparecem duas vezes, em 196 filmes. Em 87 deles, as cópias têm códigos TMDb diferentes: são filmes diferentes com o mesmo nome e ficam separados.
# - Mesmo código TMDb: 8 pares. Em 7, as cópias têm gêneros em comum e foram fundidas: Berlin Calling, Clockstoppers, Confessions of a Dangerous Mind, Enron, Lagaan, Seven Years Bad Luck e The Unauthorized Bash Brothers Experience. Blackout (2007) ficou separado: uma cópia é Horror|Thriller e a outra, Drama. No IMDb, as duas cópias de Blackout são filmes de anos e durações diferentes (`analises/casos_sem_tratamento.py`).
# - Sem código TMDb numa cópia: 3 pares, Saturn 3 (1980), Eros (2004) e Clear History (2013). Em cada um, o código IMDb da cópia sem TMDb não existe mais no IMDb, o da outra existe, e há gênero em comum; foram fundidos. Somam 795 avaliações, e 16 usuários tinham avaliado as duas cópias. Esses pares apareceram numa revisão, e a regra foi ampliada para eles; rodada nos 98 títulos repetidos, ela pega só esses 10 pares (os 7 de mesmo TMDb com gênero em comum e estes 3).
# - Gêneros: o filme fundido fica com os gêneros da cópia mais avaliada. A outra cópia tinha gêneros parecidos; por exemplo, em Lagaan fica Comedy|Drama|Musical|Romance e sai Adventure|Drama|Romance.
# - Avaliações: 187 avaliações eram de usuários que avaliaram as duas cópias do mesmo filme; ficou a mais recente. As avaliações passam de 25.000.095 para 24.999.908.
# - Evidência do IMDb: em 8 dos 10 pares fundidos, o código IMDb da cópia mais avaliada não existe mais no IMDb, e ela herda o da outra cópia (2.2-b): sinal de que o próprio IMDb tratou o cadastro em dobro. Nos 3 pares sem TMDb, o código apagado faz parte do critério; a evidência independente vem dos pares de mesmo TMDb.
#
# **Limitação:** a regra depende do código TMDb (ou, na falta dele, do código IMDb apagado) e dos gêneros. Duas cópias do mesmo filme sem gênero em comum ficariam separadas; em Blackout, o único caso assim, o IMDb confirma que são filmes diferentes. A regra também só compara títulos idênticos: as cópias do mesmo filme cadastradas com títulos diferentes, como as de Pokémon 3 e de Force Majeure, ficam separadas (2.1).
#
# **Consequência:** cada filme passa a ter um registro só. A fusão muda 10 filmes e 187 avaliações e usa a lista de códigos do recorte do IMDb, que é lida aqui e integrada na 2.2-b.

# %% [markdown]
# #### Gênero e ano que faltam: integração com o IMDb
#
# O gênero entra no perfil do usuário, e o ano entra no perfil revisado (3.8). No MovieLens, 5.062 filmes não têm gênero (mais 1 que só tinha IMAX e ficou sem gênero na 2.2) e 412 não têm ano no título. Os dois valores existem na realidade, só não foram registrados.
#
# A tabela `links` do próprio MovieLens traz o código IMDb de cada filme. O arquivo público do IMDb (`title.basics`) tem gênero e ano de lançamento por código. A integração das duas fontes pela chave é feita assim:
#
# - fonte: um recorte fixo do `title.basics` com os filmes do MovieLens, com o MD5 registrado, para que toda execução use os mesmos dados (o IMDb publica só a versão do dia);
# - integridade da junção: um código por filme e uma linha do IMDb por código (1:1); os filmes não encontrados são contados; títulos de TV são listados para conferência por título e ano;
# - conversão de gêneros: os 17 gêneros com o mesmo nome passam direto, `Family` vira `Children` e os gêneros que não existem no MovieLens (Biography, History, Music, Sport, Short etc.) são ignorados. Cada linha da conversão é justificada nos dois sentidos, nos filmes que têm gênero nas duas fontes;
# - preenchimento: só onde o MovieLens não tem o valor. As colunas originais ficam intactas (`genres_movielens`, `ano_titulo`), e as colunas `origem_genero` e `origem_ano` dizem de onde veio cada valor, para que qualquer análise possa excluir o que foi preenchido.

# %%
# [2.2-b] Integração com o IMDb: gênero e ano dos filmes que não os têm no MovieLens
from pyspark.sql.types import IntegerType, LongType, StringType, StructField, StructType

GENEROS_IGUAIS = ["Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir",
                  "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]
CONVERSAO_IMDB = {**{g: g for g in GENEROS_IGUAIS}, "Family": "Children"}  # os demais gêneros do IMDb são ignorados

# IMDB_RECORTE: o arquivo do IMDb escolhido na 2.2-a (recorte fixo ou versão do dia).
colunas_imdb = ["tconst", "titleType", "primaryTitle", "startYear", "genres"]
links_pd = links_clean.select("movieId", "imdbId").toPandas()
links_pd["tconst"] = "tt" + links_pd["imdbId"].astype("int64").astype(str).str.zfill(7)  # códigos de 8 dígitos ficam inteiros
# Lê em partes e guarda só os códigos ligados ao MovieLens (o arquivo inteiro do IMDb tem cerca de 13 milhões de linhas).
alvo_imdb = set(links_pd["tconst"]) | {"tt" + str(int(v)).zfill(7) for v in codigo_imdb_alternativo.values()}
imdb_pd = pd.concat(parte[parte["tconst"].isin(alvo_imdb)]
                    for parte in pd.read_csv(IMDB_RECORTE, sep="\t", usecols=colunas_imdb, dtype=str, na_values="\\N",
                                             keep_default_na=False, quoting=3, chunksize=500_000))
# Fusão (2.2-a): se o código IMDb da cópia que ficou não existe no IMDb, ela herda o código da cópia fundida.
codigos_imdb = set(imdb_pd["tconst"])
herdados = []
for fica, imdb_sai in codigo_imdb_alternativo.items():
    linha = links_pd["movieId"] == fica
    tconst_sai = "tt" + str(int(imdb_sai)).zfill(7)
    if links_pd.loc[linha, "tconst"].iloc[0] not in codigos_imdb and tconst_sai in codigos_imdb:
        links_pd.loc[linha, "imdbId"] = int(imdb_sai)
        links_pd.loc[linha, "tconst"] = tconst_sai
        herdados.append(fica)
print(f"Códigos IMDb herdados na fusão de títulos repetidos (2.2-a): {len(herdados)} de {len(codigo_imdb_alternativo)}")
imdb_pd = imdb_pd[imdb_pd["tconst"].isin(set(links_pd["tconst"]))]
print(f"IMDb: {IMDB_RECORTE.name} (MD5 {hashlib.md5(IMDB_RECORTE.read_bytes()).hexdigest()}); "
      f"{len(imdb_pd):,} títulos ligados ao MovieLens")

# Integridade da junção: 1:1 pela tabela links.
assert not links_pd["tconst"].duplicated().any(), "dois filmes do MovieLens com o mesmo código IMDb"
assert not imdb_pd["tconst"].duplicated().any(), "código repetido no IMDb"
filmes_pd = (movies_clean.select("movieId", "title", "genres").toPandas()
             .merge(links_pd[["movieId", "imdbId", "tconst"]], on="movieId", how="left")
             .merge(imdb_pd, on="tconst", how="left", suffixes=("", "_imdb"))
             .sort_values("movieId").reset_index(drop=True))
assert len(filmes_pd) == filmes_pd["movieId"].nunique()
avaliacoes_por_filme = ratings_clean.groupBy("movieId").count().toPandas().set_index("movieId")["count"]
filmes_pd["avaliacoes"] = filmes_pd["movieId"].map(avaliacoes_por_filme).fillna(0).astype(int)
nao_encontrado = filmes_pd["titleType"].isna()
digitos = filmes_pd.loc[nao_encontrado, "imdbId"].dropna().astype("int64").astype(str).str.len()
print(f"Junção 1:1 pela tabela links. Encontrados no IMDb: {(~nao_encontrado).sum():,} de {len(filmes_pd):,} filmes; "
      f"não encontrados: {nao_encontrado.sum():,} ({filmes_pd.loc[nao_encontrado, 'avaliacoes'].sum():,} avaliações; "
      f"dígitos do código: {digitos.value_counts().sort_index().to_dict()})")

# Conversão de gêneros e justificativa nos dois sentidos (filmes com gênero nas duas fontes).
def converter_imdb(texto):
    return [] if pd.isna(texto) else sorted({CONVERSAO_IMDB[g] for g in texto.split(",") if g in CONVERSAO_IMDB})

filmes_pd["generos_imdb"] = filmes_pd["genres_imdb"].map(converter_imdb)
filmes_pd["generos_ml"] = filmes_pd["genres"].map(lambda s: [] if s == "Unknown" else s.split("|"))
ambos = filmes_pd[(filmes_pd["generos_ml"].str.len() > 0) & (filmes_pd["generos_imdb"].str.len() > 0)]
linhas_conv = []
for imdb_g, ml_g in CONVERSAO_IMDB.items():
    tem_ml = ambos["generos_ml"].map(lambda s: ml_g in s)
    tem_imdb = ambos["generos_imdb"].map(lambda s: ml_g in s)
    linhas_conv.append((imdb_g, ml_g, int(tem_ml.sum()), 100 * tem_imdb[tem_ml].mean(), int(tem_imdb.sum()), 100 * tem_ml[tem_imdb].mean()))
musica = ambos["genres_imdb"].str.contains("Music") & ~ambos["genres_imdb"].str.contains("Musical")
linhas_conv.append(("Music (não convertido)", "Musical", np.nan, np.nan, int(musica.sum()),
                    100 * ambos.loc[musica, "generos_ml"].map(lambda s: "Musical" in s).mean()))
conversao = pd.DataFrame(linhas_conv, columns=["IMDb", "MovieLens", "filmes com o gênero no MovieLens",
                                               "% que o IMDb também marca", "filmes com o gênero no IMDb",
                                               "% que o MovieLens também marca"])
comum = np.array([len(set(a) & set(b)) for a, b in zip(ambos["generos_ml"], ambos["generos_imdb"])])
uniao = np.array([len(set(a) | set(b)) for a, b in zip(ambos["generos_ml"], ambos["generos_imdb"])])
print(f"\nConversão de gêneros, medida em {len(ambos):,} filmes com gênero nas duas fontes "
      f"(pelo menos um gênero em comum: {100 * (comum > 0).mean():.1f}%; mesmos gêneros: {100 * (comum == uniao).mean():.1f}%; "
      f"Jaccard médio: {(comum / uniao).mean():.3f}):")
print(conversao.sort_values("% que o MovieLens também marca", ascending=False).round(1).to_string(index=False))

# Ano: startYear do IMDb × ano do título, onde existem os dois (indicador da qualidade da chave; nada é corrigido).
filmes_pd["ano_titulo"] = filmes_pd["title"].str.strip().str.extract(r"\((\d{4})\)$")[0].astype(float)
filmes_pd["ano_imdb"] = pd.to_numeric(filmes_pd["startYear"], errors="coerce")
com_os_dois = filmes_pd[filmes_pd["ano_titulo"].notna() & filmes_pd["ano_imdb"].notna()]
diferenca = (com_os_dois["ano_imdb"] - com_os_dois["ano_titulo"]).abs()
print(f"\nAno: {len(com_os_dois):,} filmes com ano nas duas fontes; igual em {100 * (diferenca == 0).mean():.1f}%; "
      f"até 1 ano de diferença em {100 * (diferenca <= 1).mean():.1f}%; mais de 1 ano: {(diferenca > 1).sum():,}")

# Preenchimento: só onde o MovieLens não tem o valor.
sem_genero = filmes_pd["genres"] == "Unknown"
preenche_genero = sem_genero & (filmes_pd["generos_imdb"].str.len() > 0)
filmes_pd["genero_final"] = filmes_pd["genres"].where(~preenche_genero, filmes_pd["generos_imdb"].str.join("|"))
filmes_pd["origem_genero"] = np.select([~sem_genero, preenche_genero], ["MovieLens", "IMDb"], "sem gênero")
sem_ano = filmes_pd["ano_titulo"].isna()
preenche_ano = sem_ano & filmes_pd["ano_imdb"].notna()
filmes_pd["ano_final"] = filmes_pd["ano_titulo"].where(~sem_ano, filmes_pd["ano_imdb"])
filmes_pd["origem_ano"] = np.select([~sem_ano, preenche_ano], ["título", "IMDb"], "sem ano")


def resumo_origem(coluna):
    r = filmes_pd.groupby(coluna).agg(filmes=("movieId", "size"), avaliacoes=("avaliacoes", "sum"))
    r["%_filmes"] = 100 * r["filmes"] / r["filmes"].sum()
    r["%_avaliacoes"] = 100 * r["avaliacoes"] / r["avaliacoes"].sum()
    return r


print(f"\nOrigem do gênero (denominadores: {len(filmes_pd):,} filmes e {int(filmes_pd['avaliacoes'].sum()):,} avaliações):")
print(resumo_origem("origem_genero").round(3).to_string())
print(f"Filmes com gênero do IMDb: {preenche_genero.sum():,}; continuam sem gênero: {(sem_genero & ~preenche_genero).sum():,} "
      f"(com 5 ou mais avaliações: {(sem_genero & ~preenche_genero & (filmes_pd['avaliacoes'] >= 5)).sum():,})")
so_imax_pd = filmes_pd[filmes_pd["movieId"].isin(ids_so_imax)]
print(f"Filmes que só tinham IMAX (2.2) com gênero do IMDb: {int(preenche_genero[so_imax_pd.index].sum())} de {len(so_imax_pd)}",
      so_imax_pd[["movieId", "title", "genero_final"]].to_dict("records"))
print("\nOrigem do ano:")
print(resumo_origem("origem_ano").round(3).to_string())
print("\nTipo do título no IMDb dos filmes sem gênero no MovieLens:",
      filmes_pd.loc[sem_genero, "titleType"].fillna("não encontrado").value_counts().to_dict())
tv = filmes_pd[preenche_genero & filmes_pd["titleType"].isin(["tvEpisode", "tvMiniSeries", "tvSeries"])]
print(f"Amostra dos episódios e séries preenchidos ({len(tv):,}), para conferir título e ano à mão:")
print(tv.sort_values("avaliacoes", ascending=False)[["movieId", "title", "primaryTitle", "startYear", "titleType", "genero_final"]]
      .head(8).to_string(index=False))

# Por origem: o IMDb lista no máximo 3 gêneros, então os filmes preenchidos tendem a ter menos gêneros.
por_origem = []
for origem in ["MovieLens", "IMDb"]:
    gs = filmes_pd.loc[filmes_pd["origem_genero"] == origem, "genero_final"].str.split("|")
    por_origem.append((origem, len(gs), gs.str.len().mean(), 100 * gs.map(lambda s: "Thriller" in s).mean(),
                       100 * gs.map(lambda s: "Musical" in s).mean(), 100 * gs.map(lambda s: "Drama" in s).mean()))
print("\nGêneros por filme, por origem:")
print(pd.DataFrame(por_origem, columns=["origem", "filmes", "gêneros por filme", "% Thriller", "% Musical", "% Drama"])
      .round(2).to_string(index=False))

# Atualiza movies_clean: `genres` passa a ser o gênero final; as colunas originais ficam ao lado.
esquema = StructType([StructField("movieId", LongType()), StructField("genero_final", StringType()),
                      StructField("origem_genero", StringType()), StructField("ano_titulo", IntegerType()),
                      StructField("ano", IntegerType()), StructField("origem_ano", StringType())])
inteiro = lambda v: None if pd.isna(v) else int(v)
registros = [(int(r.movieId), r.genero_final, r.origem_genero, inteiro(r.ano_titulo), inteiro(r.ano_final), r.origem_ano)
             for r in filmes_pd.itertuples()]
preenchimento = spark.createDataFrame(registros, esquema)
movies_clean = (movies_clean.withColumnRenamed("genres", "genres_movielens")
    .join(F.broadcast(preenchimento), "movieId", "left")
    .withColumnRenamed("genero_final", "genres")
    .cache())
movies_clean.createOrReplaceTempView("movies_clean")
assert movies_clean.count() == len(filmes_pd)

fig, axes = plt.subplots(1, 2, figsize=(20, 6.5))
conv = conversao.dropna(subset=["% que o IMDb também marca"]).sort_values("% que o MovieLens também marca")
pos = np.arange(len(conv))
axes[0].barh(pos - 0.2, conv["% que o IMDb também marca"], height=0.4, color="#4682a9", label="MovieLens → IMDb")
axes[0].barh(pos + 0.2, conv["% que o MovieLens também marca"], height=0.4, color="#d18b24", label="IMDb → MovieLens")
axes[0].set_yticks(pos, conv["MovieLens"])
axes[0].set(title="Concordância do gênero nos dois sentidos (filmes com gênero nas duas fontes)", xlabel="%", xlim=(0, 100))
axes[0].legend(loc="lower right")
axes[0].grid(axis="x", alpha=.2)
preenchidos_pct = [100 * preenche_genero.sum() / sem_genero.sum(),
                   100 * filmes_pd.loc[preenche_genero, "avaliacoes"].sum() / filmes_pd.loc[sem_genero, "avaliacoes"].sum(),
                   100 * preenche_ano.sum() / sem_ano.sum(),
                   100 * filmes_pd.loc[preenche_ano, "avaliacoes"].sum() / filmes_pd.loc[sem_ano, "avaliacoes"].sum()]
rotulos = [f"filmes sem gênero ({sem_genero.sum():,})", "avaliações dos filmes sem gênero",
           f"filmes sem ano ({sem_ano.sum():,})", "avaliações dos filmes sem ano"]  # rótulos distintos: o eixo é categórico
axes[1].barh(rotulos[::-1], preenchidos_pct[::-1], color=["#d18b24", "#d18b24", "#7a9e7e", "#7a9e7e"])
for i, v in enumerate(preenchidos_pct[::-1]):
    axes[1].text(v + 1, i, f"{v:.1f}%", va="center")
axes[1].set(title="Quanto o IMDb preenche", xlabel="% preenchido", xlim=(0, 110))
axes[1].grid(axis="x", alpha=.2)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Leitura dos resultados.**
#
# - Junção: a ligação pela tabela `links` é 1:1. Depois da fusão da 2.2-a, o IMDb encontra 62.293 dos 62.413 filmes; os 120 não encontrados (11.626 avaliações) têm códigos ausentes do arquivo do IMDb, e só 15 deles estão entre os filmes sem gênero. Em 8 das 10 cópias que ficaram na fusão, o código IMDb não existia mais e foi herdado da cópia fundida.
# - Conversão de gêneros: nos 57.099 filmes com gênero nas duas fontes, 97,7% têm pelo menos um gênero em comum (conjuntos idênticos: 46,9%; Jaccard médio 0,719).
#   - Concordância alta nos dois sentidos: Animation e Documentary (96% ou mais), Horror, Comedy e Drama (de 79% a 94%).
#   - Concordância baixa: dos filmes que o IMDb marca com Musical, Mystery e Film-Noir, o MovieLens também marca só 43%, 48% e 45% (no outro sentido, 48%, 67% e 73%). Dos filmes que o MovieLens marca, os gêneros que o IMDb menos repete são Musical (48%), Thriller (54%) e War (58%). As duas fontes não usam esses rótulos do mesmo jeito.
#   - `Music` não vira Musical: só 15,4% desses filmes são Musical no MovieLens.
# - Ano: nos 61.879 filmes com ano nas duas fontes, o ano é igual em 92,8% e difere em até 1 ano em 99,0%. Os 644 com diferença maior ficam como indicador da qualidade da chave; nada é corrigido.
# - Gênero preenchido: 4.823 dos 5.063 filmes sem gênero (os 5.062 sem gênero no MovieLens e o único que só tinha IMAX) recebem o gênero do IMDb (25.248 avaliações, 0,10% do total). O filme que só tinha IMAX, Encounter in the Third Dimension (1999), recebe Adventure, Comedy e Drama. Continuam sem gênero 240 filmes (1.406 avaliações, 0,006%), dos quais só 55 têm 5 ou mais avaliações; eles são excluídos em 2.2-d.
# - Ano preenchido: o IMDb dá o ano de 409 dos 412 filmes sem ano no título (11.747 avaliações); 3 filmes, com 2 avaliações, continuam sem ano.
# - Tipos de título: dos filmes sem gênero no MovieLens, 3.684 são longas no IMDb, 629 são curtas, 586 são títulos de TV (383 filmes para a TV) e 149 são vídeos. A saída mostra os 8 episódios e séries preenchidos mais avaliados: o título bate com o catálogo e, onde o MovieLens tem ano (Death Note, 2006; The Hunt for the Tiger, 1980), o ano também (Cosmos, The OA, 13 Reasons Why e Death Note são séries); em The Adventures of Sherlock Holmes and Doctor Watson, o código aponta para um episódio da série.
# - Por origem: os filmes preenchidos têm 1,78 gênero por filme, contra 1,87 dos que já tinham gênero. Têm menos Thriller (7,4% contra 15,1%), mais Drama (52,5% contra 44,6%) e mais Musical (3,1% contra 1,8%). O IMDb usa menos Thriller e lista no máximo três gêneros, como a concordância já indicava.
# - Conferência da chave: um código errado na tabela `links` traria o gênero de outro título. A chave foi conferida por código em todos os filmes, fora do notebook (`analises/chave_imdb.py`, resultados em `analises/resultados_chave_imdb.txt`). Nos 57.100 filmes com gênero nas duas fontes (medição feita antes da fusão da 2.2-a e sem o filme que só tinha IMAX), a concordância é de 97,7% com a chave verdadeira e de 40,0% com uma chave sorteada, e continua perto de 97% quando o título difere (traduções, como Hachi-ko e The Story of Hachikō) ou quando o título é curta, série ou episódio. Nenhum filme é excluído.
# - Margem de erro: supondo que uma chave errada concorde como uma chave sorteada, e tomando como controle os filmes que entraram no catálogo na mesma época dos preenchidos (movieId acima de 131.262), cerca de 5,0% dos filmes preenchidos (cerca de 240 dos 4.822 da medição, que não são os 240 excluídos em 2.2-d) e 5,4% das suas avaliações (1.359 de 25.221; 0,0054% do total) e cerca de 56 dos 409 anos preenchidos (até 94) podem vir de uma chave errada. No usuário mais exposto, os filmes preenchidos são 10,7% das avaliações; 10,7% × 5,4% dá cerca de 0,6 ponto percentual com gênero possivelmente errado. A conta também supõe que uma chave certa sempre concorda. As duas suposições puxam em sentidos opostos: uma chave errada pode concordar mais que uma sorteada (títulos parecidos), o que faria a margem real ser maior, e uma chave certa às vezes discorda, o que a faria ser menor.
#
# **Limitação:** a concordância mede o quanto as duas fontes rotulam do mesmo jeito, não qual delas está certa. O IMDb atualiza seus gêneros com o tempo; por isso o recorte usado fica identificado pelo MD5. A conferência automática não detecta um homônimo sem ano: o código de Black Mirror aponta para um curta de 2011 com o mesmo nome, e não para a série (esse filme não recebeu gênero, porque o único gênero do curta no IMDb é Short).
#
# **Consequência:** o IMDb reduz `Unknown` de 26.654 para 1.406 avaliações; esses 240 filmes não têm tratamento automático e são excluídos em 2.2-d, e `Unknown` deixa de existir. As colunas `origem_genero` e `origem_ano` permitem executar P1 com e sem os valores preenchidos. Num perfil, um filme preenchido entra como qualquer outro: no vetor base (3.1), cada avaliação conta uma vez em cada gênero do filme; no vetor revisado (3.8), o peso de cada avaliação é dividido entre os gêneros do filme.

# %% [markdown]
# #### O gênero previsto pelo público: kNN
#
# A integração resolve quase todos os filmes sem gênero, mas não usa o comportamento dos usuários. Esta célula mede se o próprio MovieLens contém a informação de gênero: o gênero de um filme é previsto a partir de quem o avaliou, e a previsão é validada de duas formas.
#
# - Atributos do filme: a média do perfil de gêneros dos seus avaliadores, calculada sem o próprio filme (para o gênero dele não vazar), dividida pela média geral (lift) e padronizada. Só os gêneros originais do MovieLens são usados como resposta.
# - kNN (k = 15): os 15 filmes com o público mais parecido votam; cada vizinho vota em todos os seus gêneros; em empate, vence o gênero com mais filmes no catálogo de treino.
# - Acerto: cada método prevê um único gênero (o mais votado), e a previsão conta como acerto quando esse gênero está entre os gêneros do filme. Como um filme tem em média quase dois gêneros, o acerto mede se o método encontra um dos gêneros do filme, não todos.
# - Comparações: chutar Drama (a moda), a contagem dos gêneros vistos pelo público sem peso e com peso 1/√N (N = filmes do gênero no catálogo de treino) e o Naive Bayes. O erro do Naive Bayes é a taxa de ruído de referência: mostra quanto um classificador simples não consegue explicar com a mesma informação; um método mais elaborado só compensa se errar menos que isso.
# - Validação interna, por faixa de avaliadores: validação cruzada de 5 partes nos filmes com gênero e pelo menos 10 avaliadores; cada uma das 5 partes também testa todos os filmes com menos de 10 avaliadores, que nunca entram no treino. Assim todas as faixas têm média e desvio-padrão.
# - Critério, fixado antes da execução com os dados reais: o kNN só é considerado útil numa faixa se acertar pelo menos 10 pontos percentuais a mais que chutar Drama. O valor de 10 pontos foi fixado antes desta medição; aplicá-lo por faixa foi decidido depois de uma medição exploratória (`analises/`). O código calcula o mínimo de avaliadores: a menor faixa a partir da qual todas as faixas superiores passam.
# - Validação externa: nos próprios filmes sem gênero no MovieLens, a previsão é comparada com o gênero que veio do IMDb. Isso mede concordância com o IMDb, não a verdade.
#
# Como o IMDb já preenche quase todos os filmes sem gênero, o kNN não é usado para preencher: ele mede, com os dados de comportamento, se o gênero vindo do IMDb é coerente com o público do filme, nas faixas com 5 ou mais avaliadores.

# %%
# [2.2-c] kNN: gênero previsto pelo público do filme, validado por faixa de avaliadores e contra o IMDb
from sklearn.model_selection import KFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

K_VIZINHOS = 15
GANHO_MINIMO = 10  # p.p. acima de chutar Drama
FAIXAS_AVALIADORES = [(1, 2), (3, 4), (5, 9), (10, 49), (50, None)]
rotulo_faixa = lambda a, b: f"{a}+" if b is None else f"{a}–{b}"
na_faixa = lambda n, a, b: (n >= a) & (n <= (np.inf if b is None else b))
generos_reais = sorted(r["genre"] for r in movies_clean.select(F.explode(F.split("genres_movielens", r"\|")).alias("genre"))
                       .distinct().collect() if r["genre"] != "Unknown")
cols_g = ["g_" + g.lower().replace("-", "_") for g in generos_reais]

# Perfil do público de cada filme: média dos perfis dos avaliadores (sem o próprio filme) e soma das avaliações por gênero.
filmes_vetor = (movies_clean.select("movieId", F.split("genres_movielens", r"\|").alias("gs"))
    .withColumn("conhecido", F.when(F.array_contains("gs", "Unknown"), 0).otherwise(1))
    .withColumn("k", F.size("gs"))
    .select("movieId", "conhecido",
            *[F.when(F.array_contains("gs", g), 1.0 / F.col("k")).otherwise(0.0).alias(c) for g, c in zip(generos_reais, cols_g)]))
avaliacoes_vetor = ratings_clean.select("userId", "movieId").join(F.broadcast(filmes_vetor), "movieId")
totais_usuario = avaliacoes_vetor.groupBy("userId").agg(F.sum("conhecido").alias("n_conhecidos"),
                                                        *[F.sum(c).alias("u_" + c) for c in cols_g])
denominador = F.col("n_conhecidos") - F.col("conhecido")
publico_pd = (avaliacoes_vetor.join(totais_usuario, "userId")
    .where(denominador > 0)
    .select("movieId",
            *[F.when(denominador > 0, (F.col("u_" + c) - F.col(c)) / denominador).alias(c) for c in cols_g],
            *[(F.col("u_" + c) - F.col(c)).alias("s_" + c) for c in cols_g])
    .groupBy("movieId").agg(F.count("*").alias("n_avaliadores"), *[F.avg(c).alias(c) for c in cols_g],
                            *[F.sum("s_" + c).alias("s_" + c) for c in cols_g])
    .join(movies_clean.select("movieId", "title", "genres_movielens", "genres", "origem_genero"), "movieId")
    .orderBy("movieId")  # ordem fixa: os sorteios dão o mesmo resultado em qualquer máquina
    .toPandas())
conhecido = (publico_pd["genres_movielens"] != "Unknown").to_numpy()
n_aval = publico_pd["n_avaliadores"].to_numpy()
binarizador = MultiLabelBinarizer(classes=generos_reais)
Y = binarizador.fit_transform([s.split("|") if k else [] for s, k in zip(publico_pd["genres_movielens"], conhecido)])
P = publico_pd[cols_g].to_numpy()
S = publico_pd[["s_" + c for c in cols_g]].to_numpy()
pos_drama = generos_reais.index("Drama")
base = np.where(conhecido & (n_aval >= 10))[0]
pequenos = np.where(conhecido & (n_aval < 10))[0]
print(f"Filmes com gênero no MovieLens e público conhecido: {conhecido.sum():,} ({len(base):,} com 10 ou mais avaliadores)")


def atributos(treino):
    """Lift do perfil do público em relação à média dos filmes de treino, padronizado no treino."""
    lift = P / P[treino].mean(axis=0)
    return StandardScaler().fit(lift[treino]).transform(lift)


def votar(X, treino, alvo):
    """Os K_VIZINHOS filmes de treino mais parecidos votam em todos os seus gêneros."""
    _, vizinhos = NearestNeighbors(n_neighbors=K_VIZINHOS).fit(X[treino]).kneighbors(X[alvo])
    votos = Y[treino][vizinhos].sum(axis=1).astype(float)
    desempate = Y[treino].sum(axis=0) / (10 * len(treino))  # empate: vence o gênero com mais filmes no treino
    return (votos + desempate).argmax(axis=1), vizinhos, votos


metodos = ["chutar Drama", "contagem sem peso", "contagem 1/√N", "Naive Bayes", f"kNN (k={K_VIZINHOS})"]
TODOS_10 = (10, None)  # todos os filmes com 10 ou mais avaliadores (só a parte de teste de cada rodada)
acertos = {(f, m): [] for f in FAIXAS_AVALIADORES + [TODOS_10] for m in metodos}
for parte_treino, parte_teste in KFold(n_splits=5, shuffle=True, random_state=42).split(base):
    treino, alvo = base[parte_treino], np.concatenate([base[parte_teste], pequenos])
    X = atributos(treino)
    N_treino = Y[treino].sum(axis=0)
    previsto = {"chutar Drama": np.full(len(alvo), pos_drama),
                "contagem sem peso": S[alvo].argmax(axis=1),
                "contagem 1/√N": (S[alvo] / np.sqrt(N_treino)).argmax(axis=1),
                "Naive Bayes": OneVsRestClassifier(GaussianNB()).fit(X[treino], Y[treino]).predict_proba(X[alvo]).argmax(axis=1),
                f"kNN (k={K_VIZINHOS})": votar(X, treino, alvo)[0]}
    for a, b in FAIXAS_AVALIADORES + [TODOS_10]:
        sel = na_faixa(n_aval[alvo], a, b)
        for m in metodos:
            acertos[((a, b), m)].append(100 * Y[alvo[sel], previsto[m][sel]].mean() if sel.any() else np.nan)

linhas_faixa = []
for a, b in FAIXAS_AVALIADORES:
    linha = {"avaliadores": rotulo_faixa(a, b), "filmes": int((conhecido & na_faixa(n_aval, a, b)).sum())}
    for m in metodos:
        v = np.array(acertos[((a, b), m)])
        linha[m] = "—" if np.isnan(v).all() else f"{v.mean():.1f} ± {v.std(ddof=1):.1f}"
    linha["kNN − chute (p.p.)"] = np.mean(acertos[((a, b), metodos[-1])]) - np.mean(acertos[((a, b), metodos[0])])
    linhas_faixa.append(linha)
validacao_faixas = pd.DataFrame(linhas_faixa)
print("\nValidação interna: acerto (%) por faixa de avaliadores, média ± desvio-padrão entre as 5 partes")
print(validacao_faixas.round(1).to_string(index=False))
acerto_10 = {m: np.mean(acertos[(TODOS_10, m)]) for m in metodos}
print(f"Filmes com 10 ou mais avaliadores: kNN {acerto_10[metodos[-1]]:.2f}%; Naive Bayes {acerto_10['Naive Bayes']:.2f}%; "
      f"chutar Drama {acerto_10['chutar Drama']:.2f}%")
print(f"Erro do Naive Bayes (taxa de ruído de referência): {100 - acerto_10['Naive Bayes']:.2f}%; "
      f"erro do kNN: {100 - acerto_10[metodos[-1]]:.2f}%")
ganhos = dict(zip(FAIXAS_AVALIADORES, validacao_faixas["kNN − chute (p.p.)"]))
avaliadas = [f for f in FAIXAS_AVALIADORES if not np.isnan(ganhos[f])]  # faixas sem filmes não entram no critério
minimo_avaliadores = next((a for i, (a, b) in enumerate(avaliadas)
                           if all(ganhos[f] >= GANHO_MINIMO for f in avaliadas[i:])), None)
print(f"Mínimo de avaliadores pelo critério (kNN ≥ chute + {GANHO_MINIMO} p.p. em todas as faixas a partir dele): "
      f"{minimo_avaliadores}")

# Validação externa: nos filmes sem gênero no MovieLens que receberam gênero do IMDb.
X = atributos(base)
externos = np.where((~conhecido) & (publico_pd["origem_genero"] == "IMDb").to_numpy())[0]
previsto_ext, vizinhos_ext, votos_ext = votar(X, base, externos)
gabarito = publico_pd.loc[externos, "genres"].str.split("|").to_numpy()
N_base = Y[base].sum(axis=0)
raiz_ext = (S[externos] / np.sqrt(N_base)).argmax(axis=1)
linhas_ext = []
for a, b in FAIXAS_AVALIADORES:
    sel = na_faixa(n_aval[externos], a, b)
    if sel.any():
        ok = lambda pred: 100 * np.mean([generos_reais[p] in g for p, g in zip(pred[sel], gabarito[sel])])
        linhas_ext.append((rotulo_faixa(a, b), int(sel.sum()), ok(np.full(len(externos), pos_drama)), ok(raiz_ext),
                           ok(previsto_ext)))
validacao_externa = pd.DataFrame(linhas_ext, columns=["avaliadores", "filmes sem gênero", "chutar Drama %", "contagem 1/√N %",
                                                      f"kNN (k={K_VIZINHOS}) %"])
print("\nValidação externa: concordância com o gênero do IMDb nos filmes sem gênero no MovieLens")
print(validacao_externa.round(1).to_string(index=False))

# Exemplo passo a passo: o filme sem gênero mais avaliado da faixa 5–9.
faixa_exemplo = na_faixa(n_aval[externos], 5, 9)
i_ex = np.where(faixa_exemplo)[0][np.argmax(n_aval[externos][faixa_exemplo])]
filme_ex = publico_pd.loc[externos[i_ex]]
viz = base[vizinhos_ext[i_ex]]
print(f"\nExemplo: {filme_ex['title']} — {filme_ex['n_avaliadores']} avaliadores; gênero no IMDb: {filme_ex['genres']}")
print("Os 15 filmes com o público mais parecido (cada um vota em todos os seus gêneros):")
print(publico_pd.loc[viz, ["title", "genres_movielens", "n_avaliadores"]].to_string(index=False))
contagem_votos = pd.Series(votos_ext[i_ex], index=generos_reais)
print("Votos:", contagem_votos[contagem_votos > 0].sort_values(ascending=False, kind="stable").astype(int).to_dict())
print(f"Previsto pelo kNN: {generos_reais[previsto_ext[i_ex]]}; está entre os gêneros do IMDb: "
      f"{generos_reais[previsto_ext[i_ex]] in filme_ex['genres'].split('|')}")

fig, axes = plt.subplots(1, 2, figsize=(20, 5.5))
rotulos = [rotulo_faixa(a, b) for a, b in FAIXAS_AVALIADORES]
for m, cor in [("chutar Drama", "#999999"), ("contagem 1/√N", "#7656a5"), (f"kNN (k={K_VIZINHOS})", "#d18b24")]:
    medias = [np.mean(acertos[(f, m)]) for f in FAIXAS_AVALIADORES]
    dps = [np.std(acertos[(f, m)], ddof=1) for f in FAIXAS_AVALIADORES]
    axes[0].errorbar(rotulos, medias, yerr=dps, marker="o", capsize=4, color=cor, label=m)
chute = [np.mean(acertos[(f, "chutar Drama")]) + GANHO_MINIMO for f in FAIXAS_AVALIADORES]
axes[0].plot(rotulos, chute, ls="--", color="crimson", label=f"chute + {GANHO_MINIMO} p.p. (critério)")
axes[0].set(title="Validação interna por faixa de avaliadores", xlabel="avaliadores do filme", ylabel="% de acerto",
            ylim=(0, 100))
axes[0].legend()
axes[0].grid(alpha=.2)
largura = 0.27
pos = np.arange(len(validacao_externa))
for k, (col, cor) in enumerate([("chutar Drama %", "#999999"), ("contagem 1/√N %", "#7656a5"),
                                (f"kNN (k={K_VIZINHOS}) %", "#d18b24")]):
    axes[1].bar(pos + (k - 1) * largura, validacao_externa[col], width=largura, color=cor, label=col.replace(" %", ""))
axes[1].set_xticks(pos, validacao_externa["avaliadores"])
axes[1].set(title="Validação externa: concordância com o IMDb nos filmes sem gênero", xlabel="avaliadores do filme",
            ylabel="%", ylim=(0, 100))
axes[1].legend()
axes[1].grid(axis="y", alpha=.2)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Leitura dos resultados.**
#
# - Validação interna: nos 24.002 filmes com gênero e pelo menos 10 avaliadores, o kNN acerta 83,3%, contra 47,3% de chutar Drama. O Naive Bayes acerta 71,1%; seu erro, de 28,9%, é a taxa de ruído de referência, e o kNN fica bem abaixo dela (erro de 16,7%). Contar os gêneros vistos pelo público ajuda menos: sem peso, acerta de 47% a 54% (3 a 6 pontos acima do chute); com peso 1/√N, de 49% a 63% (6 a 15 pontos acima), contra 24 a 40 pontos do kNN a partir de 5 avaliadores.
# - Por faixa de avaliadores: o acerto do kNN cresce com o público do filme: 38,4% com 1–2 avaliadores, 55,5% com 3–4, 67,7% com 5–9, 77,8% com 10–49 e 87,9% com 50 ou mais. O desvio-padrão entre as 5 partes fica em até 1 ponto.
#   - Pelo critério de 10 pontos acima do chute, o mínimo calculado é 3 avaliadores (3–4: 12,5 pontos acima).
#   - Com 1–2 avaliadores, o kNN fica 4,3 pontos abaixo do chute: o perfil médio de um ou dois usuários é instável demais para achar vizinhos. A contagem 1/√N, que usa os gêneros vistos diretamente, ainda fica 6,2 pontos acima do chute, longe dos 10 exigidos.
# - Validação externa: nos filmes sem gênero, a concordância do kNN com o IMDb segue a mesma ordem: 67,1% com 5–9 avaliadores, 71,4% com 10–49 e 75,0% com 50 ou mais, contra 48,9% a 58,3% do chute. Com 3–4 avaliadores, o kNN fica só 3,4 pontos acima do chute e empata com a contagem 1/√N (55,9% contra 55,6%); com 1–2, fica abaixo do chute.
# - Interna × externa: a vantagem do kNN sobre o chute é menor no teste externo (na faixa 5–9, 15,3 pontos contra 24,0 na validação interna). Os filmes sem gênero não são iguais aos que têm gênero, e o gabarito externo é outra fonte, que rotula de outro jeito.
# - Exemplo: St. Giuseppe Moscati: Doctor to the Poor (2007) tem 9 avaliadores e nenhum gênero no MovieLens. Entre os 15 filmes de público mais parecido, 13 têm Drama, e o kNN prevê Drama, que é o gênero do IMDb.
#
# **Limitação:** o critério interno aceita a faixa 3–4, mas o teste externo mostra que ali o ganho é pequeno. A faixa 5–9 é a primeira que passa nos dois testes pela estimativa pontual; no teste externo ela tem 425 filmes, e uma proporção medida nesse número de filmes varia alguns pontos de uma amostra para outra. Nas faixas abaixo de 10 avaliadores, as 5 partes testam os mesmos filmes, e o desvio-padrão entre partes mede só a troca do treino.
#
# **Consequência:** o comportamento dos usuários contém a informação de gênero: o kNN acerta um dos gêneros de 83% dos filmes com 10 ou mais avaliadores e concorda com o IMDb nos filmes sem gênero a partir de 5 avaliadores. Como o IMDb já preenche 4.823 dos 5.063 filmes sem gênero e só 55 dos 240 restantes têm 5 ou mais avaliações, o kNN não é usado para preencher. Desses 55, 46 são curtas, população em que o kNN não supera o chute (2.2-d).

# %% [markdown]
# #### O que não tem tratamento: exclusão
#
# Depois do IMDb, alguns filmes continuam sem gênero: o IMDb não tem o código, não tem gênero para ele ou só tem gêneros que não existem no MovieLens (sobretudo `Short`). O kNN (2.2-c) também não resolve: os que têm 5 ou mais avaliadores são quase todos curtas, e nos curtas com gênero conhecido o kNN não supera o chute no gênero mais comum entre eles (Animation), como medido fora do notebook (`analises/casos_sem_tratamento.py`). Sem tratamento automático, esses filmes saem dos dados-alvo, desde que a exclusão não pese. O critério de "não pesa" foi fixado depois de ver estes filmes e vale como regra para os próximos casos:
#
# - as avaliações excluídas somam no máximo 0,1% do total;
# - nenhum usuário perde mais de 10% das suas avaliações;
# - nenhum usuário perde todas as avaliações.
#
# Os filmes sem gênero e sem nenhuma avaliação também saem. Eles não entram em perfil nenhum; a razão é de código: sem eles, `Unknown` deixa de existir, em vez de virar um atributo sempre igual a zero.

# %%
# [2.2-d] Exclusão dos filmes que continuam sem gênero
LIMITE_TOTAL_PCT, LIMITE_USUARIO_PCT = 0.1, 10.0
sem_tratamento = filmes_pd[filmes_pd["origem_genero"] == "sem gênero"].copy()
sem_tratamento["motivo"] = np.select(
    [sem_tratamento["titleType"].isna(), sem_tratamento["genres_imdb"].isna()],
    ["código ausente do IMDb", "IMDb sem gênero"], "só gêneros que não existem no MovieLens")
print(f"Filmes excluídos (sem gênero): {len(sem_tratamento):,}")
print(sem_tratamento.groupby("motivo").agg(filmes=("movieId", "size"), avaliacoes=("avaliacoes", "sum")).to_string())
so_fora = sem_tratamento["motivo"] == "só gêneros que não existem no MovieLens"
print("Gêneros do IMDb mais comuns entre os que só têm gêneros fora do MovieLens:",
      sem_tratamento.loc[so_fora, "genres_imdb"].value_counts().head(5).to_dict())
print("Tipo no IMDb dos que têm 5 ou mais avaliações:",
      sem_tratamento.loc[sem_tratamento["avaliacoes"] >= 5, "titleType"].fillna("código ausente").value_counts().to_dict())

ids_excluidos = spark.createDataFrame(pd.DataFrame({"movieId": sem_tratamento["movieId"].astype("int64")}))
por_usuario = (ratings_clean.join(F.broadcast(ids_excluidos.withColumn("excluida", F.lit(1))), "movieId", "left")
               .groupBy("userId").agg(F.count("*").alias("total"), F.sum(F.coalesce("excluida", F.lit(0))).alias("excluidas"))
               .toPandas())
avaliacoes_antes_exclusao = int(por_usuario["total"].sum())
avaliacoes_excluidas = int(por_usuario["excluidas"].sum())
afetados = por_usuario[por_usuario["excluidas"] > 0]
pct_total = 100 * avaliacoes_excluidas / avaliacoes_antes_exclusao
pct_usuario = 100 * (afetados["excluidas"] / afetados["total"]).max() if len(afetados) else 0.0
perdem_tudo = int((afetados["excluidas"] == afetados["total"]).sum())
print(f"\nAvaliações excluídas: {avaliacoes_excluidas:,} de {avaliacoes_antes_exclusao:,} ({pct_total:.4f}%; limite {LIMITE_TOTAL_PCT}%)")
print(f"Usuários afetados: {len(afetados):,} de {len(por_usuario):,}; maior fração das avaliações de um usuário: "
      f"{pct_usuario:.1f}% (limite {LIMITE_USUARIO_PCT:.0f}%); usuários que perderiam todas: {perdem_tudo}")
nao_pesa = pct_total <= LIMITE_TOTAL_PCT and pct_usuario <= LIMITE_USUARIO_PCT and perdem_tudo == 0
print(f"Critério de 'não pesa' atendido: {nao_pesa}")
assert nao_pesa, "a exclusão pesa: os filmes sem gênero precisam de outra decisão"

excluidas = ratings_clean.join(F.broadcast(ids_excluidos), "movieId", "left_anti").cache()
assert excluidas.count() == avaliacoes_antes_exclusao - avaliacoes_excluidas
ratings_clean.unpersist()
ratings_clean = excluidas
movies_clean = movies_clean.filter(F.col("origem_genero") != "sem gênero")
for nome, df in [("ratings_clean", ratings_clean), ("movies_clean", movies_clean)]:
    df.createOrReplaceTempView(nome)
restantes = por_usuario["total"] - por_usuario["excluidas"]
print(f"Depois da limpeza (2.2-a e 2.2-d): {int(restantes.sum()):,} avaliações, {movies_clean.count():,} filmes no catálogo; "
      f"usuários com menos de 20 avaliações: {int((restantes < 20).sum())} (mínimo: {int(restantes.min())})")
assert movies_clean.filter(F.col("genres") == "Unknown").limit(1).count() == 0

# %% [markdown]
# **Leitura dos resultados.**
#
# - Quem sai: 240 filmes, com 1.406 avaliações. No IMDb, 209 só têm gêneros que não existem no MovieLens (145 só `Short` e 26 só `Music`), 16 não têm gênero e 15 têm código ausente. Dos 55 com 5 ou mais avaliações, 46 são curtas.
# - Por que o kNN não resolve: nos 1.100 curtas com gênero no MovieLens e 5 ou mais avaliadores, o kNN acerta 51,0%, e chutar o gênero mais comum entre os curtas (Animation) acerta 52,7%; na faixa 5–9, 41,2% contra 53,1%; na faixa 10–49, o kNN fica 7,8 pontos acima (56,2% contra 48,4%), abaixo dos 10 pontos exigidos pelo critério da 2.2-c (`analises/resultados_casos_sem_tratamento.txt`). A validação da 2.2-c foi feita em filmes com gênero, quase todos longas, e não vale para essa população.
# - Peso: as avaliações excluídas são 0,0056% do total; 823 usuários perdem alguma avaliação, no máximo 5,0% das suas, e nenhum perde todas. O critério de "não pesa" é atendido.
# - Depois da limpeza: 24.998.502 avaliações e 62.173 filmes no catálogo. Um usuário fica com 19 avaliações; os outros continuam com pelo menos 20.
# - Black Mirror sai junto com os demais: o código IMDb dele aponta para um curta homônimo (2.2-b), cujo único gênero é `Short`.
# - Preencher em vez de excluir: fora do notebook (`analises/preencher_genero_distribuicao.py`), nos 2.127 curtas com gênero conhecido, o gênero foi escondido e preenchido de cinco formas, entre elas a contagem 1/√N e versões fracionárias que espalham o filme por vários gêneros. Nenhuma superou deixar o gênero de fora: o erro médio no perfil do usuário vai de 0,99 a 1,32 ponto percentual, contra 0,98 sem o gênero, e a distribuição de gêneros preenchida fica de 50 a 88 pontos longe da verdadeira (a 1/√N com o gênero mais votado é a mais distante). Nos 119 títulos com gênero conhecido no MovieLens que, no IMDb, só têm gêneros fora dele, a 1/√N com o mais votado (0,226) e a distribuição do catálogo (0,287) erram um pouco menos no perfil que deixar sem gênero (0,293), mas as distribuições preenchidas por elas ficam a 63 e 33 pontos da verdadeira.
# - Custo para a P2: excluídos, esses filmes não podem ser sugeridos na P2, em que o item é o filme. O custo é pequeno (`analises/custo_p2_excluidos.py`, resultados em `analises/resultados_custo_p2_excluidos.txt`): 127 dos 240 não têm nenhuma avaliação positiva (nota 4,0 ou mais), só 12 têm 5 ou mais, e só Black Mirror (382 positivas) passa do suporte de 0,1% dos usuários (163); com suportes menores, também Beastie Boys: Sabotage (50 positivas). Na P2 executada, o suporte é de 2% (3.247 usuários na população e no mínimo 423 dentro de um grupo; 5.3 e 5.4): nenhum dos 240 filmes chegaria a ser frequente, nem Black Mirror. Para comparar, só 5.530 dos 62.423 filmes do catálogo chegam ao suporte de 0,1%: o que limita os filmes que podem ser sugeridos é a cauda longa, e não o gênero. A exclusão vale para todo o trabalho, inclusive a P2, para que o tratamento dos dados seja um só.
#
# **Limitação:** a exclusão tem direção conhecida: saem sobretudo títulos que, no IMDb, só têm `Short` (145) ou `Music` (26), e títulos sem código no IMDb (15). O efeito no perfil é pequeno, porque esses filmes somam no máximo 5% das avaliações de um usuário.
#
# **Consequência:** `Unknown` deixa de existir. Com o IMAX fora (2.2), o perfil de 3.1 passa a ter 18 gêneros, e P1 não depende de um atributo que registrava falta de informação, e não preferência.

# %% [markdown]
# ### 2.3 Integração das tabelas
#
# Avaliações e filmes são integrados pela chave `movieId`. A junção deve preservar uma linha por avaliação. A expansão por gênero multiplica linhas de forma esperada e só é usada nas análises por gênero.

# %%
# [2.3-a] Comparação entre dados-alvo e dados tratados; liberação do cache da seleção
linhas_removidas = total_avaliacoes - ratings_clean.count()
print(f"Avaliações removidas na limpeza: {linhas_removidas:,} ({100 * linhas_removidas / total_avaliacoes:.4f}% dos dados-alvo): "
      f"{duplicadas_fusao:,} repetidas na fusão de títulos (2.2-a) e {avaliacoes_excluidas:,} de filmes sem gênero (2.2-d)")
assert linhas_removidas == duplicadas_fusao + avaliacoes_excluidas
print("Os resultados de 1.5–1.8 descrevem os dados-alvo; 2.6 mostra o que muda nos dados tratados.")
_ = ratings_sel.unpersist()  # ratings_clean já está materializado em cache (2.2-d)

# %%
# [2.3-b] Integração: joins no grão esperado e expansão por gênero
movie_genres = (
    movies_clean
    .withColumn("genre", F.explode(F.split(F.col("genres"), r"\|")))
    .select("movieId", "title", "genre")
)

ratings_movies = ratings_clean.join(
    movies_clean.select("movieId", "title", "genres"),
    on="movieId",
    how="inner",
)

ratings_genres = ratings_clean.join(
    movie_genres,
    on="movieId",
    how="inner",
)

movie_genres.createOrReplaceTempView("movie_genres")
ratings_movies.createOrReplaceTempView("ratings_movies")
ratings_genres.createOrReplaceTempView("ratings_genres")

linhas_ratings = ratings_clean.count()
linhas_ratings_movies = ratings_movies.count()
linhas_ratings_genres = ratings_genres.count()

print("Avaliações limpas:", linhas_ratings)
print("Avaliações após join com filmes:", linhas_ratings_movies)
print("Linhas após expansão por gênero:", linhas_ratings_genres)
print("Cobertura do join ratings-movies:", round(linhas_ratings_movies / linhas_ratings * 100, 4), "%")

assert linhas_ratings_movies == linhas_ratings, (
    "O join com movies alterou o grão das avaliações. Verifique chaves órfãs ou duplicadas."
)

print("Views derivadas criadas: movie_genres, ratings_movies e ratings_genres")

# %%
# [2.3-c] Verificações finais do pré-processamento
contagens_finais = spark.createDataFrame([
    ("usuários com avaliações", ratings_clean.select("userId").distinct().count()),
    ("filmes avaliados", ratings_clean.select("movieId").distinct().count()),
    ("filmes no catálogo", movies_clean.select("movieId").distinct().count()),
    ("gêneros", movie_genres.select("genre").distinct().count()),
], ["medida", "valor"])

contagens_finais.show(truncate=False)

assert ratings_clean.filter(
    F.col("userId").isNull()
    | F.col("movieId").isNull()
    | (~F.col("rating").isin(*VALID_RATINGS))
).limit(1).count() == 0

assert movies_clean.groupBy("movieId").count().filter(F.col("count") > 1).limit(1).count() == 0

print("Verificações concluídas: dados limpos, notas válidas e joins no grão esperado.")

# %% [markdown]
# **Leitura dos resultados.** A limpeza tira 1.593 avaliações (0,0064% dos dados-alvo): 187 repetidas na fusão de títulos e 1.406 de filmes sem gênero. A junção avaliação × filme preserva as 24.998.502 avaliações (cobertura de 100%), e a expansão por gênero gera 66.772.379 linhas, 2,67 gêneros por avaliação. Restam 162.541 usuários, 58.804 filmes avaliados, 62.173 no catálogo e 18 gêneros.

# %% [markdown]
# ### 2.4 Amostragem
#
# As medidas descritivas das seções 1 e 2 (contagens, proporções, médias, quantis, correlações e testes) usam a base completa. As amostras do trabalho têm dois papéis: desenhar gráficos que ficariam pesados com 25 milhões de pontos e calcular medidas que exigem todos os pares de distância entre usuários.
#
# | Onde | Amostra | Para quê |
# |---|---|---|
# | 1.5 | cerca de 100 mil avaliações, sorteadas por hash de `userId` e `movieId` (semente 42) | boxplot e violin |
# | 1.8 | 3.000 usuários (semente 42) | matriz de dispersão |
# | 2.5 | 500 usuários sorteados × os 300 filmes mais avaliados | efeito da imputação |
# | 3.4 e 3.5 | 5.000 usuários (D2), 5 amostras de 2.000 (ρ-score), 2.000 (distâncias) e 10.000 (MLE), com sementes fixas | dimensionalidade e concentração de distâncias |
# | 3.5-c | 5 amostras de 2.000 usuários por público, estratificadas por quintil de atividade | dimensão local por gênero |
# | 3.6 | 3.000 usuários (t-SNE), 500 (MDS) e 100 (coordenadas paralelas) | visualização |
# | 3.7 | 10 repetições de 1.000 pontos | estatística de Hopkins |
# | 3.9 | consultas sorteadas | tempo das buscas |
# | 4.1 a 4.3 | 5.000 usuários (semente 42) | silhueta, hierárquico, DBSCAN e teste de Monte Carlo |
# | 5.2 e 5.7 | 20% das positivas de cada usuário para o teste; 1.000 reamostragens de usuários (bootstrap) | avaliação da recomendação e IC das diferenças |
#
# Quando há mais de uma amostra (ρ-score, 3.5-c, Hopkins), a variação entre elas é mostrada; em D2, a sensibilidade à semente aparece em 3.4. A célula abaixo confere a representatividade da amostra de notas da 1.5 (proporções e momentos) e da amostra de 3.000 usuários da 1.8 (distribuição dos atributos).

# %%
# [2.4] Representatividade das amostras usadas nos gráficos
populacao_pct = rating_distribution.select("rating", "proporcao_pct").toPandas().set_index("rating")["proporcao_pct"]
amostra_pct = amostra_pd["rating"].value_counts(normalize=True).mul(100).reindex(populacao_pct.index, fill_value=0)
comparacao_notas = pd.DataFrame({"populacao_%": populacao_pct, "amostra_%": amostra_pct.round(4)})
comparacao_notas["diferenca_pp"] = (comparacao_notas["amostra_%"] - comparacao_notas["populacao_%"]).round(4)
print(f"Amostra de notas: n={len(amostra_pd):,} (aleatória simples por hash de userId e movieId, semente 42)")
print(comparacao_notas.to_string())
print(f"Média: população={estatisticas_notas['media']:.4f}; amostra={amostra_pd['rating'].mean():.4f}")
print(f"DP: população={estatisticas_notas['desvio_padrao']:.4f}; amostra={amostra_pd['rating'].std(ddof=1):.4f}")
print(f"Maior diferença absoluta de proporção: {comparacao_notas['diferenca_pp'].abs().max():.4f} ponto percentual")

comparacao_usuarios = pd.DataFrame({
    "media_populacao": usuarios_pd[cols_grafico].mean(),
    "media_amostra": amostra_scatter.mean(),
    "dp_populacao": usuarios_pd[cols_grafico].std(ddof=1),
    "dp_amostra": amostra_scatter.std(ddof=1),
}).round(4)
print(f"Usuários: população n={len(usuarios_pd):,}; amostra da matriz de dispersão n={len(amostra_scatter):,}")
print(comparacao_usuarios.to_string())

# Testes de aderência. H0: a amostra vem da população. Como o sorteio é aleatório, H0 é verdadeira por construção;
# os testes conferem o sorteio (um p muito baixo indicaria erro no sorteio).
observadas = amostra_pd["rating"].value_counts().reindex(populacao_pct.index, fill_value=0).to_numpy()
esperadas = populacao_pct.to_numpy() / 100 * len(amostra_pd)
qui2_aderencia, p_aderencia = stats.chisquare(observadas, esperadas * observadas.sum() / esperadas.sum())
print(f"\nQui-quadrado de aderência das notas (10 valores): χ² = {qui2_aderencia:.2f}; gl = {len(observadas) - 1}; "
      f"p = {p_aderencia:.3f}")
linhas_ks = [(c, *stats.ks_2samp(amostra_scatter[c], usuarios_pd[c])) for c in cols_grafico]
print("Kolmogorov-Smirnov, amostra de usuários × todos os usuários (D e p por atributo):")
print(pd.DataFrame(linhas_ks, columns=["atributo", "D", "p"]).round(4).to_string(index=False))

# %% [markdown]
# **Leitura dos resultados.**
#
# - Amostra de notas: as 100.065 notas diferem da população em no máximo 0,18 ponto percentual (nota 4,5). A média é 3,5332, contra 3,5339, e o desvio-padrão é 1,0614, contra 1,0607.
# - Amostra de usuários: nos 3.000 usuários, médias e desvios ficam próximos dos da população (por exemplo, `nota_media` 3,6786 contra 3,6792).
#
# - Testes de aderência: nas notas, χ² = 9,03 com 9 graus de liberdade (p = 0,434); nos 6 atributos da amostra de usuários, o Kolmogorov-Smirnov dá D de 0,015 a 0,021 (p de 0,165 a 0,515). Nenhum teste rejeita que as amostras venham da população, como se espera de um sorteio aleatório. Como a amostra está contida na população, o KS é conservador.
#
# As duas amostras conferidas são representativas para os gráficos em que foram usadas.

# %% [markdown]
# ### 2.5 Valores ausentes
#
# A tabela de avaliações não tem nulos (2.1). Os ausentes relevantes são as combinações usuário × filme sem avaliação: um ausente estrutural, porque o usuário só avalia o que viu. A célula mede a esparsidade dessa matriz e testa, num recorte de 500 usuários sorteados e dos 300 filmes mais avaliados, a alternativa de substituir os ausentes pela média da categoria (o primeiro gênero listado do filme: o MovieLens não marca um gênero principal e lista os gêneros quase sempre em ordem alfabética) ou pela média do filme. O efeito é medido no desvio-padrão das notas e na correlação entre usuários, comparada à correlação calculada só nos filmes que os dois avaliaram.

# %%
# [2.5] Valores ausentes: esparsidade da matriz usuário × filme e efeito de imputar pela média
n_usuarios_av = ratings_clean.select("userId").distinct().count()
n_filmes_av = ratings_clean.select("movieId").distinct().count()
celulas_matriz = n_usuarios_av * n_filmes_av
densidade = linhas_ratings / celulas_matriz
print(f"Matriz usuário × filme: {n_usuarios_av:,} usuários × {n_filmes_av:,} filmes avaliados = {celulas_matriz:,} células")
print(f"Células com nota: {linhas_ratings:,} ({100 * densidade:.4f}%); "
      f"sem nota: {celulas_matriz - linhas_ratings:,} ({100 * (1 - densidade):.4f}%)")
avaliacoes_por_usuario = ratings_clean.groupBy("userId").count().toPandas()["count"]
cobertura_pct = 100 * avaliacoes_por_usuario / n_filmes_av
print("Porcentagem dos filmes avaliados que cada usuário avaliou (mín, Q1, mediana, Q3, máx):",
      cobertura_pct.quantile([0, .25, .5, .75, 1]).round(4).tolist())

# Recorte para medir o efeito da imputação: 500 usuários sorteados e os 300 filmes mais avaliados.
N_USUARIOS_DEMO, N_FILMES_DEMO = 500, 300
ids_usuarios = np.sort(ratings_clean.select("userId").distinct().toPandas()["userId"].to_numpy())
usuarios_demo = np.sort(np.random.default_rng(42).choice(ids_usuarios, size=N_USUARIOS_DEMO, replace=False))
filmes_demo = (ratings_clean.groupBy("movieId").count()
               .orderBy(F.desc("count"), F.asc("movieId")).limit(N_FILMES_DEMO).cache())
ordem_filmes = filmes_demo.toPandas()["movieId"].tolist()
recorte = (ratings_clean.filter(F.col("userId").isin(usuarios_demo.tolist()))
           .join(F.broadcast(filmes_demo.select("movieId")), "movieId")
           .select("userId", "movieId", "rating").toPandas())
matriz_demo = (recorte.pivot_table(index="userId", columns="movieId", values="rating")
               .reindex(index=usuarios_demo, columns=ordem_filmes))

# "Categoria" do filme = primeiro gênero listado; a média da categoria usa todas as avaliações da base.
genero_principal = movies_clean.select("movieId", F.split(F.col("genres"), r"\|").getItem(0).alias("genero_principal"))
media_categoria = (ratings_clean.join(genero_principal, "movieId")
                   .groupBy("genero_principal").agg(F.avg("rating").alias("media_categoria")))
categoria_filmes = (genero_principal.join(filmes_demo.select("movieId"), "movieId")
                    .join(media_categoria, "genero_principal").toPandas().set_index("movieId")["media_categoria"])
media_filmes_demo = (ratings_clean.join(filmes_demo.select("movieId"), "movieId").groupBy("movieId")
                     .agg(F.avg("rating").alias("media_filme")).toPandas().set_index("movieId")["media_filme"])
imputada_categoria = matriz_demo.fillna(categoria_filmes.reindex(ordem_filmes))
imputada_filme = matriz_demo.fillna(media_filmes_demo.reindex(ordem_filmes))
assert imputada_categoria.notna().all().all() and imputada_filme.notna().all().all()

observadas = matriz_demo.notna().to_numpy()
sem_nota_no_recorte = int((observadas.sum(axis=1) == 0).sum())
triangulo = np.triu_indices(N_USUARIOS_DEMO, 1)
corr_coavaliados = matriz_demo.T.corr(min_periods=10).to_numpy()[triangulo]
corr_coavaliados = corr_coavaliados[~np.isnan(corr_coavaliados)]
with np.errstate(invalid="ignore", divide="ignore"):
    corr_categoria = np.corrcoef(imputada_categoria.to_numpy())[triangulo]
    corr_filme = np.corrcoef(imputada_filme.to_numpy())[triangulo]
corr_categoria, corr_filme = corr_categoria[~np.isnan(corr_categoria)], corr_filme[~np.isnan(corr_filme)]
linhas_imputacao = [
    ("só células observadas", int(observadas.sum()), np.nanmean(matriz_demo.to_numpy()), np.nanstd(matriz_demo.to_numpy(), ddof=1),
     len(corr_coavaliados), corr_coavaliados.mean(), 100 * (corr_coavaliados > 0.9).mean()),
    ("imputação pela média da categoria", observadas.size, imputada_categoria.to_numpy().mean(), imputada_categoria.to_numpy().std(ddof=1),
     len(corr_categoria), corr_categoria.mean(), 100 * (corr_categoria > 0.9).mean()),
    ("imputação pela média do filme", observadas.size, imputada_filme.to_numpy().mean(), imputada_filme.to_numpy().std(ddof=1),
     len(corr_filme), corr_filme.mean(), 100 * (corr_filme > 0.9).mean()),
]
tabela_imputacao = pd.DataFrame(linhas_imputacao, columns=["variante", "células usadas", "média", "DP",
                                                           "pares de usuários", "Pearson médio", "% pares com r > 0,9"])
print(f"\nRecorte: {N_USUARIOS_DEMO} usuários × {N_FILMES_DEMO} filmes mais avaliados; "
      f"{100 * observadas.mean():.2f}% das células têm nota; {sem_nota_no_recorte} usuários não avaliaram nenhum desses filmes.")
print("Correlação entre usuários: só observadas = pares com pelo menos 10 filmes avaliados em comum.")
print(tabela_imputacao.round(4).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(17, 5))
histograma_media_dp(axes[0], cobertura_pct, "Porcentagem dos filmes avaliados por usuário", log_x=True,
                    rotulo_x="% dos filmes avaliados (eixo log)", rotulo_y="% dos usuários")
bordas = np.linspace(-1, 1, 41)
for valores, rotulo, cor in [(corr_coavaliados, "só filmes avaliados em comum", "#4682a9"),
                             (corr_categoria, "imputação pela média da categoria", "#b65d5d"),
                             (corr_filme, "imputação pela média do filme", "#d18b24")]:
    axes[1].hist(valores, bins=bordas, weights=np.full(len(valores), 100 / len(valores)), histtype="step", lw=1.8,
                 color=cor, label=f"{rotulo} (média {valores.mean():.2f})")
axes[1].set(title=f"Pearson entre pares de usuários no recorte ({N_USUARIOS_DEMO} × {N_FILMES_DEMO})",
            xlabel="correlação de Pearson", ylabel="% dos pares")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=.2)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Leitura dos resultados.**
#
# - Esparsidade: a matriz usuário × filme tem 9.558.060.964 células, das quais só 24.998.502 (0,26%) têm nota. O usuário mediano avaliou 0,12% dos filmes; o mais ativo, 54,6%.
# - Recorte de teste: mesmo entre os 300 filmes mais avaliados, só 17,2% das células têm nota.
# - Efeito da imputação:
#   - o DP das notas cai de 1,02 (só notas reais) para 0,45 com a média da categoria e 0,52 com a média do filme: a variação real é reduzida à metade;
#   - a correlação média entre usuários sobe de 0,12 (filmes avaliados em comum) para 0,19 com a média da categoria e 0,54 com a média do filme. Os usuários passam a parecer semelhantes porque compartilham os valores preenchidos, não porque avaliaram igual.
#
# **Limitação:** o teste usa um recorte de 500 usuários e dos filmes mais populares, onde a matriz é muito menos vazia que no total. A correlação só com notas reais usa os pares de usuários com pelo menos 10 filmes em comum, e as imputadas usam todos os pares do recorte: as três correlações não são medidas nos mesmos pares.
#
# **Consequência:** os ausentes não são preenchidos. O perfil de 3.1 usa apenas os filmes avaliados por cada usuário, que é a alternativa de ignorar os valores ausentes. Uma imputação pela média do perfil só faz sentido depois de P1, quando os segmentos existirem.

# %% [markdown]
# ### 2.6 Distribuições depois do tratamento
#
# A limpeza removeu poucas avaliações (fusão de títulos repetidos em 2.2-a e exclusão dos filmes sem gênero em 2.2-d) e mudou o gênero dos filmes preenchidos pelo IMDb. Por isso, só se repetem os testes que o tratamento pode alterar:
#
# - (a) a distribuição da nota, que deve ficar praticamente igual;
# - (b) filmes, avaliações, média e desvio-padrão por gênero, antes e depois do tratamento;
# - (c) as notas dos filmes que receberam gênero do IMDb, comparadas às do gênero inteiro;
# - (d) o qui-quadrado gênero × grupo de nota, com o V de Cramér antes e depois.
#
# Volume, tempo e correlações por filme não dependem do gênero. A década de 1.8-c usa só os filmes com ano no título (dados-alvo); o ano preenchido entra no perfil revisado (3.8). As correlações por usuário mudam só nas avaliações dos filmes preenchidos, cuja quantidade aparece em (b).

# %%
# [2.6] Distribuições depois do tratamento: o que muda com o preenchimento do gênero
from scipy import stats

# (a) Nota: poucas avaliações saíram na limpeza, então a distribuição precisa ficar praticamente igual à de 1.5.
dist_nota_tratada = ratings_clean.groupBy("rating").count().toPandas().set_index("rating")["count"].sort_index()
dist_nota_alvo = rating_distribution.select("rating", "count").toPandas().set_index("rating")["count"].sort_index()
diferenca_nota = (100 * dist_nota_tratada / dist_nota_tratada.sum() - 100 * dist_nota_alvo / dist_nota_alvo.sum()).abs()
print(f"(a) Distribuição da nota antes × depois do tratamento: {int(dist_nota_alvo.sum()):,} → {int(dist_nota_tratada.sum()):,} "
      f"avaliações; maior diferença de proporção = {diferenca_nota.max():.4f} p.p. (nota {diferenca_nota.idxmax()})")

# (b) Gêneros: filmes, avaliações, média e DP antes (dados-alvo) e depois (dados tratados).
antes = dist_generos.assign(genre=dist_generos["genre"].replace({SEM_GENERO: "Unknown"}))[
    ["genre", "filmes", "avaliacoes", "media", "dp"]].set_index("genre")
depois = (ratings_genres.groupBy("genre")
    .agg(F.count("*").alias("avaliacoes"), F.avg("rating").alias("media"), F.stddev("rating").alias("dp"))
    .join(movie_genres.groupBy("genre").agg(F.count("*").alias("filmes")), "genre", "right")
    .toPandas().fillna({"avaliacoes": 0}).set_index("genre"))
depois = depois.reindex(antes.index.union(depois.index)).fillna({"avaliacoes": 0, "filmes": 0})  # Unknown deixa de existir
comparacao_generos = antes.merge(depois, left_index=True, right_index=True, how="left", suffixes=("_antes", "_depois"))
comparacao_generos["Δ_filmes"] = comparacao_generos["filmes_depois"] - comparacao_generos["filmes_antes"]
comparacao_generos["Δ_avaliacoes"] = comparacao_generos["avaliacoes_depois"] - comparacao_generos["avaliacoes_antes"]
comparacao_generos["Δ_media"] = comparacao_generos["media_depois"] - comparacao_generos["media_antes"]
comparacao_generos = comparacao_generos.sort_values("Δ_avaliacoes", ascending=False)
print("\n(b) Gêneros antes × depois (Unknown = (no genres listed) nos dados-alvo):")
print(comparacao_generos[["filmes_antes", "filmes_depois", "Δ_filmes", "avaliacoes_antes", "avaliacoes_depois",
                          "Δ_avaliacoes", "media_antes", "media_depois", "Δ_media", "dp_antes", "dp_depois"]]
      .round(4).to_string())

# (c) Avaliações dos filmes que receberam gênero do IMDb, por gênero, comparadas às do gênero inteiro.
preenchidos_notas = (ratings_clean.join(movies_clean.filter(F.col("origem_genero") == "IMDb")
                                        .select("movieId", F.explode(F.split("genres", r"\|")).alias("genre")), "movieId")
    .groupBy("genre").agg(F.countDistinct("movieId").alias("filmes"), F.count("*").alias("avaliacoes"),
                          F.avg("rating").alias("media_preenchidos"), F.stddev("rating").alias("dp_preenchidos")).toPandas())
if len(preenchidos_notas):
    preenchidos_notas = preenchidos_notas.merge(depois[["media", "avaliacoes"]].rename(
        columns={"media": "media_do_genero", "avaliacoes": "avaliacoes_do_genero"}), left_on="genre", right_index=True)
    preenchidos_notas["%_das_avaliacoes_do_genero"] = 100 * preenchidos_notas["avaliacoes"] / preenchidos_notas["avaliacoes_do_genero"]
    print("\n(c) Notas dos filmes que receberam gênero do IMDb, comparadas à média do gênero:")
    print(preenchidos_notas.drop(columns="avaliacoes_do_genero").sort_values("avaliacoes", ascending=False)
          .round(3).to_string(index=False))

# (d) Gênero × grupo de nota: mesmo qui-quadrado e V de Cramér de 1.8-d, agora nos dados tratados.
contagens_tratadas = (ratings_genres.withColumn("grupo_nota", F.ceil("rating").cast("int"))
    .groupBy("genre", "grupo_nota").count().toPandas()
    .pivot(index="genre", columns="grupo_nota", values="count").reindex(columns=[1, 2, 3, 4, 5]).fillna(0))
# O total por grupo de nota vem das avaliações tratadas (24.998.502), e não dos dados-alvo de 1.8-d.
total_por_grupo_tratado = (ratings_clean.withColumn("grupo_nota", F.ceil("rating").cast("int"))
    .groupBy("grupo_nota").count().toPandas().set_index("grupo_nota")["count"]
    .reindex([1, 2, 3, 4, 5]).to_numpy(dtype=float))
linhas_v = []
for genero, contagens in contagens_tratadas.iterrows():
    dentro = contagens.to_numpy(dtype=float)
    fora = total_por_grupo_tratado - dentro
    qui2, p_qui, _, _ = stats.chi2_contingency(np.vstack([dentro, fora]), correction=False)
    linhas_v.append((genero, int(dentro.sum()), qui2, p_qui, np.sqrt(qui2 / total_por_grupo_tratado.sum())))
testes_genero_tratado = pd.DataFrame(linhas_v, columns=["gênero", "avaliações", "qui2", "p", "V_cramer_depois"])
v_antes = testes_genero[["gênero", "V_cramer"]].rename(columns={"V_cramer": "V_cramer_antes"})
v_antes["gênero"] = v_antes["gênero"].replace({SEM_GENERO: "Unknown"})
testes_genero_tratado = testes_genero_tratado.merge(v_antes, on="gênero", how="left")
testes_genero_tratado["Δ_V"] = testes_genero_tratado["V_cramer_depois"] - testes_genero_tratado["V_cramer_antes"]
print("\n(d) Gênero × grupo de nota nos dados tratados (V de Cramér antes e depois):")
print(testes_genero_tratado.sort_values("V_cramer_depois", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.4g}"))

fig, axes = plt.subplots(1, 2, figsize=(20, 6))
# IMAX sai inteiro (2.2): fica fora do gráfico, para não esconder as mudanças do preenchimento, e aparece na tabela (b).
mudou = comparacao_generos[(comparacao_generos["Δ_avaliacoes"] != 0) & (comparacao_generos.index != "IMAX")]
axes[0].barh(mudou.index, mudou["Δ_avaliacoes"], color=["#d18b24" if v < 0 else "#4682a9" for v in mudou["Δ_avaliacoes"]])
axes[0].set(title="Avaliações que ganharam ou perderam gênero com o tratamento (sem o IMAX)", xlabel="Δ avaliações (depois − antes)")
axes[0].grid(axis="x", alpha=.2)
ordem_v = testes_genero_tratado.sort_values("V_cramer_depois")
pos = np.arange(len(ordem_v))
axes[1].barh(pos - 0.2, ordem_v["V_cramer_antes"], height=0.4, color="#bbbbbb", label="antes (dados-alvo)")
axes[1].barh(pos + 0.2, ordem_v["V_cramer_depois"], height=0.4, color="#4682a9", label="depois (dados tratados)")
axes[1].set_yticks(pos, ordem_v["gênero"])
axes[1].set(title="V de Cramér: gênero × grupo de nota", xlabel="V de Cramér")
axes[1].legend()
axes[1].grid(axis="x", alpha=.2)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Leitura dos resultados.**
#
# - (a) Nota: saem 1.593 das 25.000.095 avaliações (2.2-a e 2.2-d), e a proporção de cada nota muda no máximo 0,0006 ponto percentual (nota 4,0). Os histogramas e resumos de 1.5 continuam válidos.
# - (b) Gêneros: `Unknown` deixa de existir: 4.823 filmes (25.248 avaliações) recebem o gênero do IMDb e 240 (1.406 avaliações) são excluídos. O IMAX sai da lista de gêneros (195 filmes, 1.063.279 avaliações) e fica fora do gráfico, para não esconder as outras mudanças; as avaliações continuam nos outros gêneros dos filmes. As avaliações vão sobretudo para Drama (+12.773), Comedy (+7.184), Adventure (+4.108), Action (+3.733) e Fantasy (+3.675); esses saldos incluem o efeito da fusão (2.2-a). A média de cada gênero muda no máximo 0,0015 e o desvio-padrão no máximo 0,0013 (os dois em Documentary, que ganha 706 filmes).
# - (c) Filmes preenchidos: em geral, têm notas menores que a média do gênero: Drama 3,43 contra 3,68, Comedy 3,20 contra 3,42 e Action 3,02 contra 3,47. Horror é a exceção (3,39 contra 3,29). São filmes pouco vistos, e os filmes pouco vistos têm notas mais baixas (consulta "nicho × populares" de 1.7-c). Como pesam no máximo 0,87% das avaliações de um gênero (Documentary), as médias dos gêneros quase não mudam.
# - (d) Associação gênero × nota (com a mesma ressalva da 1.8-d: avaliações do mesmo usuário não são independentes, e a leitura é pelo V de Cramér): o V de Cramér de cada gênero muda no máximo 0,0001 (Comedy e Action). Drama continua o gênero mais associado à nota (V = 0,119), e todas as associações seguem fracas.
#
# **Consequência:** o tratamento quase não altera as distribuições da Seção 1 nos 18 gêneros que ficam; `Unknown` e IMAX deixam de ser gêneros, e o efeito chega ao perfil por usuário em 3.1.

# %% [markdown]
# ### 2.7 Resumo do ETL e dos valores faltantes (ausentes)
#
# O pré-processamento é um processo de ETL: extração das fontes, transformação (limpeza, integração e tratamento dos valores faltantes) e carga dos dados prontos para a mineração.
#
# | Etapa | O que foi feito | Onde | Contagens |
# |---|---|---|---|
# | Extração | MovieLens 25M (4 tabelas, com esquema explícito); `title.basics` do IMDb como segunda fonte, recorte fixo identificado pelo MD5 | 1.1, 2.2-b | 25.000.095 avaliações, 162.541 usuários, 62.423 filmes |
# | Transformação: qualidade | nulos, duplicatas no grão, domínio da nota, integridade referencial, chaves candidatas de `links` | 2.1 | 0 nulos nas avaliações, 0 duplicatas, 0 notas inválidas, 0 avaliações sem filme |
# | Transformação: limpeza | IMAX fora da lista de gêneros; fusão dos títulos cadastrados duas vezes; exclusão do que não tem tratamento | 2.2, 2.2-a, 2.2-d | 10 cópias fundidas (187 avaliações repetidas); 240 filmes excluídos (1.406 avaliações) |
# | Transformação: integração | junção com o IMDb pela tabela `links` (1:1); visões avaliação × filme × gênero | 2.2-b, 2.3 | gênero de 4.823 filmes e ano de 409 preenchidos |
# | Carga | dados tratados gravados em Parquet e relidos com conferência (célula abaixo); o perfil por usuário com o grupo de P1 é gravado em 4.7 | 2.7, 4.7 | 24.998.502 avaliações, 62.173 filmes |
#
# **Valores faltantes.** Cada caso tem uma causa, uma das alternativas de tratamento (ignorar, adaptar o método, descartar ou substituir) e o efeito, quando foi medido:
#
# | Atributo ou objeto | Quantidade | Causa | Alternativa | Tratamento | Efeito |
# |---|---|---|---|---|---|
# | Nota, usuário e filme na avaliação | 0 nulos | — | — | nenhum | — |
# | Gênero do filme (`(no genres listed)`, mais o único filme só com IMAX) | 5.063 filmes | cadastro incompleto no MovieLens | substituir | gênero do IMDb (4.823 filmes; 25.248 avaliações); concordância com o kNN medida por faixa de avaliadores (2.2-c) | 240 filmes sem fonte (1.406 avaliações) |
# | Gênero sem fonte | 240 filmes | o IMDb só tem gêneros que não existem no MovieLens, não tem gênero ou não tem o código | descartar | excluídos pelo critério de "não pesa" (até 0,1% das avaliações, até 10% das de cada usuário e nenhum usuário sem avaliações); o usuário mais afetado perde 5,0% | 0,0056% das avaliações |
# | Código no IMDb | 120 filmes (11.626 avaliações) | código ausente do arquivo do IMDb | ignorar | mantêm o gênero do MovieLens; só 15 estão entre os sem gênero | os 15 sem gênero estão entre os 240 excluídos; os outros 105 não mudam |
# | Ano no título | 412 filmes | título sem "(ano)" | substituir | ano do IMDb para 409 (11.747 avaliações) | 3 filmes (2 avaliações) continuam sem ano: os 2 avaliados não têm gênero e saem em 2.2-d, e o terceiro não tem avaliação; nos dados tratados, toda avaliação tem ano (a 3.8-a conta 0 usuários sem ano médio). A 1.8-c, nos dados-alvo, usa só o ano do título |
# | `tmdbId` | 107 links | código ausente | ignorar | só usado na regra de títulos repetidos | ver 2.2-a |
# | Nota de um usuário para um filme que ele não viu | 99,74% da matriz usuário × filme | o usuário só avalia o que viu | ignorar | sem imputação: o perfil usa só os filmes avaliados | imputar subiria a correlação média entre usuários de 0,12 para 0,19 a 0,54 (em pares diferentes; ver a limitação da 2.5) |
# | Proporção de gênero que o usuário não avaliou | — | ausência estrutural, não falta de dado | — | vale 0 por definição | — |
# | Desvio-padrão da nota num gênero | de 0,1% (Drama) a 78,3% (Documentary) dos usuários | menos de 2 avaliações no gênero | adaptar o método | fora do vetor base; no vetor revisado, desvio relativo encolhido para 0 | 3.1-b, 3.8-a |
# | Ano médio dos filmes de um usuário | 0 usuários | nenhum filme com ano | substituir | mediana (regra registrada, não aplicada) | nenhum |
# | Filmes sem nenhuma avaliação | 3.369 filmes do catálogo tratado | ninguém avaliou | ignorar | ficam fora de P1 e P2 (não têm comportamento de avaliação) | nenhuma avaliação muda |
# | Filmes sem ano ou sem desvio na análise por filme | 10.501 dos 59.047 filmes avaliados | ano ausente ou uma só avaliação | ignorar | a 1.8-b usa os 48.546 filmes com ano e desvio | — |

# %%
# [2.7] Carga: dados tratados gravados em Parquet e relidos com conferência
import shutil
PASTA_CARGA = Path("carga")
shutil.rmtree(PASTA_CARGA, ignore_errors=True)
avaliacoes_carga = ratings_clean.select("userId", "movieId", "rating", "timestamp")
imdb_efetivo = (spark.createDataFrame(links_pd[["movieId", "imdbId"]].astype("int64"))  # com os códigos herdados na fusão
                .withColumn("movieId", F.col("movieId").cast(movies_clean.schema["movieId"].dataType)))
filmes_carga = (movies_clean.select("movieId", "title", "genres", "genres_movielens", "ano", "ano_titulo", "origem_genero", "origem_ano")
                .join(imdb_efetivo, "movieId", "left"))
avaliacoes_carga.write.parquet(str(PASTA_CARGA / "avaliacoes_tratadas"))
filmes_carga.write.parquet(str(PASTA_CARGA / "filmes_tratados"))
spark.createDataFrame(mapa_fusao.astype("int64")).write.parquet(str(PASTA_CARGA / "mapa_fusao"))
for nome, original in [("avaliacoes_tratadas", avaliacoes_carga), ("filmes_tratados", filmes_carga)]:
    relido = spark.read.parquet(str(PASTA_CARGA / nome))
    tipos = lambda df: [(campo.name, campo.dataType) for campo in df.schema.fields]  # o Parquet relido marca tudo como anulável
    assert relido.count() == original.count() and tipos(relido) == tipos(original), (nome, tipos(relido), tipos(original))
print(f"Carga em {PASTA_CARGA}/ (Parquet), relida e conferida (contagem e esquema):")
relido_aval = spark.read.parquet(str(PASTA_CARGA / "avaliacoes_tratadas"))
soma_original = avaliacoes_carga.agg(F.sum("rating")).first()[0]
soma_relida = relido_aval.agg(F.sum("rating")).first()[0]
assert abs(soma_original - soma_relida) < 1e-6
print(f"  avaliacoes_tratadas: {relido_aval.count():,} linhas; soma das notas {soma_relida:,.1f} (igual à original)")
print(f"  filmes_tratados: {spark.read.parquet(str(PASTA_CARGA / 'filmes_tratados')).count():,} filmes, com os gêneros e o ano originais e finais, "
      "a origem de cada um e o código IMDb usado")
print(f"  mapa_fusao: {len(mapa_fusao)} cópias fundidas")
relido_aval.printSchema()

# %% [markdown]
# **Leitura dos resultados.** A carga grava em Parquet as 24.998.502 avaliações e os 62.173 filmes tratados, com o mapa das 10 cópias fundidas. Na releitura, conferem a contagem, os tipos das colunas e a soma das notas (88.341.190,5).
#
# **Consequência:** as seções seguintes usam os mesmos dados, mantidos em cache. Com a carga, a análise pode ser retomada sem repetir o ETL; o perfil por usuário com o grupo de P1 é gravado do mesmo jeito em 4.7.

