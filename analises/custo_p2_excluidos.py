"""Custo para a P2 da exclusão dos filmes sem gênero (2.2-d; D8).

Uso: python analises/custo_p2_excluidos.py

Na P2, o item é o filme avaliado positivamente (nota ≥ 4,0), e uma regra só aparece se o filme passar do suporte
mínimo. Este script mede quantos dos 240 filmes excluídos na 2.2-d teriam chance de entrar numa regra, e compara
com o catálogo inteiro (cauda longa). Os 240 são identificados como em `casos_sem_tratamento.py`: sem gênero no
MovieLens e sem nenhum gênero do IMDb que exista no MovieLens. Usa os dados brutos (sem a limpeza da seção 2, que
mexe em 0,006% das avaliações); cada usuário avalia um filme uma vez só, então avaliações positivas = usuários.
"""
import numpy as np
import pandas as pd

from comum import ML, RAIZ, SEM_GENERO

RECORTE = RAIZ / "dados" / "imdb" / "imdb_recorte_movielens.tsv.gz"
IGUAIS = ["Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir",
          "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]
CONVERSAO = {**{g: g for g in IGUAIS}, "Family": "Children"}
LIMIAR_POSITIVA = 4.0

movies = pd.read_csv(ML / "movies.csv").merge(pd.read_csv(ML / "links.csv"), on="movieId")
movies["tconst"] = movies["imdbId"].map(lambda i: f"tt{int(i):07d}")
recorte = pd.read_csv(RECORTE, sep="\t", dtype=str, na_values="\\N", keep_default_na=False, quoting=3)
m = movies.merge(recorte[["tconst", "genres"]], on="tconst", how="left", suffixes=("", "_imdb"))
assert len(m) == len(movies)
m["generos_imdb"] = m["genres_imdb"].map(lambda s: [] if pd.isna(s) else [CONVERSAO[g] for g in s.split(",") if g in CONVERSAO])
excluidos = m[(m["genres"] == SEM_GENERO) & (m["generos_imdb"].str.len() == 0)]

r = pd.read_csv(ML / "ratings.csv", usecols=["userId", "movieId", "rating"])
n_usuarios = r["userId"].nunique()
assert not r.duplicated(["userId", "movieId"]).any()
positivas = r[r["rating"] >= LIMIAR_POSITIVA]["movieId"].value_counts()
avaliacoes = r["movieId"].value_counts()
m["avaliacoes"] = m["movieId"].map(avaliacoes).fillna(0).astype(int)
m["positivas"] = m["movieId"].map(positivas).fillna(0).astype(int)
exc = m.loc[excluidos.index]

print(f"Usuários: {n_usuarios:,}; filmes do catálogo: {len(m):,}; filmes excluídos na 2.2-d: {len(exc)}")
print(f"Excluídos sem nenhuma avaliação positiva (nota ≥ {LIMIAR_POSITIVA}): {(exc['positivas'] == 0).sum()} de {len(exc)}")
print(f"Excluídos com 5 ou mais avaliações positivas: {(exc['positivas'] >= 5).sum()}")

print("\nSuporte mínimo (usuários com nota positiva no filme) e filmes que chegam a ele")
for rotulo, frac in [("0,1%", 0.001), ("1%", 0.01)]:
    suporte = int(np.ceil(frac * n_usuarios))
    no_catalogo = (m["positivas"] >= suporte).sum()
    nos_excluidos = exc[exc["positivas"] >= suporte]
    print(f"  {rotulo} dos usuários = {suporte:,}: catálogo {no_catalogo:,} de {len(m):,} filmes; "
          f"excluídos {len(nos_excluidos)} ({', '.join(nos_excluidos['title']) or 'nenhum'})")

print("\nExcluídos com mais avaliações positivas")
cols = ["movieId", "title", "avaliacoes", "positivas"]
print(exc.sort_values("positivas", ascending=False)[cols].head(12).to_string(index=False))
