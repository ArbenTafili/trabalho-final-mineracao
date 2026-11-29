"""Quanto do desvio relativo por grupo (dprel, 3.8-a) é sinal e quanto é ruído de amostragem (D9; revisão de 29/11/2026).

Uso: python analises/confiabilidade_desvio_relativo.py

Confiabilidade metade-metade: cada avaliação é sorteada para a metade A ou B; o atributo é calculado em cada metade,
e a correlação entre as duas versões, entre usuários, corrigida por Spearman-Brown (2r / (1 + r)), estima a
confiabilidade do atributo calculado com todas as avaliações. Compara os 13 desvios relativos com as 13 proporções
fracionárias e com o desvio-padrão geral da nota. Também mede, no desvio-padrão bruto por gênero (3.1-b), a fração de
zeros entre quem tem o valor e quantos desses zeros vêm de 2 ou 3 avaliações. Usa os dados brutos, sem a limpeza da
seção 2 (que mexe em 0,006% das avaliações), com a mesma regra de grupos da 3.8-a.
"""
import numpy as np
import pandas as pd

from comum import ML
filmes = pd.read_csv(f"{ML}/movies.csv")
filmes = filmes[filmes["genres"] != "(no genres listed)"]
fg = filmes.assign(genre=filmes["genres"].str.split("|")).explode("genre")[["movieId", "genre"]]
fg = fg[fg["genre"] != "IMAX"]
r = pd.read_csv(f"{ML}/ratings.csv", usecols=["userId", "movieId", "rating"],
                dtype={"userId": "int32", "movieId": "int32", "rating": "float32"})
r = r[r["movieId"].isin(set(fg["movieId"]))].reset_index(drop=True)
r["h"] = np.random.default_rng(0).integers(0, 2, len(r)).astype("int8")
r["i"] = np.arange(len(r))
U = int(r["userId"].max()) + 1

# --- zeros do desvio por gênero, por n ---
generos = sorted(fg["genre"].unique())
gid = {g: j for j, g in enumerate(generos)}
fg["gid"] = fg["genre"].map(gid).astype("int16")
rg = r[["userId", "movieId", "rating"]].merge(fg[["movieId", "gid"]], on="movieId")
key = rg["userId"].to_numpy(np.int64) * len(generos) + rg["gid"].to_numpy(np.int64)
x = rg["rating"].to_numpy(np.float64)
n = np.bincount(key, minlength=U * len(generos)); s = np.bincount(key, x, U * len(generos))
ss = np.bincount(key, x * x, U * len(generos))
var = np.where(n >= 2, (ss - s * s / np.maximum(n, 1)) / np.maximum(n - 1, 1), np.nan)
zero = (n >= 2) & (np.abs(var) < 1e-9)
n_m, z_m = n.reshape(U, -1), zero.reshape(U, -1)
print("Desvio por gênero igual a zero: % entre quem tem o valor (n>=2) e % desses zeros com n = 2 ou 3")
for g in ["Animation", "War", "Musical", "Film-Noir", "Documentary", "Western", "Drama"]:
    j = gid[g]; tem = n_m[:, j] >= 2; z = z_m[:, j]
    print(f"  {g:12s} zeros/tem valor = {100 * z.sum() / tem.sum():5.2f}%   zeros com n<=3: {100 * (z & (n_m[:, j] <= 3)).sum() / z.sum():5.1f}%")
del rg, key, x, n, s, ss, var

# --- 13 grupos do vetor revisado ---
raros = {"War", "Musical", "Documentary", "Western", "Film-Noir"}
grupo = lambda g: "raros" if g in raros else ("Animation/Children" if g in ("Animation", "Children") else g)
fg["grupo"] = fg["genre"].map(grupo)
mg = fg[["movieId", "grupo"]].drop_duplicates()
grupos = sorted(mg["grupo"].unique()); G = len(grupos)
mg["g"] = mg["grupo"].map({g: j for j, g in enumerate(grupos)}).astype("int16")
k_filme = mg.groupby("movieId").size().rename("k")
mg = mg.join(k_filme, on="movieId")
re = r[["userId", "movieId", "rating", "h"]].merge(mg[["movieId", "g", "k"]], on="movieId")
u = re["userId"].to_numpy(np.int64); g = re["g"].to_numpy(np.int64); h = re["h"].to_numpy(np.int64)
x = re["rating"].to_numpy(np.float64); w = 1.0 / re["k"].to_numpy(np.float64)
M = 5


def estat(chave, valores, tamanho):
    n = np.bincount(chave, minlength=tamanho); s = np.bincount(chave, valores, tamanho)
    ss = np.bincount(chave, valores * valores, tamanho)
    sd = np.sqrt(np.maximum(np.where(n >= 2, (ss - s * s / np.maximum(n, 1)) / np.maximum(n - 1, 1), np.nan), 0))
    return n, sd


ru, rh, rx = r["userId"].to_numpy(np.int64), r["h"].to_numpy(np.int64), r["rating"].to_numpy(np.float64)
usuarios = np.unique(ru)
res = {}
for nome, filtro_h in [("A", 0), ("B", 1), ("tudo", None)]:
    if filtro_h is None:
        n_all, sd_all = estat(ru, rx, U)
        n_g, sd_g = estat(u * G + g, x, U * G)
        frac = np.bincount(u * G + g, w, U * G).reshape(U, G) / n_all[:, None]
    else:
        mr, me = rh == filtro_h, h == filtro_h
        n_all, sd_all = estat(ru[mr], rx[mr], U)
        n_g, sd_g = estat(u[me] * G + g[me], x[me], U * G)
        frac = np.bincount(u[me] * G + g[me], w[me], U * G).reshape(U, G) / np.maximum(n_all, 1)[:, None]
    n_g, sd_g = n_g.reshape(U, G), sd_g.reshape(U, G)
    dprel = np.where(n_g >= 2, n_g / (n_g + M) * (sd_g - sd_all[:, None]), 0.0)
    res[nome] = dict(dprel=dprel[usuarios], frac=frac[usuarios], sd_all=sd_all[usuarios], n_all=n_all[usuarios],
                     n_g=n_g[usuarios])

sb = lambda c: 2 * c / (1 + c)  # Spearman-Brown: confiabilidade da medida com todas as avaliações
print("\nConfiabilidade metade-metade (correlação A x B entre usuários; entre parênteses, Spearman-Brown)")
ok = np.isfinite(res["A"]["sd_all"]) & np.isfinite(res["B"]["sd_all"]); cA = np.corrcoef(res["A"]["sd_all"][ok], res["B"]["sd_all"][ok])[0, 1]; print(f"  nota_dp geral: {cA:.3f} ({sb(cA):.3f}); usuários sem valor numa metade: {(~ok).sum()}")
linhas = []
log_n = np.log10(res["tudo"]["n_all"])
for j, gr in enumerate(grupos):
    cd = np.corrcoef(res["A"]["dprel"][:, j], res["B"]["dprel"][:, j])[0, 1]
    cf = np.corrcoef(res["A"]["frac"][:, j], res["B"]["frac"][:, j])[0, 1]
    dp_t = res["tudo"]["dprel"][:, j]
    linhas.append((gr, cd, sb(cd), cf, sb(cf), 100 * (res["tudo"]["n_g"][:, j] < 2).mean(),
                   np.corrcoef(dp_t, log_n)[0, 1], np.corrcoef(np.abs(dp_t), log_n)[0, 1]))
t = pd.DataFrame(linhas, columns=["grupo", "dprel A×B", "dprel SB", "frac A×B", "frac SB", "% dprel=0 por n<2",
                                  "corr(dprel, log n)", "corr(|dprel|, log n)"])
print(t.round(3).to_string(index=False))
print("medianas:", t[["dprel SB", "frac SB"]].median().round(3).to_dict())
