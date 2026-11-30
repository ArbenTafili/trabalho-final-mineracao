# %% [markdown]
# ## 4. Mineração: P1, agrupamento de usuários
#
# P1 agrupa os 162.541 usuários pelo perfil construído na seção 3. A entrada principal é o PCA do vetor revisado sem os desvios relativos por grupo (`X_rev_sem_dp_pca`, 3.8-b): proporções fracionárias dos 13 grupos de gênero, desvio-padrão da nota, viés, atividade, popularidade, época e diversidade, em 7 componentes. Os desvios relativos ficam fora da entrada porque são, em boa parte, ruído de amostragem (com poucas notas por grupo), mas continuam no perfil para descrever os grupos.
#
# ### 4.1 Desenho do experimento
#
# Os parâmetros e as regras de decisão foram fixados antes da execução com os dados reais.
#
# | Item | Escolha |
# |---|---|
# | Entrada principal | `X_rev_sem_dp_pca` (7 componentes) |
# | Variantes, só para comparar | `X_rev_pca` (revisado com os desvios relativos, 9 componentes) e `X_p1_pca` (vetor base, 7) |
# | k-médias | todos os usuários; k de 2 a 12; médias iniciais = k usuários sorteados; 10 inícios, fica o de menor WSS; semente fixa |
# | Hierárquico aglomerativo | ligação simples, completa e média; amostra fixa de 5.000 usuários; distância euclidiana; corte no k escolhido e no maior salto do dendrograma (de 2 a 12 grupos) |
# | Comparação das partições | índice Rand, Jaccard (contagem de pares) e Rand ajustado (ARI), na mesma amostra |
# | Medidas internas | WSS, BSS e BSS/TSS em todos os usuários; silhueta por objeto, por grupo e da partição na amostra fixa |
# | Linhas de base | para cada k, 10 conjuntos de 5.000 pontos uniformes (caixa dos percentis 1 a 99 de cada eixo) e 10 de uma nuvem normal com a mesma média e covariância dos usuários (5 de cada nas variantes); o k-médias é ajustado com os mesmos parâmetros nesses pontos e na amostra fixa dos usuários |
# | Estabilidade | para cada k, 5 repetições (3 nas variantes): os usuários são divididos em duas metades sorteadas, cada metade recebe um k-médias (3 inícios), todos os usuários recebem o grupo do centróide mais próximo de cada ajuste, e mede-se o ARI entre as duas atribuições |
#
# **Regras fixadas antes:**
#
# - **k escolhido (k\*):** o de maior ganho de silhueta sobre a nuvem normal (silhueta dos usuários menos a média das réplicas normais), entre os k com estabilidade média de pelo menos 0,80 e todos os grupos com pelo menos 2% dos usuários. Se nenhum k cumprir as duas condições, fica o k mais estável.
# - **Grupos naturais:** só se a silhueta dos usuários no k\* passar da maior silhueta das réplicas normais. Se não passar, P1 entrega uma segmentação útil para P2, e não grupos naturais.
# - **Atípicos:** a partição principal usa todos os usuários; P1 é repetida no k\* sem os atípicos marcados no espaço da entrada, e as duas partições são comparadas pelo ARI nos usuários não atípicos.
# - **Variantes:** a comparação é registrada e não troca a entrada principal.
# - **Tamanho útil para P2:** grupos com pelo menos 2% dos usuários.
#
# A célula abaixo define as funções e as confere à mão em exemplos pequenos: o índice Rand e o Jaccard nas partições PA = {x1, x3}, {x4}, {x2, x5} e PC = {x1, x4}, {x3}, {x2, x5}, e a silhueta de um objeto pela fórmula s = (b − a) / máx(a, b), em que a é a distância média aos objetos do próprio grupo e b a menor distância média aos objetos de outro grupo.

# %%
# [4.1] Funções de P1 e conferência à mão (Rand, Jaccard, silhueta, WSS + BSS = TSS)
from itertools import combinations
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.special import comb
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, adjusted_rand_score

K_VALORES = list(range(2, 13))
N_AMOSTRA_P1, INICIOS_KMEDIAS, LIMIAR_ESTABILIDADE, MENOR_GRUPO_UTIL = 5000, 10, 0.80, 2.0
idx_p1 = np.sort(np.random.default_rng(42).choice(len(perfil_pd), size=min(N_AMOSTRA_P1, len(perfil_pd)), replace=False))


def kmedias(X, k, inicios=INICIOS_KMEDIAS, semente=42):
    """k-médias com médias iniciais sorteadas entre os próprios objetos; fica o início de menor WSS."""
    return KMeans(n_clusters=k, init="random", n_init=inicios, max_iter=300, random_state=semente).fit(X)


def wss_bss(X, rotulos, k):
    """WSS e BSS com as médias de cada grupo (a identidade WSS + BSS = TSS vale com as médias exatas)."""
    centros = np.vstack([X[rotulos == g].mean(axis=0) for g in range(k)])
    wss = float(((X - centros[rotulos]) ** 2).sum())
    tss = float(((X - X.mean(axis=0)) ** 2).sum())
    tamanhos = np.bincount(rotulos, minlength=len(centros))
    bss = float((tamanhos * ((centros - X.mean(axis=0)) ** 2).sum(axis=1)).sum())
    assert np.isclose(wss + bss, tss, rtol=1e-6), (wss, bss, tss)  # WSS + BSS = TSS
    return wss, bss, tss


def rand_jaccard(r1, r2):
    """Contagem de pares pela tabela de contingência: a = juntos nas duas; c = juntos só na 1ª; d = juntos só na 2ª."""
    _, r1 = np.unique(r1, return_inverse=True)
    _, r2 = np.unique(r2, return_inverse=True)
    tabela = np.zeros((r1.max() + 1, r2.max() + 1))
    np.add.at(tabela, (r1, r2), 1)
    total = comb(len(r1), 2)
    a = comb(tabela, 2).sum()
    juntos_1, juntos_2 = comb(tabela.sum(axis=1), 2).sum(), comb(tabela.sum(axis=0), 2).sum()
    c, d = juntos_1 - a, juntos_2 - a
    b = total - a - c - d
    return float((a + b) / total), float(a / (a + c + d)) if a + c + d else 1.0


# Conferência à mão: pares de PA e PC (x1..x5).
PA, PC = [0, 2, 0, 1, 2], [0, 2, 1, 0, 2]
pares = list(combinations(range(5), 2))
a = sum(PA[i] == PA[j] and PC[i] == PC[j] for i, j in pares)
c = sum(PA[i] == PA[j] and PC[i] != PC[j] for i, j in pares)
d = sum(PA[i] != PA[j] and PC[i] == PC[j] for i, j in pares)
b = len(pares) - a - c - d
assert np.allclose(rand_jaccard(PA, PC), ((a + b) / len(pares), a / (a + c + d)))
print(f"Conferência: PA × PC têm a = {a}, b = {b}, c = {c}, d = {d} pares → Rand = {(a + b) / len(pares):.2f}; "
      f"Jaccard = {a / (a + c + d):.3f}")

# Conferência à mão da silhueta: x1..x5 = (1,5), (4,2), (1,0), (3,3), (3,2), grupos {x1, x4} e {x2, x3, x5}.
pontos = np.array([[1, 5], [4, 2], [1, 0], [3, 3], [3, 2]], dtype=float)
grupos_exemplo = np.array([0, 1, 1, 0, 1])
dist_x2 = np.linalg.norm(pontos - pontos[1], axis=1)
a_x2 = dist_x2[[2, 4]].mean()   # x3 e x5, do mesmo grupo
b_x2 = dist_x2[[0, 3]].mean()   # x1 e x4, do outro grupo
s_x2 = (b_x2 - a_x2) / max(a_x2, b_x2)
assert np.isclose(s_x2, silhouette_samples(pontos, grupos_exemplo)[1])
print(f"Conferência: silhueta de x2 = ({b_x2:.3f} − {a_x2:.3f}) / {max(a_x2, b_x2):.3f} = {s_x2:.3f}")


def silhueta_kmedias(X, k, inicios=INICIOS_KMEDIAS, semente=42):
    rotulos = kmedias(X, k, inicios, semente).labels_
    return float(silhouette_samples(X, rotulos).mean())


def conjuntos_nulos(X, tipo, n, semente):
    rng = np.random.default_rng(semente)
    if tipo == "uniforme":
        return rng.uniform(np.percentile(X, 1, axis=0), np.percentile(X, 99, axis=0), size=(n, X.shape[1]))
    return rng.multivariate_normal(X.mean(axis=0), np.atleast_2d(np.cov(X, rowvar=False)), size=n)


def estabilidade(X, k, repeticoes, semente=0):
    rng = np.random.default_rng(semente)
    valores = []
    for _ in range(repeticoes):
        ordem = rng.permutation(len(X))
        metade_a, metade_b = ordem[: len(X) // 2], ordem[len(X) // 2:]
        modelo_a = kmedias(X[metade_a], k, inicios=3, semente=int(rng.integers(1_000_000)))
        modelo_b = kmedias(X[metade_b], k, inicios=3, semente=int(rng.integers(1_000_000)))
        valores.append(adjusted_rand_score(modelo_a.predict(X), modelo_b.predict(X)))
    return float(np.mean(valores)), float(np.min(valores))


def varredura_k(X, repeticoes_nulo, repeticoes_estab):
    """Para cada k: k-médias em todos, WSS/BSS, silhueta na amostra fixa, nulos e estabilidade."""
    X = np.asarray(X, dtype=float)
    amostra = X[idx_p1]
    linhas, modelos = [], {}
    for k in K_VALORES:
        modelo = kmedias(X, k)
        modelos[k] = modelo
        wss, bss, tss = wss_bss(X, modelo.labels_, k)
        sil_todos = float(silhouette_samples(amostra, modelo.labels_[idx_p1]).mean())
        sil_amostra = silhueta_kmedias(amostra, k)
        nulos = {tipo: [silhueta_kmedias(conjuntos_nulos(X, tipo, len(amostra), 1000 * k + r), k)
                        for r in range(repeticoes_nulo)] for tipo in ("uniforme", "normal")}
        estab_media, estab_min = estabilidade(X, k, repeticoes_estab, semente=k)
        menor = 100 * np.bincount(modelo.labels_, minlength=k).min() / len(X)
        linhas.append((k, wss, bss, bss / tss, sil_todos, sil_amostra,
                       np.mean(nulos["uniforme"]), np.max(nulos["uniforme"]),
                       np.mean(nulos["normal"]), np.max(nulos["normal"]),
                       sil_amostra - np.mean(nulos["normal"]), estab_media, estab_min, menor))
    tabela = pd.DataFrame(linhas, columns=["k", "WSS", "BSS", "BSS/TSS", "silhueta (ajuste em todos)",
                                           "silhueta (ajuste na amostra)", "nulo uniforme: média", "nulo uniforme: máx",
                                           "nulo normal: média", "nulo normal: máx", "ganho sobre o nulo normal",
                                           "estabilidade (ARI médio)", "estabilidade (ARI mín)", "menor grupo %"])
    return tabela, modelos


def escolher_k(tabela):
    elegiveis = tabela[(tabela["estabilidade (ARI médio)"] >= LIMIAR_ESTABILIDADE)
                       & (tabela["menor grupo %"] >= MENOR_GRUPO_UTIL)]
    if len(elegiveis):
        return int(elegiveis.loc[elegiveis["ganho sobre o nulo normal"].idxmax(), "k"]), True
    return int(tabela.loc[tabela["estabilidade (ARI médio)"].idxmax(), "k"]), False


print(f"Amostra fixa de P1: {len(idx_p1):,} usuários (semente 42); k de {K_VALORES[0]} a {K_VALORES[-1]}")

# %% [markdown]
# ### 4.2 k-médias na entrada principal: escolha de k
#
# Para cada k, a célula ajusta o k-médias em todos os usuários e mede WSS (soma dos quadrados dentro dos grupos, a coesão), BSS (entre os grupos, a separação) e BSS/TSS, a fração da variação total explicada pelos grupos. A silhueta é medida na amostra fixa de 5.000 usuários, de dois jeitos: com os grupos do ajuste em todos os usuários e com um ajuste feito só na amostra, que é o mesmo procedimento aplicado aos conjuntos nulos. O ganho sobre a nuvem normal usa o ajuste na amostra.

# %%
# [4.2] k-médias na entrada principal: WSS, BSS, silhueta, conjuntos nulos e estabilidade por k
X_p1_principal = X_rev_sem_dp_pca.to_numpy()
varredura_principal, modelos_principal = varredura_k(X_p1_principal, repeticoes_nulo=10, repeticoes_estab=5)
pd.set_option("display.width", 250)
print(f"Entrada principal: PCA do vetor revisado sem os desvios relativos ({X_p1_principal.shape[1]} componentes), "
      f"{len(X_p1_principal):,} usuários")
print(varredura_principal.round(4).to_string(index=False))
k_estrela, regra_cumprida = escolher_k(varredura_principal)
linha_k = varredura_principal.set_index("k").loc[k_estrela]
grupos_naturais = bool(linha_k["silhueta (ajuste na amostra)"] > linha_k["nulo normal: máx"])
print(f"\nk* pela regra fixada: {k_estrela}" + ("" if regra_cumprida else " (nenhum k cumpriu as duas condições; ficou o mais estável)"))
print(f"No k*: silhueta {linha_k['silhueta (ajuste na amostra)']:.4f} (ajuste na amostra) contra nuvem normal "
      f"{linha_k['nulo normal: média']:.4f} em média e {linha_k['nulo normal: máx']:.4f} no máximo; "
      f"uniforme {linha_k['nulo uniforme: média']:.4f}; estabilidade {linha_k['estabilidade (ARI médio)']:.3f}; "
      f"menor grupo {linha_k['menor grupo %']:.2f}% dos usuários")
print("Grupos naturais (silhueta acima de todas as réplicas da nuvem normal):", "sim" if grupos_naturais else
      "não; a partição é uma segmentação útil para P2")

modelo_final = modelos_principal[k_estrela]
grupo_p1 = modelo_final.labels_
perfil_rev_pd["grupo_p1"] = grupo_p1
perfil_pd["grupo_p1"] = grupo_p1
sil_objetos = silhouette_samples(X_p1_principal[idx_p1], grupo_p1[idx_p1])
print(f"Silhueta da partição final (k = {k_estrela}): {sil_objetos.mean():.4f} na amostra fixa; "
      f"objetos com silhueta negativa: {100 * (sil_objetos < 0).mean():.1f}%")

fig, axes = plt.subplots(1, 3, figsize=(21, 5.5))
ax = axes[0]
ax.plot(varredura_principal["k"], varredura_principal["WSS"], "o-", color="#4682a9", label="WSS (coesão)")
ax.set(title="WSS e BSS/TSS por k (todos os usuários)", xlabel="k", ylabel="WSS")
ax2 = ax.twinx()
ax2.plot(varredura_principal["k"], varredura_principal["BSS/TSS"], "s--", color="#d18b24", label="BSS/TSS (separação)")
ax2.set_ylabel("BSS/TSS")
ax.axvline(k_estrela, color="crimson", ls=":", label=f"k* = {k_estrela}")
ax.legend(loc="upper center", fontsize=8); ax2.legend(loc="center right", fontsize=8); ax.grid(alpha=.2)
ax = axes[1]
for tipo, cor in [("uniforme", "#999999"), ("normal", "#7656a5")]:
    ax.fill_between(varredura_principal["k"], varredura_principal[f"nulo {tipo}: média"], varredura_principal[f"nulo {tipo}: máx"],
                    color=cor, alpha=.25)
    ax.plot(varredura_principal["k"], varredura_principal[f"nulo {tipo}: média"], color=cor, lw=1.2,
            label=f"nulo {tipo} (média; faixa até o máximo)")
ax.plot(varredura_principal["k"], varredura_principal["silhueta (ajuste na amostra)"], "o-", color="#397461",
        label="usuários (ajuste na amostra)")
ax.plot(varredura_principal["k"], varredura_principal["silhueta (ajuste em todos)"], "x--", color="#397461",
        label="usuários (ajuste em todos)")
ax.axvline(k_estrela, color="crimson", ls=":")
ax.set(title="Silhueta da partição (amostra fixa de 5.000) × conjuntos nulos", xlabel="k", ylabel="silhueta média")
ax.legend(fontsize=8); ax.grid(alpha=.2)
ax = axes[2]
ax.plot(varredura_principal["k"], varredura_principal["estabilidade (ARI médio)"], "o-", color="#4682a9", label="ARI médio entre metades")
ax.axhline(LIMIAR_ESTABILIDADE, color="#4682a9", ls="--", lw=1, label=f"limiar {LIMIAR_ESTABILIDADE}")
ax.set(title="Estabilidade e tamanho do menor grupo", xlabel="k", ylabel="ARI", ylim=(0, 1.02))
ax3 = ax.twinx()
ax3.plot(varredura_principal["k"], varredura_principal["menor grupo %"], "s:", color="#d18b24", label="menor grupo (%)")
ax3.axhline(MENOR_GRUPO_UTIL, color="#d18b24", ls="--", lw=1)
ax3.set_ylabel("% dos usuários")
ax.axvline(k_estrela, color="crimson", ls=":")
ax.legend(loc="lower left", fontsize=8); ax3.legend(loc="upper right", fontsize=8); ax.grid(alpha=.2)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Leitura dos resultados.**
#
# - **WSS e BSS/TSS:** a WSS cai sem um cotovelo nítido, de 14.460 com k = 2 para 7.842 com k = 12, e a fração da variação explicada pelos grupos sobe de 19,9% para 56,6%. O cotovelo sozinho não escolhe k.
# - **Silhueta contra os conjuntos nulos:** a silhueta dos usuários é baixa em todos os k (de 0,13 a 0,18). Com k = 2, fica abaixo da dos pontos uniformes (0,181 contra 0,203): dividir em dois é o que o k-médias faz até em dados sem estrutura. De k = 3 a 7 e de 9 a 12, os usuários ficam acima das duas linhas de base; em k = 8, ficam um pouco abaixo da média dos uniformes (0,138 contra 0,140). O ganho sobre a nuvem normal é maior de k = 4 a 7 (de 0,040 a 0,044) e cai a partir de k = 8.
# - **Estabilidade:** o ARI entre as partições das duas metades fica acima de 0,93 de k = 2 a 7 e só cai abaixo do limiar de 0,80 em k = 8 (0,78). Em todos os k, o menor grupo tem mais de 2% dos usuários.
# - **k\* = 6** pela regra fixada: maior ganho sobre a nuvem normal (0,0436), estabilidade de 0,961 e menor grupo com 13,0% dos usuários. Os ganhos de k = 4 (0,0431) e k = 5 (0,0412) ficam muito perto; a regra escolhe 6, mas a diferença entre 4, 5 e 6 está na terceira casa decimal.
# - **Grupos além de uma nuvem única:** no k\*, a silhueta (0,167) passa da maior das 10 réplicas da nuvem normal (0,127) e da média dos uniformes (0,137). Pela regra, há grupos que uma nuvem única não explica, mas a separação é fraca: uma silhueta de 0,17 indica grupos que se tocam, como a 3.7-b já previa. A partição ajustada nos 162.541 usuários tem praticamente a mesma silhueta na amostra (0,166) que o ajuste feito só na amostra (0,167).
#
# **Consequência:** P1 segue com os 6 grupos do k-médias em todos os usuários. A separação fraca vale para toda a interpretação: os grupos são regiões de um núcleo contínuo, com fronteiras em que usuários de grupos vizinhos se parecem.

# %% [markdown]
# #### Silhueta por objeto e por grupo
#
# A silhueta de cada objeto diz se ele está mais perto do próprio grupo (perto de 1) ou de outro grupo (negativa). A média por grupo mostra quais grupos são compactos e quais se misturam com os vizinhos.

# %%
# [4.2-b] Silhueta por objeto, por grupo e da partição no k* (amostra fixa)
grupos_amostra = grupo_p1[idx_p1]


def pct_negativos(s):
    return 100 * (s < 0).mean()


tabela_sil = (pd.DataFrame({"grupo": grupos_amostra, "silhueta": sil_objetos})
              .groupby("grupo")["silhueta"].agg(["size", "mean", "std", "min", "max", pct_negativos])
              .rename(columns={"size": "usuários na amostra", "mean": "silhueta média", "std": "DP", "min": "mín",
                               "max": "máx", "pct_negativos": "% negativos"}))
tabela_sil["% de todos os usuários"] = 100 * np.bincount(grupo_p1, minlength=k_estrela) / len(grupo_p1)
print(tabela_sil.round(4).to_string())
print(f"Partição: silhueta média {sil_objetos.mean():.4f}; DP {sil_objetos.std(ddof=1):.4f}")

fig, axes = plt.subplots(1, 2, figsize=(17, 6))
ax = axes[0]
base_y = 0
cores_grupo = plt.cm.tab10.colors if k_estrela <= 10 else plt.cm.tab20.colors  # cores bem distintas
for g in range(k_estrela):
    valores = np.sort(sil_objetos[grupos_amostra == g])
    ax.fill_betweenx(np.arange(base_y, base_y + len(valores)), 0, valores, color=cores_grupo[g % len(cores_grupo)], alpha=.8)
    ax.text(-0.05, base_y + len(valores) / 2, str(g), ha="right", va="center", fontsize=9)
    base_y += len(valores) + 30
ax.axvline(sil_objetos.mean(), color="crimson", ls="--", label=f"média da partição = {sil_objetos.mean():.3f}")
ax.set(title=f"Silhueta por objeto, ordenada dentro de cada grupo (k = {k_estrela}; amostra de {len(idx_p1):,})",
       xlabel="silhueta", ylabel="objetos (por grupo)", yticks=[])
ax.legend(fontsize=8)
histograma_media_dp(axes[1], sil_objetos, "Silhueta por objeto (amostra fixa)", cor="#397461", rotulo_x="silhueta")
plt.tight_layout()
plt.show()

# %% [markdown]
# **Leitura dos resultados.**
#
# - **Partição:** silhueta média de 0,166 (DP 0,112); 4,7% dos objetos têm silhueta negativa, ou seja, estão mais perto de outro grupo do que do seu.
# - **Por grupo:** o grupo 4 é o mais compacto (0,219, nenhum objeto negativo), seguido do grupo 3 (0,183). Os grupos 0 e 5 se misturam mais com os vizinhos: 10,8% e 12,4% dos objetos negativos, com silhuetas médias de 0,103 e 0,155.
# - **Tamanhos:** de 13,0% a 22,4% dos usuários, todos acima do mínimo de 2% para P2.
#
# **Consequência:** os grupos 0 e 5 têm a borda mais misturada; na descrição (4.5) e em P2, os usuários desses grupos com silhueta negativa podem ser lidos como casos de fronteira.

# %% [markdown]
# ### 4.3 Agrupamento hierárquico e comparação das partições
#
# O agrupamento aglomerativo começa com cada usuário num grupo unitário e, a cada passo, une os dois grupos mais próximos segundo a distância euclidiana. A distância entre grupos segue três critérios de ligação: **simples** (menor distância entre pares de objetos), **completa** (maior distância) e **média** (média das distâncias entre todos os pares). Como a matriz completa de distâncias entre todos os usuários tem complexidade $O(n^2)$ em memória e tempo, o hierárquico é executado na amostra fixa de 5.000 usuários (`idx_p1`). Cada dendrograma recebe dois cortes: em $k^*$ (para confronto direto com o k-médias) e no maior salto entre fusões sucessivas no intervalo de 2 a 12 grupos. Para controlar o efeito do tamanho amostral, as partições hierárquicas são comparadas tanto ao k-médias ajustado em todos os usuários quanto ao k-médias ajustado na própria amostra fixa de 5.000 usuários, usando índice Rand, Jaccard e ARI.

# %%
# [4.3] Hierárquico aglomerativo (simples, completa e média), linhas de base e dendrogramas
import time
from scipy.spatial.distance import pdist, squareform

amostra_p1 = X_p1_principal[idx_p1]
n_amostra = len(amostra_p1)
n_total = len(X_p1_principal)

pares_total = n_total * (n_total - 1) // 2
gib_total = pares_total * 8 / (1024 ** 3)
pares_amostra = n_amostra * (n_amostra - 1) // 2
mib_amostra = pares_amostra * 8 / (1024 ** 2)
print(f"Complexidade O(n²): matriz completa ({n_total:,} usuários) exige {pares_total:,} pares "
      f"({gib_total:.1f} GiB em float64, inviável em memória); amostra fixa ({n_amostra:,} usuários) "
      f"exige {pares_amostra:,} pares ({mib_amostra:.1f} MiB, tratável).")

# Linha de base controlada: k-médias ajustado diretamente na amostra fixa
t0 = time.perf_counter()
modelo_km_amostra = kmedias(amostra_p1, k_estrela)
t_km_amostra = time.perf_counter() - t0
grupos_km_amostra = modelo_km_amostra.labels_
sil_km_amostra = silhouette_samples(amostra_p1, grupos_km_amostra)
rand_km, jac_km = rand_jaccard(grupos_amostra, grupos_km_amostra)
ari_km = float(adjusted_rand_score(grupos_amostra, grupos_km_amostra))
print(f"Linha de base k-médias (k = {k_estrela}) na amostra de {n_amostra:,}:")
print(f"  ajuste em todos ({n_total:,}): silhueta = {sil_objetos.mean():.4f} | % negativos = {100 * (sil_objetos < 0).mean():.2f}%")
print(f"  ajuste na amostra ({n_amostra:,}): silhueta = {sil_km_amostra.mean():.4f} | % negativos = {100 * (sil_km_amostra < 0).mean():.2f}% | tempo = {t_km_amostra:.3f} s")
print(f"  concordância todos × amostra: Rand = {rand_km:.4f} | Jaccard = {jac_km:.4f} | ARI = {ari_km:.4f}")

hierarquias, tempos_hier = {}, {}
saltos_hier, alturas_hier, j_salto_hier = {}, {}, {}
particoes_hier, silhuetas_hier, linhas_hier = {}, {}, []

for ligacao, metodo in [("simples", "single"), ("completa", "complete"), ("média", "average")]:
    t0 = time.perf_counter()
    Z = linkage(amostra_p1, method=metodo, metric="euclidean")
    t_lig = time.perf_counter() - t0
    hierarquias[ligacao] = Z
    tempos_hier[ligacao] = t_lig

    # Linha t de Z deixa n − 1 − t grupos; o salto para j grupos é a altura da fusão j → j − 1 menos a de j + 1 → j.
    saltos = {j: float(Z[n_amostra - j, 2] - Z[n_amostra - j - 1, 2]) for j in K_VALORES}
    alturas_fusao = {j: float(Z[n_amostra - j, 2]) for j in K_VALORES}
    saltos_hier[ligacao] = saltos
    alturas_hier[ligacao] = alturas_fusao
    j_salto = max(saltos, key=saltos.get)
    j_salto_hier[ligacao] = j_salto

    for corte, j in [("k* do k-médias", k_estrela), ("maior salto", j_salto)]:
        rotulos = fcluster(Z, t=j, criterion="maxclust") - 1
        particoes_hier[(ligacao, corte)] = rotulos
        tamanhos = np.bincount(rotulos)
        sil_vals = silhouette_samples(amostra_p1, rotulos) if len(tamanhos) > 1 else np.full(n_amostra, np.nan)
        silhuetas_hier[(ligacao, corte)] = sil_vals
        sil_media = float(np.nanmean(sil_vals))
        pct_neg = float(100 * np.mean(sil_vals < 0)) if len(tamanhos) > 1 else np.nan
        rand_todos, jac_todos = rand_jaccard(rotulos, grupos_amostra)
        ari_todos = float(adjusted_rand_score(rotulos, grupos_amostra))
        rand_am, jac_am = rand_jaccard(rotulos, grupos_km_amostra)
        ari_am = float(adjusted_rand_score(rotulos, grupos_km_amostra))
        n_pequenos = int((100 * tamanhos / n_amostra < MENOR_GRUPO_UTIL).sum())
        linhas_hier.append((
            ligacao, corte, len(tamanhos), t_lig,
            100 * tamanhos.max() / n_amostra, 100 * tamanhos.min() / n_amostra,
            n_pequenos, sil_media, pct_neg,
            rand_todos, jac_todos, ari_todos,
            rand_am, jac_am, ari_am,
        ))

tabela_hier = pd.DataFrame(linhas_hier, columns=[
    "ligação", "corte", "grupos", "tempo (s)", "maior grupo %", "menor grupo %",
    "grupos < 2%", "silhueta", "% neg.",
    "Rand (todos)", "Jaccard (todos)", "ARI (todos)",
    "Rand (amostra)", "Jaccard (amostra)", "ARI (amostra)",
])
print(f"\nResumo das partições hierárquicas na amostra fixa ({n_amostra:,} usuários):")
print(tabela_hier.round(4).to_string(index=False))

tabela_saltos = pd.DataFrame(
    {lig: [saltos_hier[lig][j] for j in K_VALORES] for lig in hierarquias},
    index=K_VALORES,
)
tabela_saltos.index.name = "j"
print("\nSaltos entre alturas de fusão sucessivas (de j para j − 1 grupos):")
print(tabela_saltos.round(4).to_string())
print("Maior salto em 2..12 por ligação:", {lig: int(j) for lig, j in j_salto_hier.items()})

js_salto_distintos = sorted({j for j in j_salto_hier.values() if j != k_estrela})
if js_salto_distintos:
    linhas_mesmo_k = []
    for j_alvo in js_salto_distintos:
        km_j_todos = modelos_principal[j_alvo].labels_[idx_p1]
        km_j_am = kmedias(amostra_p1, j_alvo).labels_
        sil_j_todos = float(silhouette_samples(amostra_p1, km_j_todos).mean())
        sil_j_am = float(silhouette_samples(amostra_p1, km_j_am).mean())
        for ligacao, j_lig in j_salto_hier.items():
            if j_lig != j_alvo:
                continue
            rot_salto = particoes_hier[(ligacao, "maior salto")]
            sil_h = float(np.nanmean(silhuetas_hier[(ligacao, "maior salto")]))
            r_t, j_t = rand_jaccard(rot_salto, km_j_todos)
            a_t = float(adjusted_rand_score(rot_salto, km_j_todos))
            r_a, j_a = rand_jaccard(rot_salto, km_j_am)
            a_a = float(adjusted_rand_score(rot_salto, km_j_am))
            linhas_mesmo_k.append((
                ligacao, j_alvo, sil_h, sil_j_todos, sil_j_am,
                r_t, j_t, a_t, r_a, j_a, a_a,
            ))
    tabela_mesmo_k = pd.DataFrame(linhas_mesmo_k, columns=[
        "ligação", "k (salto)", "silhueta hier.", "silhueta km (todos)", "silhueta km (amostra)",
        "Rand (todos)", "Jaccard (todos)", "ARI (todos)",
        "Rand (amostra)", "Jaccard (amostra)", "ARI (amostra)",
    ])
    print("\nComparação controlada no mesmo k do maior salto (k-médias com o mesmo número de grupos):")
    print(tabela_mesmo_k.round(4).to_string(index=False))

linha_media = tabela_hier[(tabela_hier["ligação"] == "média") & (tabela_hier["corte"] == "k* do k-médias")].iloc[0]
print(f"ARI k-médias × hierárquico (ligação média, corte no k*): {linha_media['ARI (todos)']:.4f}")

fig, axes = plt.subplots(1, 3, figsize=(22, 6))
for ax, (ligacao, Z) in zip(axes, hierarquias.items()):
    j_salto = j_salto_hier[ligacao]
    h_k = (Z[n_amostra - k_estrela, 2] + Z[n_amostra - k_estrela - 1, 2]) / 2
    h_salto = (Z[n_amostra - j_salto, 2] + Z[n_amostra - j_salto - 1, 2]) / 2
    dendrogram(Z, truncate_mode="lastp", p=30, ax=ax, no_labels=True, color_threshold=h_k)
    ax.axhline(h_k, color="crimson", ls="--", lw=1.6, label=f"corte k* = {k_estrela} (d = {h_k:.2f})")
    if j_salto != k_estrela:
        ax.axhline(h_salto, color="#1f4e79", ls="-.", lw=1.6, label=f"maior salto: k = {j_salto} (d = {h_salto:.2f})")
    else:
        ax.axhline(h_salto, color="#1f4e79", ls=":", lw=1.8, label=f"maior salto = k* ({j_salto}, d = {h_salto:.2f})")
    ax.set(
        title=f"Dendrograma, ligação {ligacao} (últimas 30 fusões; n = {n_amostra:,})",
        xlabel="grupos (as folhas reúnem múltiplos usuários)",
        ylabel="distância de fusão",
    )
    ax.legend(loc="upper right", fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Leitura dos resultados (comparação global e dendrogramas).**
#
# - **Complexidade e tempo:** a matriz completa de 162.541 usuários exigiria 13,21 bilhões de pares (98,4 GiB em `float64`), inviável em memória; na amostra fixa de 5.000 usuários, são 12,50 milhões de pares (95,3 MiB). Cada ligação executa em menos de 0,2 s na amostra (simples 0,08 s; completa 0,17 s; média 0,17 s), próxima ao k-médias na amostra (0,13 s), mas com crescimento quadrático $O(n^2)$.
# - **Controle amostral do k-médias:** na amostra fixa, o k-médias ajustado só na amostra (silhueta 0,1668; 4,5% negativos) concorda fortemente com o ajustado em todos os usuários (silhueta 0,1662; 4,7% negativos): Rand 0,9816, Jaccard 0,9008 e ARI 0,9366. As diferenças frente ao hierárquico vêm do método, e não da amostra.
# - **Ligação simples e média:** em $k^* = 6$, concentram 99,90% e 99,34% da amostra em um único grupo, deixando os outros 5 abaixo do mínimo útil de 2% (menor grupo de 0,02% e 0,04%). A concordância com o k-médias é nula contra as duas linhas de base (ARI 0,0001 na simples e −0,0001 na média).
# - **Ligação completa:** é a única que particiona o núcleo sem grupos abaixo de 2% (tamanhos de 5,30% a 33,14% em $k^* = 6$), mas com silhueta menor (0,0922 contra 0,1662 e 0,1668 no k-médias) e 27,5% de objetos negativos (contra 4,7%). A concordância com o k-médias é parcial e semelhante nas duas referências: Rand 0,7929 / 0,7955, Jaccard 0,3090 / 0,3145 e ARI 0,3450 / 0,3530 (todos / amostra).
# - **Corte pelo maior salto:** nas três ligações, o maior salto em 2..12 indica $k = 3$ (saltos de 0,049 na simples, 0,099 na completa e 0,055 na média), sem descontinuidade isolada na completa (0,0988 em $j = 3$ contra 0,0979 em $j = 2$ e 0,0659 em $j = 6$). Na completa, $k = 3$ reduz a silhueta para 0,0769 (27,8% negativos) e baixa a concordância tanto contra o k-médias em $k^* = 6$ (ARI 0,2062 / 0,2103) quanto na comparação controlada no mesmo $k = 3$ (ARI 0,1584 / 0,1544; k-médias em $k = 3$ tem silhueta 0,1695 / 0,1700).

# %% [markdown]
# #### Auditoria da estrutura hierárquica, silhueta por grupo e perfis
#
# A silhueta média global pode mascarar partições degeneradas quando poucos usuários isolados ficam separados de um bloco dominante único. A célula a seguir detalha tamanhos, silhuetas e sobreposição com os atípicos de 3.8-b em cada grupo, decompõe exatamente as distâncias intra-grupo ($a$) e ao grupo mais próximo ($b$) para explicar o mecanismo por trás das silhuetas médias e verifica se os níveis da ligação completa revelam estrutura de perfis complementar à do k-médias.

# %%
# [4.3-b] Auditoria por grupo: silhuetas, partições degeneradas, níveis hierárquicos e perfis
atipicos_amostra = perfil_rev_pd["atipico_rev_sem_dp"].to_numpy()[idx_p1]

# Parte A — Tamanhos, silhuetas e sobreposição com atípicos por grupo
perfis_sil_hier = {}
for (ligacao, corte), rot in particoes_hier.items():
    sils = silhuetas_hier[(ligacao, corte)]
    linhas_g = []
    for g in np.unique(rot):
        m = rot == g
        n_g = int(m.sum())
        s_g = sils[m]
        linhas_g.append({
            "ligação": ligacao,
            "corte": corte,
            "grupo": int(g),
            "usuários": n_g,
            "% da amostra": 100 * n_g / n_amostra,
            "silhueta média": float(np.nanmean(s_g)) if n_g > 0 else np.nan,
            "DP": float(np.std(s_g, ddof=1)) if n_g >= 2 else np.nan,
            "mín": float(np.min(s_g)),
            "máx": float(np.max(s_g)),
            "% negativos": float(100 * np.mean(s_g < 0)),
            "% atípicos (3.8-b)": float(100 * np.mean(atipicos_amostra[m])),
        })
    perfis_sil_hier[(ligacao, corte)] = pd.DataFrame(linhas_g).sort_values("usuários", ascending=False).reset_index(drop=True)

tabela_grupos_k = pd.concat(
    [perfis_sil_hier[(lig, "k* do k-médias")] for lig in hierarquias],
    ignore_index=True,
)
print(f"Auditoria por grupo no corte k* = {k_estrela} (ordenado por tamanho dentro de cada ligação):")
print(tabela_grupos_k.round(4).to_string(index=False))

tabela_grupos_salto = pd.concat(
    [perfis_sil_hier[(lig, "maior salto")] for lig in hierarquias],
    ignore_index=True,
)
print("\nAuditoria por grupo no corte de maior salto:")
print(tabela_grupos_salto.round(4).to_string(index=False))


# Parte B — Decomposição exata de a e b na matriz de distâncias
def decompor_silhueta(D_mat, rotulos):
    """Decompõe a_i (intra-grupo) e b_i (grupo vizinho mais próximo) e contrasta grupo dominante vs. menores."""
    n = len(rotulos)
    unicos, inv = np.unique(rotulos, return_inverse=True)
    k_ef = len(unicos)
    tamanhos = np.bincount(inv)
    medias_cluster = np.empty((n, k_ef), dtype=float)
    a_vals = np.zeros(n, dtype=float)
    for c in range(k_ef):
        m = inv == c
        n_c = int(tamanhos[c])
        media_c = D_mat[:, m].mean(axis=1)
        medias_cluster[:, c] = media_c
        if n_c > 1:
            a_vals[m] = (media_c[m] * n_c) / (n_c - 1)
        medias_cluster[m, c] = np.inf
    b_vals = medias_cluster.min(axis=1) if k_ef > 1 else np.full(n, np.nan)
    denom = np.maximum(a_vals, b_vals)
    s_vals = np.where((tamanhos[inv] > 1) & (denom > 0), (b_vals - a_vals) / denom, 0.0)

    dom = int(np.argmax(tamanhos))
    m_dom = inv == dom
    m_menores = ~m_dom
    m_peq = (100 * tamanhos[inv] / n) < MENOR_GRUPO_UTIL
    n_peq_users = int(m_peq.sum())
    return {
        "grupos": k_ef,
        "unitários (n=1)": int((tamanhos == 1).sum()),
        "usuários em < 2%": n_peq_users,
        "% atípicos nos < 2%": float(100 * atipicos_amostra[m_peq].mean()) if n_peq_users > 0 else np.nan,
        "dom. %": float(100 * tamanhos[dom] / n),
        "dom. a médio": float(a_vals[m_dom].mean()),
        "dom. b médio": float(b_vals[m_dom].mean()),
        "dom. silhueta": float(s_vals[m_dom].mean()),
        "menores a médio": float(a_vals[m_menores].mean()) if m_menores.any() else np.nan,
        "menores b médio": float(b_vals[m_menores].mean()) if m_menores.any() else np.nan,
        "menores silhueta": float(s_vals[m_menores].mean()) if m_menores.any() else np.nan,
        "silhueta global": float(s_vals.mean()),
    }


D = squareform(pdist(amostra_p1, metric="euclidean"))
linhas_decomp = []
for (ligacao, corte), rot in particoes_hier.items():
    res = decompor_silhueta(D, rot)
    ref_sil = float(np.nanmean(silhuetas_hier[(ligacao, corte)]))
    if not np.isnan(ref_sil):
        assert np.isclose(res["silhueta global"], ref_sil, atol=1e-6)
    res["partição"] = f"{ligacao} ({corte})"
    linhas_decomp.append(res)
for nome_km, rot_km, sil_ref in [
    ("k-médias (todos, k*)", grupos_amostra, sil_objetos),
    ("k-médias (amostra, k*)", grupos_km_amostra, sil_km_amostra),
]:
    res = decompor_silhueta(D, rot_km)
    assert np.isclose(res["silhueta global"], float(np.mean(sil_ref)), atol=1e-6)
    res["partição"] = nome_km
    linhas_decomp.append(res)
del D

cols_decomp = [
    "partição", "grupos", "unitários (n=1)", "usuários em < 2%", "% atípicos nos < 2%",
    "dom. %", "dom. a médio", "dom. b médio", "dom. silhueta",
    "menores a médio", "menores b médio", "menores silhueta", "silhueta global",
]
tabela_decomp = pd.DataFrame(linhas_decomp)[cols_decomp]
print("\nDecomposição quantitativa da silhueta (grupo dominante vs. grupos menores):")
print(tabela_decomp.round(4).to_string(index=False))

# Parte C — Estrutura hierárquica e perfis na ligação completa
rot_comp_k = particoes_hier[("completa", "k* do k-médias")]
rot_comp_salto = particoes_hier[("completa", "maior salto")]
j_salto_comp = j_salto_hier["completa"]

tab_aninhamento = pd.crosstab(
    pd.Series(rot_comp_salto, name=f"salto (k={j_salto_comp})"),
    pd.Series(rot_comp_k, name=f"completa (k={k_estrela})"),
)
print(f"\nAninhamento hierárquico na ligação completa (salto k={j_salto_comp} × k*={k_estrela}):")
print(tab_aninhamento.to_string())

tab_comp_k_km = pd.crosstab(
    pd.Series(rot_comp_k, name=f"completa (k={k_estrela})"),
    pd.Series(grupos_amostra, name=f"k-médias (k={k_estrela})"),
)
print(f"\nContingência completa (k*={k_estrela}) × k-médias (k*={k_estrela}) na amostra:")
print(tab_comp_k_km.to_string())
print("Grupo k-médias predominante em cada grupo da completa (k*):")
for g in tab_comp_k_km.index:
    linha_g = tab_comp_k_km.loc[g]
    km_dom = int(linha_g.idxmax())
    pct_dom = 100 * linha_g.max() / linha_g.sum()
    print(f"  completa {g} (n={int(linha_g.sum())}) → k-médias {km_dom} ({pct_dom:.1f}%)")

tab_comp_salto_km = pd.crosstab(
    pd.Series(rot_comp_salto, name=f"completa salto (k={j_salto_comp})"),
    pd.Series(grupos_amostra, name=f"k-médias (k={k_estrela})"),
)
print(f"\nContingência completa (salto k={j_salto_comp}) × k-médias (k*={k_estrela}) na amostra:")
print(tab_comp_salto_km.to_string())

atributos_comp = ["nota_media"] + sem_dprel
desc_amostra = perfil_rev_pd.iloc[idx_p1][atributos_comp].astype(float)


def calcular_eta2_amostra(df_desc, rotulos):
    media_g = df_desc.mean()
    ss_tot = ((df_desc - media_g) ** 2).sum()
    medias_c = df_desc.groupby(rotulos).mean()
    tams = df_desc.groupby(rotulos).size().to_numpy()[:, None]
    ss_entre = (tams * (medias_c - media_g) ** 2).sum()
    return (ss_entre / ss_tot).fillna(0.0)


tabela_eta2_comp = pd.DataFrame({
    f"k-médias (k*={k_estrela})": calcular_eta2_amostra(desc_amostra, grupos_amostra),
    f"completa (k*={k_estrela})": calcular_eta2_amostra(desc_amostra, rot_comp_k),
    f"completa (salto k={j_salto_comp})": calcular_eta2_amostra(desc_amostra, rot_comp_salto),
}).sort_values(f"k-médias (k*={k_estrela})", ascending=False)
print(f"\nη² na amostra fixa ({n_amostra:,} usuários), ordenado pelo k-médias:")
print(tabela_eta2_comp.round(4).to_string())
print("η² médio entre todos os atributos:", tabela_eta2_comp.mean().round(4).to_dict())


def imprimir_perfil_hier(rotulos, titulo):
    amostra_meta = perfil_rev_pd.iloc[idx_p1]
    medias_c = desc_amostra.groupby(rotulos).mean()
    media_g, dp_g = desc_amostra.mean(), desc_amostra.std(ddof=0).replace(0, np.nan)
    dif_dp = (medias_c - media_g) / dp_g
    tams = pd.Series(rotulos).value_counts().sort_index()
    resumo = pd.DataFrame({
        "usuários": tams,
        "%": 100 * tams / len(rotulos),
        "avaliações (mediana)": amostra_meta.groupby(rotulos)["n_avaliacoes"].median(),
        "nota média": medias_c["nota_media"],
        "gênero dominante mais comum": amostra_meta.groupby(rotulos)["genero_dominante"].agg(lambda s: s.value_counts().index[0]),
        "% dominante": amostra_meta.groupby(rotulos)["genero_dominante"].agg(lambda s: 100 * s.value_counts(normalize=True).iloc[0]),
    })
    print(f"\nPerfis de {titulo}:")
    print(resumo.round(2).to_string())
    print("  Três maiores afastamentos da média da amostra (em DP):")
    for g in resumo.index:
        maiores = dif_dp.loc[g].abs().sort_values(ascending=False).head(3).index
        print(f"    grupo {g}: " + ", ".join(f"{a} ({dif_dp.loc[g, a]:+.2f})" for a in maiores))


imprimir_perfil_hier(rot_comp_k, f"ligação completa (k* = {k_estrela})")
imprimir_perfil_hier(rot_comp_salto, f"ligação completa (maior salto, k = {j_salto_comp})")

# Parte D — Figura diagnóstica (2 painéis)
fig, axes = plt.subplots(1, 2, figsize=(19, 6.2), gridspec_kw={"width_ratios": [1.18, 1.0]})

# Painel esquerdo: barras horizontais empilhadas dos tamanhos (%) com silhueta média por grupo em k*
ax = axes[0]
barras_k = {
    "k-médias (todos)": (
        pd.DataFrame({"grupo": grupos_amostra, "sil": sil_objetos})
        .groupby("grupo")["sil"].agg(usuários="size", silhueta="mean")
        .assign(**{"% da amostra": lambda d: 100 * d["usuários"] / n_amostra})
        .rename(columns={"silhueta": "silhueta média"})
        .sort_values("usuários", ascending=False)
        .reset_index(drop=True)
    ),
    "completa": perfis_sil_hier[("completa", "k* do k-médias")],
    "média": perfis_sil_hier[("média", "k* do k-médias")],
    "simples": perfis_sil_hier[("simples", "k* do k-médias")],
}
barras_ord = ["simples", "média", "completa", "k-médias (todos)"]
for y_pos, nome_barra in enumerate(barras_ord):
    df_barra = barras_k[nome_barra]
    esquerda = 0.0
    menores_pct, menores_num = 0.0, 0.0
    n_menores = 0
    for idx_c, row in df_barra.iterrows():
        pct = float(row["% da amostra"])
        sil_c = float(row["silhueta média"])
        cor = cores_grupo[idx_c % len(cores_grupo)]
        ax.barh(y_pos, pct, left=esquerda, height=0.55, color=cor, edgecolor="white", linewidth=0.8)
        if pct >= 8.5:
            ax.text(
                esquerda + pct / 2, y_pos,
                f"{pct:.1f}%\n(sil {sil_c:.2f})",
                ha="center", va="center", fontsize=8, color="white", fontweight="bold",
            )
        else:
            menores_pct += pct
            menores_num += pct * sil_c
            n_menores += 1
        esquerda += pct
    if n_menores > 0:
        sil_pond = menores_num / menores_pct if menores_pct > 0 else np.nan
        rotulo_men = "1 grupo menor" if n_menores == 1 else f"{n_menores} grupos menores"
        pct_txt = f"{menores_pct:.2f}%".replace(".", ",")
        sil_txt = f"{sil_pond:.2f}".replace(".", ",")
        ax.text(
            101.5, y_pos,
            f"{rotulo_men}:\n{pct_txt} (sil {sil_txt})",
            ha="left", va="center", fontsize=8, color="#333333",
        )
ax.set_yticks(range(len(barras_ord)), barras_ord)
ax.set_xlim(0, 134)
ax.axvline(100, color="#bbbbbb", ls=":", lw=0.8)
n_fmt = f"{n_amostra:,}".replace(",", ".")
ax.set(
    title=f"Distribuição dos grupos e silhueta média no corte k* = {k_estrela}",
    xlabel=f"% da amostra fixa ({n_fmt} usuários)",
)
ax.grid(axis="x", alpha=0.2)

# Painel direito: mapa de calor normalizado por linha (completa k* × k-médias k*)
ax = axes[1]
cont_pct = 100 * tab_comp_k_km.div(tab_comp_k_km.sum(axis=1), axis=0)
img = ax.imshow(cont_pct.to_numpy(), cmap="Blues", vmin=0, vmax=100, aspect="auto")
for i, g_comp in enumerate(tab_comp_k_km.index):
    for j_col, g_km in enumerate(tab_comp_k_km.columns):
        cnt = int(tab_comp_k_km.loc[g_comp, g_km])
        pct = float(cont_pct.loc[g_comp, g_km])
        cor_txt = "white" if pct >= 50 else "#111111"
        ax.text(j_col, i, f"{cnt}\n({pct:.0f}%)", ha="center", va="center", fontsize=8, color=cor_txt)
ax.set_xticks(range(len(tab_comp_k_km.columns)), [f"km {c}" for c in tab_comp_k_km.columns])
ax.set_yticks(
    range(len(tab_comp_k_km.index)),
    [f"comp. {g} ({100 * tab_comp_k_km.loc[g].sum() / n_amostra:.1f}%)" for g in tab_comp_k_km.index],
)
ax.set(
    title=f"Concordância por grupo: ligação completa × k-médias (k* = {k_estrela})",
    xlabel="Grupo do k-médias (ajuste em todos)",
    ylabel="Grupo da ligação completa",
)
fig.colorbar(img, ax=ax, shrink=0.85, label="% da linha")
plt.tight_layout()
plt.show()

# %% [markdown]
# **Leitura dos resultados (auditoria por grupo e estrutura hierárquica).**
#
# - **Por que a silhueta é alta nas partições degeneradas:**
#   - Na **ligação simples** ($k^* = 6$), os 5 grupos menores são unitários ($n = 1$), 100% marcados como atípicos em 3.8-b e com silhueta 0,0000 por definição. A silhueta global alta (0,3405 em $k = 6$; 0,4254 em $k = 3$, com 2 unitários atípicos) nasce do bloco dominante de 99,90%: sua distância interna ($a$ médio 0,4454) é pior que a do k-médias (0,3119), mas a distância ao grupo mais próximo ($b$ médio 0,6869; 0,7903 em $k = 3$) é inflada pelos poucos pontos isolados na periferia.
#   - Na **ligação média** ($k^* = 6$), 99,34% ficam num único bloco ($a = 0,4426$, $b = 0,5421$, silhueta 0,1711 com 17,9% negativos), e os 5 grupos menores somam apenas 33 usuários (2 a 13 por grupo; 27,3% atípicos; em $k = 3$, 15 usuários em 2 grupos, 40,0% atípicos, elevando $b$ do bloco dominante para 0,7137 e a silhueta global para 0,3631). Em ambos os casos, a silhueta alta é artefato de isolamento periférico, não segmentação útil.
# - **Níveis hierárquicos e perfis na ligação completa:** o aninhamento de $k = 3$ para $k^* = 6$ subdivide cada macrogrupo em dois:
#   - macrogrupo 0 (14,6%; ação, aventura e ficção) → `comp. 0` (5,3%, silhueta 0,2203, 98,9% dentro do grupo 5 do k-médias: aventura +2,04 DP, fantasia +1,58 DP, nota média 4,09) e `comp. 1` (9,3%, silhueta 0,0214 e 41,5% negativos: ação e ficção misturando os grupos 0, 5 e 3 do k-médias);
#   - macrogrupo 1 (46,1%; maior atividade e comédia) → `comp. 2` (33,1%, mediana de 203 avaliações, 59,6% no grupo 4 do k-médias) e `comp. 3` (13,0%, comédia e romance, 61,2% no grupo 2 do k-médias);
#   - macrogrupo 2 (39,2%; drama e suspense/crime) → `comp. 4` (22,2%, crime e suspense em filmes populares, 71,2% no grupo 3 do k-médias) e `comp. 5` (17,0%, drama, 54,2% no grupo 1 do k-médias, silhueta 0,0200 e 40,4% negativos).
# - **Conhecimento adicional × confirmação:** o hierárquico confirma a estrutura de núcleo contínuo com borda isolada (3.6–3.7). A única nuance complementar da ligação completa é uma macrodivisão em três regiões e, em $k = 6$, o recorte de um subnicho compacto de aventura e fantasia com notas altas (`comp. 0`), mas às custas de diluir o grupo de notas variadas e baixas (grupo 0 do k-médias): o $\eta^2$ de `nota_dp` cai de 0,3056 no k-médias para 0,1610 na completa ($k = 6$) e 0,0001 em $k = 3$, e o $\eta^2$ médio nos 20 atributos cai de 0,2948 para 0,2283 ($k = 6$) e 0,1055 ($k = 3$).
#
# **Consequência:** mantém-se a partição de **6 grupos do k-médias (`grupo_p1`)** para P2. Ela supera a ligação completa em coesão e separação (silhueta 0,1662 contra 0,0922; 4,7% contra 27,5% negativos) e em variância explicada dos perfis ($\eta^2$ médio 0,2948 contra 0,2283), gera grupos equilibrados (13,0% a 22,4%), tem alta estabilidade (ARI 0,961 entre metades; 0,937 entre todos e a amostra) e cobre todos os 162.541 usuários com centróides para novos objetos.

# %% [markdown]
# ### 4.4 Robustez: valores atípicos e outras entradas
#
# Duas perguntas: (a) os atípicos marcados em 3.8-b, no espaço da entrada principal, mudam a partição? (b) as outras duas entradas, o revisado com os desvios relativos e o vetor base, levam ao mesmo número de grupos e a ganhos parecidos sobre a nuvem normal? As variantes passam pelo mesmo procedimento, com menos réplicas.

# %%
# [4.4] Robustez: P1 sem os atípicos e com as entradas alternativas
atipico_p1 = perfil_rev_pd["atipico_rev_sem_dp"].to_numpy()
sem_atip = ~atipico_p1
modelo_sem_atip = kmedias(X_p1_principal[sem_atip], k_estrela)
rotulos_sem = modelo_sem_atip.predict(X_p1_principal[sem_atip])
ari_atipicos = adjusted_rand_score(grupo_p1[sem_atip], rotulos_sem)
dist_centros = np.linalg.norm(modelo_final.cluster_centers_[:, None, :] - modelo_sem_atip.cluster_centers_[None, :, :], axis=2)
deslocamento = dist_centros.min(axis=1)  # de cada centróide ao centróide mais próximo do ajuste sem atípicos
escala_centros = float(np.median(pdist(modelo_final.cluster_centers_)))  # distância típica entre os centróides
print(f"(a) Sem os {int(atipico_p1.sum()):,} atípicos da entrada principal: ARI = {ari_atipicos:.4f} nos "
      f"{int(sem_atip.sum()):,} usuários não atípicos; deslocamento dos centróides: até {deslocamento.max():.4f} "
      f"(a distância típica entre centróides é {escala_centros:.4f})")
print("    Atípicos por grupo (% do grupo):",
      {int(g): round(float(100 * atipico_p1[grupo_p1 == g].mean()), 2) for g in range(k_estrela)})

variantes = {f"revisado com desvios PCA ({X_rev_pca.shape[1]})": X_rev_pca.to_numpy(),
             f"base PCA ({X_p1_pca.shape[1]})": X_p1_pca.to_numpy()}
linhas_var = [(f"revisado sem desvios PCA ({X_p1_principal.shape[1]}) — principal", k_estrela, regra_cumprida,
               linha_k["silhueta (ajuste na amostra)"], linha_k["nulo normal: média"], linha_k["ganho sobre o nulo normal"],
               linha_k["estabilidade (ARI médio)"], linha_k["menor grupo %"], 1.0)]
varreduras_variantes = {}
for nome, X_var in variantes.items():
    tabela_var, modelos_var = varredura_k(X_var, repeticoes_nulo=5, repeticoes_estab=3)
    varreduras_variantes[nome] = tabela_var
    k_var, cumpriu = escolher_k(tabela_var)
    lv = tabela_var.set_index("k").loc[k_var]
    concordancia = adjusted_rand_score(grupo_p1, modelos_var[k_estrela].labels_)
    linhas_var.append((nome, k_var, cumpriu, lv["silhueta (ajuste na amostra)"], lv["nulo normal: média"],
                       lv["ganho sobre o nulo normal"], lv["estabilidade (ARI médio)"], lv["menor grupo %"], concordancia))
tabela_variantes = pd.DataFrame(linhas_var, columns=["entrada", "k*", "regra cumprida", "silhueta no k*",
                                                     "nulo normal (média)", "ganho sobre o nulo normal",
                                                     "estabilidade", "menor grupo %", f"ARI com a principal (k = {k_estrela})"])
print("\n(b) Entradas: k* pela mesma regra, ganho sobre a nuvem normal e estabilidade no k* de cada uma; "
      f"a última coluna compara as partições com k = {k_estrela} em todos os usuários")
print(tabela_variantes.round(4).to_string(index=False))
for nome, tabela_var in varreduras_variantes.items():
    print(f"\n{nome}:")
    print(tabela_var[["k", "silhueta (ajuste na amostra)", "nulo normal: média", "nulo normal: máx",
                      "ganho sobre o nulo normal", "estabilidade (ARI médio)", "menor grupo %"]].round(4).to_string(index=False))

# %% [markdown]
# **Leitura dos resultados.**
#
# - **Atípicos:** sem os 1.070 atípicos da entrada principal, a partição quase não muda: ARI de 0,985 nos 161.471 demais usuários, e os centróides se deslocam no máximo 0,005, contra uma distância típica de 0,342 entre centróides. Os atípicos se espalham por todos os grupos (de 0,27% a 1,13% de cada um).
# - **Outras entradas:** as três entradas chegam a k\* = 6 pela mesma regra. A principal tem o maior ganho sobre a nuvem normal (0,044) e a maior estabilidade (0,961). O revisado com os desvios relativos tem ganho parecido (0,042), mas é menos estável (0,814), e sua partição em 6 grupos concorda muito com a principal (ARI 0,914): os desvios relativos acrescentam ruído, mas quase não mudam os grupos. O vetor base tem o menor ganho (0,031) e uma partição bem diferente (ARI 0,306), porque não tem atividade, popularidade, época nem viés, e conta mais de uma vez os filmes com vários gêneros.
#
# **Consequência:** a partição é robusta aos atípicos e à presença dos desvios relativos, e a entrada principal fica a mesma. A diferença em relação ao vetor base mostra que os atributos derivados (sobretudo a atividade) mudam os grupos; isso é examinado em 4.5.

# %% [markdown]
# ### 4.5 Descrição dos grupos (perfis)
#
# Cada grupo é descrito pelos atributos do vetor revisado na escala original, inclusive os que ficaram fora da entrada (nota média e desvios relativos). A diferença de cada grupo para a média geral é dada em desvios-padrão do atributo, e o η² diz que fração da variância de cada atributo é explicada pelos grupos. A atividade é comparada pelo V de Cramér entre grupo e quintil de atividade, porque um grupo formado só por quem avalia pouco teria proporções mais ruidosas.

# %%
# [4.5] Perfil de cada grupo: tamanho, médias, η², gênero dominante e atividade
atributos_descricao = ["nota_media"] + sem_dprel
descricao = perfil_rev_pd[atributos_descricao].astype(float)
medias_grupo = descricao.groupby(grupo_p1).mean()
media_geral, dp_geral = descricao.mean(), descricao.std(ddof=0)
diferenca_dp = (medias_grupo - media_geral) / dp_geral
eta2 = ((descricao.groupby(grupo_p1).size().to_numpy()[:, None] * (medias_grupo - media_geral) ** 2).sum()
        / ((descricao - media_geral) ** 2).sum())
resumo_grupos = pd.DataFrame({
    "usuários": np.bincount(grupo_p1, minlength=k_estrela),
    "% dos usuários": 100 * np.bincount(grupo_p1, minlength=k_estrela) / len(grupo_p1),
    "avaliações (mediana)": perfil_rev_pd.groupby(grupo_p1)["n_avaliacoes"].median(),
    "nota média": medias_grupo["nota_media"],
    "gênero dominante mais comum": perfil_rev_pd.groupby(grupo_p1)["genero_dominante"].agg(lambda s: s.value_counts().index[0]),
    "% com esse gênero dominante": perfil_rev_pd.groupby(grupo_p1)["genero_dominante"].agg(lambda s: 100 * s.value_counts(normalize=True).iloc[0]),
})
print("Grupos de P1 (k-médias na entrada principal, todos os usuários):")
print(resumo_grupos.round(2).to_string())
print("\nTrês atributos que mais afastam cada grupo da média geral (diferença em DP do atributo):")
for g in range(k_estrela):
    maiores = diferenca_dp.loc[g].abs().sort_values(ascending=False).head(3).index
    print(f"  grupo {g}: " + ", ".join(f"{a} ({diferenca_dp.loc[g, a]:+.2f})" for a in maiores))
print("\nη² (fração da variância explicada pelos grupos), do maior ao menor:")
print(eta2.sort_values(ascending=False).round(3).to_string())
quintil_atividade = pd.qcut(perfil_rev_pd["n_avaliacoes"].rank(method="first"), 5, labels=False)
tabela_ativ = pd.crosstab(grupo_p1, quintil_atividade)
qui2_ativ = stats.chi2_contingency(tabela_ativ, correction=False)[0]
v_atividade = np.sqrt(qui2_ativ / (tabela_ativ.to_numpy().sum() * (min(tabela_ativ.shape) - 1)))
print(f"\nGrupo × quintil de atividade: V de Cramér = {v_atividade:.3f}")
print("Desvios relativos médios por grupo (descrevem; ficaram fora da entrada):")
print(perfil_rev_pd.groupby(grupo_p1)[cols_dprel].mean().round(3).to_string())

fig, axes = plt.subplots(1, 2, figsize=(22, 6.5), gridspec_kw={"width_ratios": [2.2, 1]})
ax = axes[0]
limite = np.nanmax(np.abs(diferenca_dp.to_numpy()))
imagem = ax.imshow(diferenca_dp.to_numpy(), cmap="coolwarm", vmin=-limite, vmax=limite, aspect="auto")
ax.set_xticks(range(len(atributos_descricao)), atributos_descricao, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(k_estrela), [f"grupo {g} ({resumo_grupos.loc[g, '% dos usuários']:.1f}%)" for g in range(k_estrela)])
for i in range(k_estrela):
    for j in range(len(atributos_descricao)):
        ax.text(j, i, f"{diferenca_dp.iloc[i, j]:+.1f}", ha="center", va="center", fontsize=7)
ax.set_title("Média de cada grupo menos a média geral, em desvios-padrão do atributo")
fig.colorbar(imagem, ax=ax, shrink=.8)
ax = axes[1]
amostra_cp = X_p1_principal[idx_p1]
for g in range(k_estrela):
    mascara = grupos_amostra == g
    ax.scatter(amostra_cp[mascara, 0], amostra_cp[mascara, 1], s=4, alpha=.5, color=cores_grupo[g % len(cores_grupo)], label=f"grupo {g}")
ax.set(title=f"Grupos no plano CP1 × CP2 da entrada principal (amostra de {len(idx_p1):,})", xlabel="CP1", ylabel="CP2")
ax.legend(markerscale=4, fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Leitura dos resultados.**
#
# | Grupo | Usuários | Perfil (diferença para a média geral, em DP do atributo) | Nota média | Avaliações (mediana) |
# |---|---:|---|---:|---:|
# | 0 | 22.052 (13,6%) | notas variadas e baixas: desvio-padrão da nota +1,31, nota média −0,79, viés −0,77; gêneros perto da média | 3,30 | 50 |
# | 1 | 23.573 (14,5%) | drama: Drama +1,60, Action −1,04, Adventure −1,01; Drama é o gênero dominante de 97,5% | 3,77 | 60 |
# | 2 | 21.190 (13,0%) | comédia e romance: Comedy +1,47, Romance +1,10, Thriller −0,91 | 3,70 | 50 |
# | 3 | 36.455 (22,4%) | suspense e crime em filmes populares: Thriller +1,02, Crime +0,85, popularidade +0,67 | 3,82 | 46 |
# | 4 | 35.099 (21,6%) | muito ativos e ecléticos: atividade +1,40, diversidade +0,63, popularidade −0,60 (veem filmes menos populares) | 3,54 | 318 |
# | 5 | 24.172 (14,9%) | ação, aventura e ficção: Adventure +1,56, Sci-Fi +1,27, Action +1,16 | 3,90 | 64 |
#
# - **O que separa os grupos (η²):** a atividade é o atributo mais explicado pelos grupos (0,548), seguida de Adventure (0,540), Drama (0,513), Action (0,476) e Comedy (0,412). Horror (0,038) e os gêneros raros (0,074) quase não separam os grupos.
# - **Atividade:** o V de Cramér entre grupo e quintil de atividade é 0,396. O grupo 4 reúne quem avalia muito (mediana de 318 avaliações, contra 46 a 64 nos demais); nos outros cinco, a diferença é de gosto ou de forma de dar notas.
# - **Desvios relativos:** as médias por grupo ficam perto de zero em todos (de −0,081 a +0,012) e não distinguem os perfis, o que é coerente com terem ficado fora da entrada.
# - **Projeção:** no plano CP1 × CP2, os grupos ocupam regiões diferentes, mas se tocam nas fronteiras, como a silhueta indicava.
#
# **Limitação:** um grupo é definido pela atividade, e não pelo gosto. Isso foi aceito ao incluir a atividade no vetor revisado, mas deve ser lembrado ao comparar os grupos em P2: quem está no grupo 4 tem muito mais filmes por transação.
#
# **Consequência:** os seis grupos têm perfis interpretáveis, cinco de gosto ou de forma de dar notas e um de atividade, e todos têm tamanho para P2.

# %% [markdown]
# ### 4.6 Dimensionalidade dentro dos grupos
#
# Depois do agrupamento, a dimensão intrínseca é medida dentro de cada grupo e comparada com a de subconjuntos sorteados de todos os usuários, do mesmo tamanho (5 sorteios). Se um grupo for mais simples que o todo, a dimensão de correlação dentro dele fica abaixo da dos sorteados; a variância relativa das distâncias mostra se as distâncias ficam mais ou menos concentradas.

# %%
# [4.6] Dimensão de correlação e concentração de distâncias dentro de cada grupo × subconjuntos sorteados
N_DENTRO = 2000
linhas_dentro = []
for g in range(k_estrela):
    membros = X_p1_principal[grupo_p1 == g]
    n_g = min(N_DENTRO, len(membros))
    d2_g = dimensao_correlacao(membros, semente=42, n=n_g)[0]
    dist_g = pdist(membros[np.random.default_rng(42).choice(len(membros), n_g, replace=False)])
    d2_sorteados = [dimensao_correlacao(X_p1_principal, semente=s, n=n_g)[0] for s in range(5)]
    vr_sorteados = []
    for s in range(5):
        dist_s = pdist(X_p1_principal[np.random.default_rng(s).choice(len(X_p1_principal), n_g, replace=False)])
        vr_sorteados.append(dist_s.std() / dist_s.mean())
    linhas_dentro.append((g, len(membros), n_g, d2_g, math.ceil(d2_g), np.mean(d2_sorteados), np.min(d2_sorteados),
                          np.max(d2_sorteados), dist_g.std() / dist_g.mean(), np.mean(vr_sorteados)))
tabela_dentro = pd.DataFrame(linhas_dentro, columns=["grupo", "usuários", "amostra", "D2 no grupo", "⌈D2⌉",
                                                     "D2 sorteados (média)", "D2 sorteados (mín)", "D2 sorteados (máx)",
                                                     "variância relativa no grupo", "variância relativa sorteados"])
print(f"Dentro de cada grupo (até {N_DENTRO:,} usuários) × 5 subconjuntos sorteados do mesmo tamanho; "
      f"D2 de todos os usuários na entrada principal: {res_sem_dp['d2']:.2f}")
print(tabela_dentro.round(3).to_string(index=False))

# %% [markdown]
# **Leitura dos resultados.**
#
# - **Dimensão de correlação:** dentro de cada grupo, D2 vai de 5,08 (grupo 3) a 5,28 (grupo 4), um pouco acima dos subconjuntos sorteados do mesmo tamanho (de 4,96 a 5,07). Todos ficam com ⌈D2⌉ = 6, como os sorteados. O D2 medido em 2.000 usuários fica abaixo do medido em 5.000 (6,41), porque a estimativa depende do tamanho da amostra; por isso a comparação é com sorteados do mesmo tamanho.
# - **Concentração de distâncias:** a variância relativa cai de 0,339 nos sorteados para 0,314 a 0,329 dentro dos grupos: dentro de um grupo, as distâncias ficam mais parecidas entre si.
#
# **Consequência:** o agrupamento tira a variação entre perfis, que é a estrutura de escala grande, e deixa em cada grupo uma nuvem mais homogênea, sem dimensão menor. Os grupos não são subespaços mais simples, e sim partes do mesmo núcleo. Antes do agrupamento (3.5-c), os públicos de cada gênero também não pediam outro número de componentes; depois, os grupos também não.

# %% [markdown]
# ### 4.7 Resultado de P1 e entrada de P2
#
# | Objeto | Conteúdo | Uso em P2 |
# |---|---|---|
# | `perfil_rev_pd["grupo_p1"]` (também em `perfil_pd`) | o grupo (0 a 5) de cada um dos 162.541 usuários | minerar as regras dentro de cada grupo e comparar com a população geral |
# | `modelo_final` | os 6 centróides na entrada principal | atribuir ao grupo mais próximo um usuário que não estava na base |
# | `resumo_grupos`, `diferenca_dp`, `eta2` | tamanho e perfil de cada grupo | interpretar as regras de cada grupo |
#
# **Resultados desta execução:**
#
# - **k-médias:** 6 grupos, escolhidos pela regra fixada antes (maior ganho de silhueta sobre uma nuvem normal com a mesma covariância, entre os k estáveis e com grupos de pelo menos 2%). Silhueta de 0,167, contra 0,127 na maior réplica da nuvem normal; estabilidade de 0,961 entre metades dos usuários.
# - **Hierárquico:** na amostra controlada (k-médias todos × amostra, ARI 0,937), as ligações simples e média degeneram ao isolar poucos usuários periféricos (99,9% e 99,3% num bloco único, com silhueta global inflada pela distância a esses isolados); a ligação completa divide o núcleo, mas com menor silhueta (0,092 contra 0,166) e menor η² médio (0,228 contra 0,295), concordando só em parte com o k-médias (Rand 0,793; Jaccard 0,309; ARI 0,345).
# - **Robustez:** a partição quase não muda sem os atípicos (ARI 0,985) nem com os desvios relativos (ARI 0,914); com o vetor base, os grupos são outros (ARI 0,306).
# - **Grupos:** notas variadas e baixas (13,6%), drama (14,5%), comédia e romance (13,0%), suspense e crime (22,4%), muito ativos e ecléticos (21,6%) e ação, aventura e ficção (14,9%).
# - **Dimensão dentro dos grupos:** a mesma dos sorteados (⌈D2⌉ = 6), com distâncias um pouco mais concentradas.
#
# **Consequência para P2:** cada grupo tem de 21.190 a 36.455 usuários, todos acima do mínimo de 2%, e P2 minera as regras dentro de cada grupo e na população geral, para comparar. Como a separação entre os grupos é fraca, diferenças entre as regras de dois grupos devem ser lidas como diferenças de ênfase, e não de populações separadas. O grupo 4 tem muito mais avaliações por usuário, o que aumenta o número de itens por transação e deve ser considerado ao escolher o suporte mínimo de cada grupo.
