# %% [markdown]
# ## 4. Mineração: P1, agrupamento de usuários
#
# P1 agrupa os 162.541 usuários pelo perfil construído na seção 3. A entrada principal é o PCA do vetor revisado sem os desvios relativos por grupo (`X_rev_sem_dp_pca`, 3.8-b): proporções fracionárias dos 13 grupos de gênero, desvio-padrão da nota, viés, atividade, popularidade, época e diversidade, em 7 componentes. Os desvios relativos ficam fora da entrada porque são, em boa parte, ruído de amostragem (com poucas notas por grupo), mas continuam no perfil para descrever os grupos.
#
# ### 4.1 Desenho do experimento
#
# Os parâmetros e as regras de decisão foram fixados antes da execução com os dados reais. Os complementos (teste de Monte Carlo na 4.2-c, DBSCAN na 4.3-c, validação com atributos externos na 4.5-b, medoides e projeções na 4.5-c e dimensão local na 4.6-b) foram definidos depois da escolha do k\*, antes de rodá-los; eles testam e descrevem a partição, e não a mudam.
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
# | Estabilidade | para cada k, 5 repetições (3 nas variantes): os usuários são divididos em duas metades sorteadas, cada metade recebe um k-médias (3 inícios), todos os usuários recebem o grupo do centroide mais próximo de cada ajuste, e mede-se o ARI entre as duas atribuições |
#
# **Regras fixadas antes:**
#
# - k escolhido (k\*): o de maior ganho de silhueta sobre a nuvem normal (silhueta dos usuários menos a média das réplicas normais), entre os k com estabilidade média de pelo menos 0,80 e todos os grupos com pelo menos 2% dos usuários. Se nenhum k cumprir as duas condições, fica o k mais estável.
# - Grupos além de uma nuvem única: só se a silhueta dos usuários no k\* passar da maior silhueta das réplicas normais. Se não passar, P1 entrega uma segmentação útil para P2, e não grupos naturais.
# - Atípicos: a partição principal usa todos os usuários; P1 é repetida no k\* sem os atípicos marcados no espaço da entrada, e as duas partições são comparadas pelo ARI nos usuários não atípicos.
# - Variantes: a comparação é registrada e não troca a entrada principal.
# - Tamanho útil para P2: grupos com pelo menos 2% dos usuários.
#
# A célula abaixo define as funções e as confere à mão em exemplos pequenos: o índice Rand e o Jaccard nas partições PA = {x1, x3}, {x4}, {x2, x5} e PC = {x1, x4}, {x3}, {x2, x5}, e a silhueta de um objeto pela fórmula s = (b − a) / máx(a, b), em que a é a distância média aos objetos do próprio grupo e b a menor distância média aos objetos de outro grupo.

# %%
# [4.1] Funções de P1 e conferência à mão (Rand, Jaccard, silhueta, WSS + BSS = TSS)
from itertools import combinations
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import pdist, squareform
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
print("Silhueta no k* acima de todas as réplicas da nuvem normal (estrutura além de uma nuvem única):",
      "sim" if grupos_naturais else "não; a partição é uma segmentação útil para P2")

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
# - WSS e BSS/TSS: a WSS cai sem um cotovelo nítido, de 14.460 com k = 2 para 7.842 com k = 12, e a fração da variação explicada pelos grupos sobe de 19,9% para 56,6%. O cotovelo sozinho não escolhe k.
# - Silhueta contra os conjuntos nulos: a silhueta dos usuários é baixa em todos os k (de 0,13 a 0,18). Com k = 2, fica abaixo da dos pontos uniformes (0,181 contra 0,203): dividir em dois é o que o k-médias faz até em dados sem estrutura. De k = 3 a 7 e de 9 a 12, os usuários ficam acima das duas linhas de base; em k = 8, ficam um pouco abaixo da média dos uniformes (0,138 contra 0,140). O ganho sobre a nuvem normal é maior de k = 4 a 7 (de 0,040 a 0,044) e cai a partir de k = 8.
# - Estabilidade: o ARI entre as partições das duas metades fica acima de 0,93 de k = 2 a 7 e só cai abaixo do limiar de 0,80 em k = 8 (0,78). Em todos os k, o menor grupo tem mais de 2% dos usuários.
# - k\* = 6 pela regra fixada: maior ganho sobre a nuvem normal (0,0436), estabilidade de 0,961 e menor grupo com 13,0% dos usuários. O ganho de k = 4 (0,0431) fica muito perto do de 6: a diferença entre 6 e 4 é de 0,0005, menor que o erro-padrão da média das 10 réplicas normais (0,002/√10 ≈ 0,0006, com o DP da 4.2-c). Por esse critério, 4 e 6 empatam; o 5 (0,0412) fica 0,0024 abaixo do 6, cerca de 4 vezes esse erro-padrão. A regra fixada antes escolhe 6.
# - Grupos além de uma nuvem única: no k\*, a silhueta (0,167) passa da maior das 10 réplicas da nuvem normal (0,127) e da média dos uniformes (0,137). Pela regra, há grupos que uma nuvem única não explica, mas a separação é fraca: uma silhueta de 0,17 indica grupos que se tocam, como a 3.7-b já previa. A partição ajustada nos 162.541 usuários tem praticamente a mesma silhueta na amostra (0,166) que o ajuste feito só na amostra (0,167).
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
ax.axvline(sil_objetos.mean(), color="crimson", ls="--", label=f"média da partição = {dec(sil_objetos.mean(), 3)}")
ax.set(title=f"Silhueta por objeto, ordenada dentro de cada grupo (k = {k_estrela}; amostra de {milhar(len(idx_p1))})",
       xlabel="silhueta", ylabel="objetos (por grupo)", yticks=[])
ax.legend(fontsize=8)
histograma_media_dp(axes[1], sil_objetos, "Silhueta por objeto (amostra fixa)", cor="#397461", rotulo_x="silhueta")
plt.tight_layout()
plt.show()

# %% [markdown]
# **Leitura dos resultados.**
#
# - Partição: silhueta média de 0,166 (DP 0,112); 4,7% dos objetos têm silhueta negativa, ou seja, estão mais perto de outro grupo do que do seu.
# - Por grupo: o grupo 4 é o mais compacto (0,219, nenhum objeto negativo), seguido do grupo 3 (0,183). Os grupos 0 e 5 se misturam mais com os vizinhos: 10,8% e 12,4% dos objetos negativos, com silhuetas médias de 0,103 e 0,155.
# - Tamanhos: de 13,0% a 22,4% dos usuários, todos acima do mínimo de 2% para P2.
#
# **Consequência:** os grupos 0 e 5 têm a borda mais misturada.

# %% [markdown]
# #### Teste de Monte Carlo no k\*
#
# A comparação da 4.2 usa 10 réplicas de cada linha de base, e com elas o menor p possível é 1/11 ≈ 0,09. Para dar um valor-p à conclusão, o k\* escolhido é testado contra 99 réplicas novas de cada linha de base (sementes próprias), com o mesmo procedimento: k-médias com k\* grupos e 10 inícios nos 5.000 pontos, e a silhueta nos mesmos pontos. O p é a fração das 100 partições (as 99 réplicas e os usuários) com silhueta pelo menos igual à dos usuários: p = (1 + réplicas ≥ usuários) / 100. Rejeitar a nuvem normal mostra que os usuários não são uma nuvem única com a mesma covariância; não prova que os grupos sejam naturais, porque marginais assimétricas também a rejeitam. O teste não muda o k\*.

# %%
# [4.2-c] Teste de Monte Carlo no k*: silhueta dos usuários contra 99 réplicas de cada linha de base
R_MONTE_CARLO = 99
sil_usuarios_amostra = float(linha_k["silhueta (ajuste na amostra)"])
linhas_mc, silhuetas_mc = [], {}
for deslocamento, tipo in [(0, "normal"), (1000, "uniforme")]:
    valores = np.array([silhueta_kmedias(conjuntos_nulos(X_p1_principal, tipo, len(idx_p1), 50_000 + deslocamento + r), k_estrela)
                        for r in range(R_MONTE_CARLO)])
    silhuetas_mc[tipo] = valores
    p_mc = (1 + int((valores >= sil_usuarios_amostra).sum())) / (R_MONTE_CARLO + 1)
    z_mc = (sil_usuarios_amostra - valores.mean()) / valores.std(ddof=1)
    linhas_mc.append((tipo, R_MONTE_CARLO, valores.mean(), valores.std(ddof=1), valores.max(), sil_usuarios_amostra, z_mc, p_mc))
tabela_mc = pd.DataFrame(linhas_mc, columns=["linha de base", "réplicas", "silhueta média", "DP", "máximo",
                                             "silhueta dos usuários", "z", "p"])
print(f"Teste de Monte Carlo no k* = {k_estrela} (amostra fixa de {len(idx_p1):,} pontos; 10 inícios do k-médias):")
print(tabela_mc.round(4).to_string(index=False))
p_normal = float(tabela_mc.loc[tabela_mc["linha de base"] == "normal", "p"].iloc[0])
print(f"p contra a nuvem normal: {p_normal:.2f}")
acima_todos = varredura_principal["silhueta (ajuste na amostra)"] > varredura_principal["nulo normal: máx"]
print("k (de 2 a 12) em que a silhueta dos usuários passa da maior das 10 réplicas normais da 4.2:",
      [int(k) for k in varredura_principal.loc[acima_todos, "k"]])

fig, ax = plt.subplots(figsize=(11, 4.8))
for tipo, cor in [("normal", "#7656a5"), ("uniforme", "#999999")]:
    v = silhuetas_mc[tipo]
    ax.hist(v, bins=20, color=cor, alpha=.6, label=f"nuvem {tipo}: μ = {dec(v.mean(), 3)}; DP = {dec(v.std(ddof=1), 3)}")
    ax.axvline(v.mean(), color=cor, lw=1.2)
ax.axvline(sil_usuarios_amostra, color="crimson", lw=2, label=f"usuários: {dec(sil_usuarios_amostra, 3)}")
ax.set(title=f"Silhueta com k = {k_estrela} em 99 réplicas de cada linha de base × usuários (5.000 pontos)",
       xlabel="silhueta média da partição", ylabel="réplicas")
ax.legend(fontsize=8)
ax.grid(alpha=.2)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Leitura dos resultados.**
#
# - Contra a nuvem normal, as 99 réplicas têm silhueta média de 0,122 (DP 0,002) e máxima de 0,126. A dos usuários é 0,167, 23 desvios-padrão acima da média das réplicas. Nenhuma réplica a alcança, e p = 0,01, o menor valor possível com 99 réplicas.
# - Contra os pontos uniformes, a média das réplicas é 0,137 e a máxima 0,143; de novo p = 0,01 (z = 18,3).
# - Em todos os k de 2 a 12, a silhueta dos usuários passa da maior das 10 réplicas normais da 4.2. Com 10 réplicas, isso dá p = 1/11 ≈ 0,09 em cada k; o teste com 99 réplicas foi feito só no k\*, e em k = 2 a margem é pequena (0,181 contra 0,178).
#
# **Consequência:** a partição em 6 grupos tem uma estrutura que uma nuvem única com a mesma covariância não produz (p = 0,01). O teste não diz que os grupos são separados: a silhueta de 0,167 continua baixa.

# %% [markdown]
# ### 4.3 Agrupamento hierárquico e comparação das partições
#
# O agrupamento aglomerativo começa com cada usuário num grupo e, a cada passo, junta os dois grupos mais próximos. A distância entre grupos depende da ligação: simples (o par de objetos mais próximo), completa (o par mais distante) e média (a média de todos os pares). Ele precisa da matriz de distâncias, que guarda um valor para cada par de usuários, n(n − 1)/2 valores, e cresce com n²; a célula calcula o tamanho dela com todos os usuários e com a amostra fixa de 5.000, onde o hierárquico roda. O dendrograma é cortado de dois jeitos: no k\* do k-médias, para comparar as partições, e no maior salto entre fusões sucessivas (uma mudança grande de j para j − 1 grupos indica que j é um bom número de grupos), entre 2 e 12 grupos. As partições são comparadas pelo índice Rand, pelo Jaccard e pelo ARI, que desconta a concordância esperada ao acaso. Como o hierárquico só vê a amostra, o k-médias também é ajustado só na amostra, para conferir se a comparação muda.

# %%
# [4.3] Hierárquico aglomerativo (ligação simples, completa e média) na amostra fixa e comparação com o k-médias
amostra_p1 = X_p1_principal[idx_p1]
n_amostra, n_total = len(amostra_p1), len(X_p1_principal)
pares_total, pares_amostra = n_total * (n_total - 1) // 2, n_amostra * (n_amostra - 1) // 2
print(f"Matriz de distâncias (um valor por par, n(n − 1)/2): {pares_total:,} pares com todos os usuários "
      f"({pares_total * 8 / 1024 ** 3:.1f} GiB em float64); {pares_amostra:,} pares na amostra fixa "
      f"({pares_amostra * 8 / 1024 ** 2:.1f} MiB)")

# O hierárquico só vê a amostra; o k-médias também é ajustado só nela, para conferir se a comparação muda.
grupos_km_amostra = kmedias(amostra_p1, k_estrela).labels_
print(f"k-médias (k = {k_estrela}) ajustado só na amostra × ajustado em todos os usuários: "
      f"ARI = {adjusted_rand_score(grupos_amostra, grupos_km_amostra):.4f}")

hierarquias, particoes_hier, silhuetas_hier, saltos_hier, j_salto_hier, linhas_hier = {}, {}, {}, {}, {}, []
for ligacao, metodo in [("simples", "single"), ("completa", "complete"), ("média", "average")]:
    Z = linkage(amostra_p1, method=metodo, metric="euclidean")
    hierarquias[ligacao] = Z
    # Linha t de Z deixa n − 1 − t grupos; o salto para j grupos é a altura da fusão j → j − 1 menos a da fusão j + 1 → j.
    saltos_hier[ligacao] = {j: float(Z[n_amostra - j, 2] - Z[n_amostra - j - 1, 2]) for j in K_VALORES}
    j_salto_hier[ligacao] = max(saltos_hier[ligacao], key=saltos_hier[ligacao].get)
    for corte, j in [("k* do k-médias", k_estrela), ("maior salto", j_salto_hier[ligacao])]:
        rotulos = fcluster(Z, t=j, criterion="maxclust") - 1
        tamanhos = np.bincount(rotulos)
        sil_vals = silhouette_samples(amostra_p1, rotulos) if len(tamanhos) > 1 else np.full(n_amostra, np.nan)
        particoes_hier[(ligacao, corte)], silhuetas_hier[(ligacao, corte)] = rotulos, sil_vals
        rand, jac = rand_jaccard(rotulos, grupos_amostra)
        linhas_hier.append((ligacao, corte, len(tamanhos), 100 * tamanhos.max() / n_amostra, 100 * tamanhos.min() / n_amostra,
                            int((tamanhos < 0.02 * n_amostra).sum()), np.nanmean(sil_vals), 100 * np.mean(sil_vals < 0),
                            rand, jac, adjusted_rand_score(rotulos, grupos_amostra),
                            adjusted_rand_score(rotulos, grupos_km_amostra)))
tabela_hier = pd.DataFrame(linhas_hier, columns=["ligação", "corte", "grupos", "maior grupo %", "menor grupo %",
                                                 "grupos com menos de 2%", "silhueta", "% negativos", "Rand × k-médias",
                                                 "Jaccard × k-médias", "ARI × k-médias", "ARI × k-médias da amostra"])
print(f"\nHierárquico na amostra fixa de {n_amostra:,} usuários; comparação com a partição do k-médias (k = {k_estrela}) "
      "nos mesmos usuários")
print(tabela_hier.round(4).to_string(index=False))
print(f"Referência: k-médias com k = {k_estrela}, silhueta {sil_objetos.mean():.4f} ({100 * (sil_objetos < 0).mean():.2f}% "
      "negativos) na mesma amostra")
tabela_saltos = pd.DataFrame(saltos_hier).rename_axis("j grupos")
print("\nSalto entre fusões sucessivas (altura da fusão de j para j − 1 grupos menos a de j + 1 para j):")
print(tabela_saltos.round(4).to_string())
print("Maior salto entre 2 e 12 grupos:", {lig: int(j) for lig, j in j_salto_hier.items()})
j_completa = j_salto_hier["completa"]
if j_completa != k_estrela:
    km_mesmo_k = modelos_principal[j_completa].labels_[idx_p1]
    print(f"Ligação completa com {j_completa} grupos × k-médias com {j_completa} grupos: "
          f"ARI = {adjusted_rand_score(particoes_hier[('completa', 'maior salto')], km_mesmo_k):.4f}; "
          f"silhueta do k-médias com {j_completa} grupos = {silhouette_samples(amostra_p1, km_mesmo_k).mean():.4f}")
linha_media = tabela_hier[(tabela_hier["ligação"] == "média") & (tabela_hier["corte"] == "k* do k-médias")].iloc[0]
print(f"ARI k-médias × hierárquico (ligação média, corte no k*): {linha_media['ARI × k-médias']:.4f}")

fig, axes = plt.subplots(1, 3, figsize=(22, 5.5))
for ax, (ligacao, Z) in zip(axes, hierarquias.items()):
    altura = lambda j: (Z[n_amostra - j, 2] + Z[n_amostra - j - 1, 2]) / 2
    dendrogram(Z, truncate_mode="lastp", p=30, ax=ax, no_labels=True, color_threshold=altura(k_estrela))
    ax.axhline(altura(k_estrela), color="crimson", ls="--", label=f"corte em {k_estrela} grupos (k*)")
    if j_salto_hier[ligacao] != k_estrela:
        ax.axhline(altura(j_salto_hier[ligacao]), color="#1f4e79", ls="-.",
                   label=f"maior salto: {j_salto_hier[ligacao]} grupos")
    ax.set(title=f"Dendrograma, ligação {ligacao} (últimas 30 fusões; amostra de {milhar(n_amostra)})",
           xlabel="grupos (as folhas juntam vários usuários)", ylabel="distância entre os grupos fundidos")
    ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Leitura dos resultados.**
#
# - Tamanho da matriz: com os 162.541 usuários, seriam 13,2 bilhões de pares (98,4 GiB); na amostra, 12,5 milhões (95,3 MiB).
# - Amostra: o k-médias ajustado só na amostra concorda com o ajustado em todos os usuários (ARI 0,937), e comparar o hierárquico com um ou com outro dá quase os mesmos índices (na ligação completa, ARI de 0,345 e 0,353). As diferenças abaixo não vêm de o k-médias ter visto todos os usuários.
# - Ligação simples e média: em 6 grupos, um grupo fica com 99,9% (simples) e 99,3% (média) da amostra, e os outros 5 têm menos de 2% cada. Essas ligações separam alguns usuários isolados da borda e deixam o núcleo inteiro junto; a concordância com o k-médias é nula (ARI de 0,000).
# - Ligação completa: é a única que divide o núcleo. Em 6 grupos, o maior tem 33,1% da amostra e nenhum fica abaixo de 2%, mas a silhueta é 0,092, com 27,5% dos objetos negativos, contra 0,166 e 4,7% no k-médias. A concordância com o k-médias é parcial: Rand 0,793, Jaccard 0,309 e ARI 0,345. O Rand é bem maior que os outros dois porque conta também os pares separados nas duas partições, que são a maioria com 6 grupos; o ARI desconta a concordância esperada ao acaso.
# - Maior salto: nas três ligações, o maior salto entre 2 e 12 grupos indica 3 grupos. Na completa, esse salto (0,099) quase empata com o de 2 grupos (0,098), então o corte em 3 não é nítido. Com 3 grupos, a silhueta da completa cai para 0,077, e a concordância com o k-médias de 3 grupos é baixa (ARI 0,158; o k-médias com 3 grupos tem silhueta 0,170).

# %% [markdown]
# #### Silhueta por grupo e correspondência com o k-médias
#
# A silhueta da partição é uma média e pode esconder uma partição em que quase todos ficam num bloco e poucos usuários isolados formam os outros grupos. A célula mostra, para o corte no k\*, o tamanho, a silhueta e a fração de atípicos (marcados em 3.8-b) de cada grupo; decompõe a silhueta do maior grupo em a (distância média aos outros membros do grupo) e b (distância média ao grupo vizinho mais próximo), conferindo a conta contra a da biblioteca; e cruza os grupos da ligação completa com os do k-médias.

# %%
# [4.3-b] Silhueta por grupo, atípicos e correspondência entre a ligação completa e o k-médias (corte no k*)
atipicos_amostra = perfil_rev_pd["atipico_rev_sem_dp"].to_numpy()[idx_p1]
print(f"Atípicos da 3.8-b na amostra fixa: {int(atipicos_amostra.sum())} de {n_amostra:,} ({100 * atipicos_amostra.mean():.2f}%)")
linhas_grupo = []
for ligacao in hierarquias:
    rotulos, sils = particoes_hier[(ligacao, "k* do k-médias")], silhuetas_hier[(ligacao, "k* do k-médias")]
    for g in np.unique(rotulos):
        m = rotulos == g
        linhas_grupo.append((ligacao, int(g), int(m.sum()), 100 * m.mean(), float(sils[m].mean()),
                             100 * float(np.mean(sils[m] < 0)), 100 * float(atipicos_amostra[m].mean())))
tabela_grupos_hier = (pd.DataFrame(linhas_grupo, columns=["ligação", "grupo", "usuários", "% da amostra", "silhueta média",
                                                          "% negativos", "% atípicos"])
                      .sort_values(["ligação", "usuários"], ascending=[True, False]))
print(f"\nGrupos de cada ligação no corte em {k_estrela} grupos:")
print(tabela_grupos_hier.round(4).to_string(index=False))


def decompor_silhueta(D, rotulos):
    """a = distância média aos outros membros do grupo; b = menor distância média a outro grupo; s = (b − a) / máx(a, b)."""
    grupos, inverso = np.unique(rotulos, return_inverse=True)
    tamanhos = np.bincount(inverso)
    medias = np.column_stack([D[:, inverso == c].mean(axis=1) for c in range(len(grupos))])
    proprio = medias[np.arange(len(rotulos)), inverso]
    a = np.where(tamanhos[inverso] > 1, proprio * tamanhos[inverso] / np.maximum(tamanhos[inverso] - 1, 1), 0.0)
    medias[np.arange(len(rotulos)), inverso] = np.inf
    b = medias.min(axis=1)
    s = np.where(tamanhos[inverso] > 1, (b - a) / np.maximum(a, b), 0.0)  # grupo de um só usuário: silhueta 0
    assert np.allclose(s, silhouette_samples(D, rotulos, metric="precomputed"))
    maior = inverso == np.argmax(tamanhos)
    return maior, a, b, s


D_amostra = squareform(pdist(amostra_p1))
linhas_decomp = []
for nome, rotulos in [("simples", particoes_hier[("simples", "k* do k-médias")]),
                      ("média", particoes_hier[("média", "k* do k-médias")]),
                      ("k-médias", grupos_amostra)]:
    maior, a, b, s = decompor_silhueta(D_amostra, rotulos)
    linhas_decomp.append((nome, 100 * maior.mean(), a[maior].mean(), b[maior].mean(), s.mean(), int((~maior).sum()),
                          100 * atipicos_amostra[~maior].mean()))
del D_amostra
print("\nDecomposição da silhueta no maior grupo (a, b e silhueta conferidos contra a biblioteca):")
print(pd.DataFrame(linhas_decomp, columns=["partição", "maior grupo %", "a médio no maior grupo", "b médio no maior grupo",
                                           "silhueta da partição", "usuários fora do maior grupo",
                                           "% atípicos fora do maior grupo"]).round(4).to_string(index=False))

contingencia = pd.crosstab(pd.Series(particoes_hier[("completa", "k* do k-médias")], name="ligação completa"),
                           pd.Series(grupos_amostra, name="k-médias"))
print(f"\nLigação completa ({k_estrela} grupos) × k-médias ({k_estrela} grupos), usuários da amostra:")
print(contingencia.to_string())
for g, linha in contingencia.iterrows():
    print(f"  completa {g} ({100 * linha.sum() / n_amostra:.1f}% da amostra): {100 * linha.max() / linha.sum():.1f}% "
          f"no grupo {int(linha.idxmax())} do k-médias")

fig, ax = plt.subplots(figsize=(10, 6))
proporcao = 100 * contingencia.div(contingencia.sum(axis=1), axis=0)
imagem = ax.imshow(proporcao.to_numpy(), cmap="Blues", vmin=0, vmax=100, aspect="auto")
for i in range(contingencia.shape[0]):
    for j in range(contingencia.shape[1]):
        ax.text(j, i, f"{contingencia.iloc[i, j]}\n({proporcao.iloc[i, j]:.0f}%)".replace(".", ","), ha="center", va="center",
                fontsize=8, color="white" if proporcao.iloc[i, j] >= 50 else "#111111")
ax.set_xticks(range(contingencia.shape[1]), [f"k-médias {c}" for c in contingencia.columns])
ax.set_yticks(range(contingencia.shape[0]),
              [f"completa {g} ({100 * contingencia.loc[g].sum() / n_amostra:.1f}%)".replace(".", ",") for g in contingencia.index])
ax.set_title(f"Para onde vão os usuários de cada grupo da ligação completa (k = {k_estrela}; % da linha)")
fig.colorbar(imagem, ax=ax, shrink=.85, label="% da linha")
plt.tight_layout()
plt.show()

# %% [markdown]
# **Leitura dos resultados.**
#
# - Silhueta das ligações simples e média: na simples, os 5 grupos pequenos são usuários sozinhos, todos atípicos da 3.8-b, contra 0,72% de atípicos na amostra; a silhueta de um grupo de um só usuário é 0 por definição. A silhueta de 0,341 vem do bloco de 99,9%: dentro dele, a distância média de cada usuário aos outros é a = 0,445, e ao grupo vizinho, que é um desses isolados, b = 0,687. Ela mede o quanto o bloco está longe dos isolados, e não uma divisão do núcleo. Na média, os 5 grupos pequenos somam 33 usuários, 27,3% deles atípicos (38 vezes a taxa da amostra), e no bloco de 99,3% a = 0,443 e b = 0,542.
# - Ligação completa, grupo a grupo: dois grupos da completa correspondem a grupos do k-médias. Um, com 5,3% da amostra, fica 98,9% no grupo 5 (ação, aventura e ficção) e tem a maior silhueta (0,220); outro, com 22,2%, fica 71,2% no grupo 3 (suspense e crime). Os demais misturam grupos do k-médias, e dois deles têm silhueta perto de zero (0,021 e 0,020, com 41,5% e 40,4% dos objetos negativos). O grupo 0 do k-médias (notas variadas e baixas) não tem correspondente: seus usuários se espalham por cinco grupos da completa.
#
# **Consequência:** o hierárquico confirma o quadro da 3.7: um núcleo denso, sem cortes naturais, e uma borda de usuários isolados, em boa parte os atípicos da 3.8-b. A ligação completa, a única que divide o núcleo, concorda só em parte com o k-médias e tem silhueta menor. A partição de P1 continua a do k-médias, que tem a maior silhueta entre as que dividem o núcleo e é estável (4.2).

# %% [markdown]
# #### DBSCAN: grupos por densidade
#
# O DBSCAN forma grupos de pontos com vizinhança densa (pelo menos minPts pontos num raio eps) e marca como ruído quem não está perto de nenhuma região densa. Não recebe o número de grupos. Com minPts = 2·d′ = 14, o raio eps é o joelho da curva ordenada da distância que cada usuário precisa para ter 14 pontos na vizinhança, contando ele mesmo: o ponto da curva mais distante da reta que liga o primeiro ao último ponto. A sensibilidade a eps (× 0,8 e × 1,2) é só descritiva. Roda na mesma amostra fixa de 5.000 usuários.

# %%
# [4.3-c] DBSCAN na amostra fixa: eps pelo joelho da curva de distâncias, ruído e comparação com o k-médias
from sklearn.cluster import DBSCAN
MIN_PTS = 2 * X_p1_principal.shape[1]
dist_minpts = np.sort(NearestNeighbors(n_neighbors=MIN_PTS).fit(amostra_p1).kneighbors(amostra_p1)[0][:, -1])
x_norm = np.linspace(0, 1, len(dist_minpts))
y_norm = (dist_minpts - dist_minpts[0]) / (dist_minpts[-1] - dist_minpts[0])
i_joelho = int(np.argmax(x_norm - y_norm))  # curva crescente e convexa: o joelho fica abaixo da diagonal
eps_joelho = float(dist_minpts[i_joelho])
linhas_db = []
for fator in (0.8, 1.0, 1.2):
    rotulos_db = DBSCAN(eps=eps_joelho * fator, min_samples=MIN_PTS).fit_predict(amostra_p1)
    nao_ruido = rotulos_db >= 0
    grupos_db = np.unique(rotulos_db[nao_ruido])
    sil_db = (silhouette_samples(amostra_p1[nao_ruido], rotulos_db[nao_ruido]).mean() if len(grupos_db) > 1 else np.nan)
    maior_db = 100 * np.bincount(rotulos_db[nao_ruido]).max() / n_amostra if nao_ruido.any() else np.nan
    ari_db = adjusted_rand_score(grupos_amostra[nao_ruido], rotulos_db[nao_ruido]) if len(grupos_db) > 1 else np.nan
    linhas_db.append((fator, eps_joelho * fator, len(grupos_db), 100 * (~nao_ruido).mean(), maior_db, sil_db, ari_db,
                      100 * atipicos_amostra[~nao_ruido].mean() if (~nao_ruido).any() else np.nan))
tabela_db = pd.DataFrame(linhas_db, columns=["fator de eps", "eps", "grupos", "% ruído", "maior grupo % da amostra",
                                             "silhueta sem ruído", "ARI × k-médias (sem ruído)", "% atípicos no ruído"])
print(f"DBSCAN com minPts = {MIN_PTS}; eps pelo joelho = {eps_joelho:.4f} (posição {i_joelho + 1:,} de {len(dist_minpts):,})")
print(tabela_db.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(np.arange(1, len(dist_minpts) + 1), dist_minpts, color="#4682a9")
ax.axhline(eps_joelho, color="crimson", ls="--", label=f"eps no joelho = {dec(eps_joelho, 3)}")
ax.axvline(i_joelho + 1, color="crimson", ls=":", lw=1)
ax.set(title=f"Distância para ter {MIN_PTS} pontos na vizinhança, em ordem crescente (amostra de {milhar(n_amostra)})",
       xlabel="usuários (ordenados)", ylabel="distância")
ax.legend(fontsize=8)
ax.grid(alpha=.2)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Leitura dos resultados.**
#
# - O joelho da curva fica em eps = 0,207 (posição 4.555 de 5.000). Com esse raio, o DBSCAN encontra um grupo só, com 97,4% da amostra, e marca 2,6% como ruído. Desse ruído, cerca de 27% são atípicos da 3.8-b, contra 0,72% na amostra. Com um grupo só, a silhueta sem o ruído e o ARI com o k-médias, previstos no desenho, não se definem (NaN na tabela).
# - Com eps 20% menor, o ruído sobe para 9,0%; com eps 20% maior, cai para 0,8%. Nos três raios, há um grupo só.
#
# **Consequência:** por densidade, não há regiões vazias separando grupos de usuários. Eles formam um núcleo contínuo, com uma borda rala onde ficam os atípicos, como já indicavam o Hopkins (3.7-b) e as ligações simples e média (4.3). Os grupos do k-médias dividem esse núcleo; não são aglomerados separados por vazios.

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
      f"{int(sem_atip.sum()):,} usuários não atípicos; deslocamento dos centroides: até {deslocamento.max():.4f} "
      f"(a distância típica entre centroides é {escala_centros:.4f})")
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
# - Atípicos: sem os 1.070 atípicos da entrada principal, a partição quase não muda: ARI de 0,985 nos 161.471 demais usuários, e os centroides se deslocam no máximo 0,005, contra uma distância típica de 0,342 entre centroides. Os atípicos se espalham por todos os grupos (de 0,27% a 1,13% de cada um).
# - Outras entradas: as três entradas chegam a k\* = 6 pela mesma regra. A principal tem o maior ganho sobre a nuvem normal (0,044) e a maior estabilidade (0,961). O revisado com os desvios relativos tem ganho parecido (0,042), mas é menos estável (0,814), e sua partição em 6 grupos concorda muito com a principal (ARI 0,914): os desvios relativos acrescentam ruído, mas quase não mudam os grupos. O vetor base tem o menor ganho (0,031) e uma partição bem diferente (ARI 0,306). Isso é esperado: ele não tem atividade, popularidade, época nem diversidade, e conta mais de uma vez os filmes com vários gêneros (a nota média, que ele tem, faz o papel do viés).
#
# **Consequência:** a partição é robusta aos atípicos e à presença dos desvios relativos, e a entrada principal fica a mesma. A diferença em relação ao vetor base mostra que os atributos derivados mudam os grupos; a 4.5 mostra que a atividade é o atributo que mais os separa.

# %% [markdown]
# ### 4.5 Descrição dos grupos (perfis)
#
# Cada grupo é descrito pelos atributos do vetor revisado na escala original, inclusive os que ficaram fora da entrada (nota média e desvios relativos). A diferença de cada grupo para a média geral é dada em desvios-padrão do atributo, e o η² diz que fração da variância de cada atributo é explicada pelos grupos. A associação entre grupo e atividade é medida pelo V de Cramér entre o grupo e o quintil de atividade: quem avalia pouco tem proporções mais ruidosas, e um grupo poderia se formar só por isso.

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
ordem_pontos = np.random.default_rng(42).permutation(len(amostra_cp))  # ordem sorteada: nenhum grupo fica escondido sob os outros
ax.scatter(amostra_cp[ordem_pontos, 0], amostra_cp[ordem_pontos, 1], s=4, alpha=.5,
           color=[cores_grupo[g % len(cores_grupo)] for g in grupos_amostra[ordem_pontos]])
for g in range(k_estrela):
    ax.scatter([], [], s=4, color=cores_grupo[g % len(cores_grupo)], label=f"grupo {g}")
ax.set(title=f"Grupos no plano CP1 × CP2 da entrada principal (amostra de {milhar(len(idx_p1))})", xlabel="CP1", ylabel="CP2")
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
# | 3 | 36.453 (22,4%) | suspense e crime em filmes populares: Thriller +1,02, Crime +0,85, popularidade +0,67 | 3,82 | 46 |
# | 4 | 35.098 (21,6%) | muito ativos e ecléticos: atividade +1,40, diversidade +0,63, popularidade −0,60 (veem filmes menos populares) | 3,54 | 318 |
# | 5 | 24.175 (14,9%) | ação, aventura e ficção: Adventure +1,56, Sci-Fi +1,27, Action +1,16 | 3,90 | 64 |
#
# - O que separa os grupos (η²): a atividade é o atributo mais explicado pelos grupos (0,548), seguida de Adventure (0,540), Drama (0,513), Action (0,477) e Comedy (0,412). Horror (0,038) e os gêneros raros (0,074) quase não separam os grupos.
# - Atividade: o V de Cramér entre grupo e quintil de atividade é 0,396. O grupo 4 reúne quem avalia muito (mediana de 318 avaliações, contra 46 a 64 nos demais); nos outros cinco, a diferença é de gosto ou de forma de dar notas.
# - Desvios relativos: as médias por grupo ficam perto de zero em todos (de −0,081 a +0,012) e não distinguem os perfis, o que é coerente com terem ficado fora da entrada.
# - Projeção: no plano CP1 × CP2 (pontos em ordem sorteada), os grupos 3, 4 e 5 ocupam regiões diferentes e se tocam nas fronteiras. Os grupos 1 e 2 se sobrepõem, porque o que os separa (Comedy contra Drama) está no CP5, e o grupo 0 se mistura aos outros no centro, porque o que o distingue (desvio-padrão da nota e viés) está no CP4 (3.8-b). O plano mostra 2 dos 7 componentes.
#
# **Limitação:** um grupo é definido pela atividade, e não pelo gosto. Isso foi aceito ao incluir a atividade no vetor revisado, mas deve ser lembrado ao comparar os grupos em P2: quem está no grupo 4 tem muito mais filmes por transação.
#
# **Consequência:** os seis grupos têm perfis interpretáveis, cinco de gosto ou de forma de dar notas e um de atividade, e todos têm tamanho para P2.

# %% [markdown]
# #### Validação com atributos externos e filmes característicos de cada grupo
#
# Dois testes de que os grupos descrevem algo além dos atributos que os formaram:
#
# - Atributos que não entraram na formação: fração de notas de meio ponto, ano da primeira avaliação e período de atividade (log10 de 1 + dias entre a primeira e a última avaliação). Se os grupos diferem nesses atributos, eles capturam comportamento que a entrada não continha. O teste de Kruskal-Wallis compara os 6 grupos, e o tamanho de efeito é ε² = (H − k + 1) / (n − k) (a forma η²_H dessa medida; com n tão grande, coincide com H / (n − 1) até a terceira casa): abaixo de 0,01 desprezível; de 0,01 a 0,06 pequeno; de 0,06 a 0,14 médio; 0,14 ou mais grande. (Um teste nos atributos de entrada seria circular: os grupos foram feitos para diferir neles.)
# - Filmes característicos: entre os filmes com avaliação positiva (nota ≥ 4,0) de pelo menos 5% dos usuários do grupo, os 5 com maior lift do grupo: a fração do grupo que gostou do filme dividida pela fração de todos os usuários que gostaram. Esses filmes ajudam a nomear os perfis e antecipam as regras por grupo da P2.

# %%
# [4.5-b] Validação com atributos externos (fora da entrada) e filmes característicos de cada grupo
grupo_spark = spark.createDataFrame(pd.DataFrame({"userId": perfil_rev_pd["userId"].astype(int),
                                                  "grupo_p1": grupo_p1.astype(int)}))
externos = (ratings_clean.groupBy("userId").agg(
        F.avg(((F.col("rating") * 2) % 2 == 1).cast("double")).alias("frac_meio_ponto"),
        F.year(F.min("rating_datetime")).alias("ano_primeira_avaliacao"),
        F.log10(1 + (F.max("timestamp") - F.min("timestamp")) / 86400).alias("log_dias_atividade"))
    .toPandas().set_index("userId").reindex(perfil_rev_pd["userId"].to_numpy()))
assert externos.notna().all().all()
linhas_ext = []
for atributo in externos.columns:
    amostras_grupo = [externos[atributo].to_numpy()[grupo_p1 == g] for g in range(k_estrela)]
    h_kw, p_kw = stats.kruskal(*amostras_grupo)
    epsilon2 = (h_kw - k_estrela + 1) / (len(grupo_p1) - k_estrela)
    linhas_ext.append((atributo, *[float(np.median(a)) for a in amostras_grupo], h_kw, p_kw, epsilon2))
tabela_ext = pd.DataFrame(linhas_ext, columns=["atributo"] + [f"mediana grupo {g}" for g in range(k_estrela)] + ["H", "p", "ε²"])
print("Atributos que não entraram na formação dos grupos: mediana por grupo, Kruskal-Wallis e ε²")
print(tabela_ext.round(4).to_string(index=False))
for atributo, entrada in [("ano_primeira_avaliacao", "ano_medio_lancamento"), ("log_dias_atividade", "atividade_log")]:
    rho = stats.spearmanr(externos[atributo].to_numpy(), perfil_rev_pd[entrada].to_numpy()).statistic
    print(f"{atributo} × {entrada} (atributo da entrada): Spearman {rho:.3f}")

positivas_grupo = (ratings_clean.filter(F.col("rating") >= 4.0).join(F.broadcast(grupo_spark), "userId")
                   .groupBy("grupo_p1", "movieId").count().toPandas())
usuarios_grupo = pd.Series(np.bincount(grupo_p1, minlength=k_estrela))
positivas_total = positivas_grupo.groupby("movieId")["count"].sum()
positivas_grupo["sup_grupo"] = positivas_grupo["count"] / positivas_grupo["grupo_p1"].map(usuarios_grupo)
positivas_grupo["sup_global"] = positivas_grupo["movieId"].map(positivas_total) / len(grupo_p1)
positivas_grupo["lift"] = positivas_grupo["sup_grupo"] / positivas_grupo["sup_global"]
titulos = movies_clean.select("movieId", "title").toPandas().set_index("movieId")["title"]
print("\nFilmes característicos (avaliação positiva de pelo menos 5% do grupo; maior lift do grupo):")
for g in range(k_estrela):
    top = (positivas_grupo[(positivas_grupo["grupo_p1"] == g) & (positivas_grupo["sup_grupo"] >= 0.05)]
           .sort_values(["lift", "movieId"], ascending=[False, True]).head(5))
    print(f"  grupo {g}: " + "; ".join(f"{titulos[m]} (lift {l:.2f}; {100 * s:.1f}% do grupo, {100 * sg:.1f}% de todos)"
                                      for m, l, s, sg in zip(top["movieId"], top["lift"], top["sup_grupo"], top["sup_global"])))

# %% [markdown]
# **Leitura dos resultados.**
#
# - Os grupos diferem nos três atributos que não entraram na formação. Pelas faixas fixadas, o efeito é médio no ano da primeira avaliação (ε² = 0,093) e na fração de notas de meio ponto (0,061), e grande no período de atividade (0,238).
# - O ano da primeira avaliação mostra gerações de usuários. A mediana é 2015 no grupo 5 (ação, aventura e ficção), mas 2002 e 2003 nos grupos 1 (drama) e 2 (comédia e romance). A mediana da fração de meio ponto é 0 nesses dois grupos, contra 0,35 e 0,40 nos grupos 5 e 4.
# - No grupo 4, a mediana do período de atividade é de cerca de 113 dias (log10 de 1 + dias = 2,06); nos outros grupos, menos de um dia.
# - Os filmes característicos combinam com os perfis. No grupo 5, são filmes da Marvel de 2013 a 2017 (lift de 3,3 a 3,5), coerentes com a entrada recente. No grupo 1, dramas de autor dos anos 1990 (Secrets & Lies; Three Colors: Blue e Three Colors: Red, da trilogia das Cores). No grupo 2, comédias românticas dos anos 1990. No grupo 3, suspenses dos anos 1990 (Outbreak, Crimson Tide). No grupo 4, filmes pouco populares (lift de 3,6 a 3,8, com avaliação positiva de 1,4% a 1,8% de todos os usuários); nesse grupo, o lift alto mistura gosto e atividade, porque usuários que avaliam muitos filmes dão nota positiva a mais filmes. No grupo 0, nenhum dos filmes com avaliação positiva de pelo menos 5% do grupo tem lift acima de 1 (o maior é 0,71): o grupo gosta de menos filmes que a média, como indica a nota média baixa (3,30).
#
# **Limitação:** dois dos três atributos acompanham atributos da entrada: o período de atividade acompanha o número de avaliações (Spearman 0,654), e o ano da primeira avaliação acompanha o ano médio de lançamento dos filmes avaliados (Spearman 0,551). A fração de meio ponto não acompanha um atributo da entrada, mas também depende da época: as notas de meio ponto só existem desde 2003 (1.6-b), e os grupos 1 e 2, que entraram em 2002 e 2003, têm mediana 0. A época não explica tudo: os grupos 0 e 3 entraram em anos próximos (2005 e 2004) e têm frações bem diferentes (0,29 e 0,06). A época de entrada mistura gosto e catálogo disponível: quem chegou em 2015 viu os lançamentos de 2015.
#
# **Consequência:** os grupos diferem também em atributos que não entraram na formação. Parte da diferença passa pela época de entrada, que em parte repete o ano médio dos filmes, usado na formação; comparando grupos que entraram na mesma época, a fração de meio ponto sugere também uma forma diferente de dar notas.

# %% [markdown]
# #### Medoides dos grupos nas projeções FastMap e PCA clássico
#
# O centroide do k-médias é uma média e não corresponde a nenhum usuário. O medoide é o usuário real do grupo com a menor distância média aos outros usuários do grupo, calculado com todos os membros na entrada principal (7 componentes, distância euclidiana). Esta subseção mostra onde os medoides caem quando os usuários são projetados em duas dimensões por dois métodos de transformação:
#
# - FastMap: cada eixo é a reta entre dois pivôs afastados (A e B), e a coordenada de um usuário E é (d(E,A)² + d(A,B)² − d(E,B)²) / (2·d(A,B)); o segundo eixo repete o procedimento com a distância residual, d′(E,F)² = d(E,F)² − (x_E − x_F)². A distância entre os dois pivôs de cada eixo é mantida; com a distância euclidiana, cada eixo é uma projeção ortogonal, e as demais distâncias só podem diminuir. Os pivôs são escolhidos entre os usuários da amostra fixa: a partir de um usuário sorteado (semente 42), A é o mais distante dele e B o mais distante de A.
# - PCA clássico: escala min-max, centralização, matriz de covariância e projeção nos autovetores de maior autovalor (3.4 e 3.8-b). Na entrada principal, as duas primeiras coordenadas já são os dois primeiros componentes. Minimiza o erro quadrático da projeção.
#
# Com a distância euclidiana, as duas projeções são ortogonais e diferem só no plano escolhido: espera-se que o PCA preserve melhor as distâncias. O FastMap só precisa das distâncias (serve para qualquer função de distância) e faz um número de cálculos proporcional ao de usuários. Os pivôs são os usuários mais afastados e podem ser atípicos; a saída mostra se são.
#
# As duas projeções usam a amostra fixa de 5.000 usuários, mais os 6 medoides e os 6 centroides, projetados com os mesmos eixos. Medidas, fixadas antes de rodar:
#
# - preservação das distâncias: Spearman entre as distâncias na entrada (7 dimensões) e na projeção (2 dimensões), e stress = √(Σ(d − d₂)² / Σd²), com d na entrada e d₂ na projeção (0 = distâncias iguais; a coluna "stress-1" da saída usa esta fórmula, que difere do stress-1 de Kruskal por ter no denominador as distâncias da entrada), em 2.000 usuários sorteados da amostra (semente 42); e a fração da variância da entrada que cada projeção mantém, que é o critério do PCA;
# - separação dos grupos na projeção: silhueta em 2 dimensões, comparada com a silhueta na entrada;
# - posição relativa dos medoides: Spearman entre as 15 distâncias entre medoides na entrada e na projeção;
# - centralidade de cada medoide: fração dos usuários do grupo na amostra cuja distância média aos outros usuários do grupo é menor que a do medoide (0% = o medoide é o mais central), na entrada e em cada projeção.
#
# A projeção com maior Spearman e menor stress é a mais fiel para ler a posição dos medoides; se as duas medidas discordarem, nenhuma é declarada mais fiel. A análise é descritiva: não muda a partição nem o k\*. (O parágrafo sobre as projeções ortogonais e os pivôs atípicos foi acrescentado numa revisão do desenho, antes da execução.)

# %%
# [4.5-c] Medoides dos grupos e onde eles caem nas projeções FastMap e PCA clássico
from scipy.spatial.distance import cdist
from sklearn.metrics import silhouette_score


def medoide(X, bloco=500):
    """Índice do ponto com a menor distância média aos outros (cálculo exato, em blocos)."""
    soma = np.zeros(len(X))
    for i in range(0, len(X), bloco):
        soma[i:i + bloco] = cdist(X[i:i + bloco], X).sum(axis=1)
    media = soma / (len(X) - 1)
    j = int(np.argmin(media))
    return j, float(media[j]), float(np.median(media))


def fastmap(X, k=2, candidatos=None, semente=42):
    """FastMap: em cada eixo, pivôs A e B afastados; coordenada (d(E,A)² + d(A,B)² − d(E,B)²) / (2·d(A,B))."""
    candidatos = np.arange(len(X)) if candidatos is None else np.asarray(candidatos)
    Y, pivos, rng = np.zeros((len(X), k)), [], np.random.default_rng(semente)
    for eixo in range(k):
        def d2(i):  # distância residual ao quadrado de i a todos (tira o que os eixos anteriores já explicam)
            return np.maximum(((X - X[i]) ** 2).sum(axis=1) - ((Y[:, :eixo] - Y[i, :eixo]) ** 2).sum(axis=1), 0)
        inicial = int(rng.choice(candidatos))
        a = int(candidatos[np.argmax(d2(inicial)[candidatos])])
        b = int(candidatos[np.argmax(d2(a)[candidatos])])
        da2, db2 = d2(a), d2(b)
        pivos.append((a, b))
        if da2[b] == 0:  # todas as distâncias residuais são zero: este eixo e os seguintes ficam em 0
            break
        Y[:, eixo] = (da2 + da2[b] - db2) / (2 * np.sqrt(da2[b]))
    return Y, pivos


# Conferência à mão num exemplo pequeno
exemplo = np.array([[2, 10], [2, 5], [8, 4], [5, 8], [7, 5], [6, 4], [1, 2], [4, 9]], dtype=float)
assert medoide(exemplo, bloco=3)[0] == int(np.argmin(squareform(pdist(exemplo)).sum(axis=1)))
assert np.allclose(pdist(fastmap(exemplo, k=2)[0]), pdist(exemplo))
print(f"Conferência: o medoide dos 8 pontos {[tuple(map(int, p)) for p in exemplo]} é "
      f"{tuple(map(int, exemplo[medoide(exemplo)[0]]))}; o FastMap com 2 eixos reproduz as 28 distâncias entre eles\n")

# Medoide de cada grupo, com todos os membros
centroides = modelo_final.cluster_centers_
idx_medoides, linhas_med = [], []
for g in range(k_estrela):
    membros = np.flatnonzero(grupo_p1 == g)
    j, dist_media, mediana_grupo = medoide(X_p1_principal[membros])
    m = int(membros[j])
    idx_medoides.append(m)
    d_centros = np.linalg.norm(centroides - X_p1_principal[m], axis=1)
    outros = np.delete(np.arange(k_estrela), g)
    vizinho = int(outros[np.argmin(d_centros[outros])])
    linhas_med.append((g, len(membros), int(perfil_rev_pd["userId"].iloc[m]), dist_media, mediana_grupo, d_centros[g],
                       d_centros[vizinho], vizinho, int(perfil_rev_pd["n_avaliacoes"].iloc[m]),
                       float(perfil_rev_pd["nota_media"].iloc[m]), perfil_rev_pd["genero_dominante"].iloc[m]))
tabela_med = pd.DataFrame(linhas_med, columns=["grupo", "usuários", "medoide (userId)", "distância média do medoide",
                                               "mediana das distâncias médias", "medoide → centroide do grupo",
                                               "medoide → centroide vizinho", "grupo vizinho", "avaliações",
                                               "nota média", "gênero dominante"])
print("Medoides na entrada principal (distâncias euclidianas em 7 componentes; todos os usuários de cada grupo):")
print(tabela_med.round(4).to_string(index=False))
print(f"Distância típica entre centroides (mediana): {float(np.median(pdist(centroides))):.4f}")
print("\nTrês atributos que mais afastam cada medoide da média geral (diferença em DP do atributo, como na 4.5):")
for g, m in enumerate(idx_medoides):
    dif = (descricao.iloc[m] - media_geral) / dp_geral
    maiores = dif.abs().sort_values(ascending=False).head(3).index
    print(f"  medoide do grupo {g}: " + ", ".join(f"{a} ({dif[a]:+.2f})" for a in maiores))

# Projeções 2D: amostra fixa + medoides + centroides
pontos = np.vstack([X_p1_principal[idx_p1], X_p1_principal[idx_medoides], centroides])
n_am = len(idx_p1)
Y_fastmap, pivos_fm = fastmap(pontos, k=2, candidatos=np.arange(n_am))
Y_todos_eixos = fastmap(pontos, k=pontos.shape[1], candidatos=np.arange(n_am))[0]
assert np.allclose(pdist(Y_todos_eixos[:500]), pdist(pontos[:500]))  # com 7 eixos, o FastMap reproduz as distâncias
projecoes = {"FastMap": Y_fastmap, "PCA clássico": pontos[:, :2]}
print("\nPivôs do FastMap (usuários da amostra fixa):")
for eixo, (a, b) in enumerate(pivos_fm, start=1):
    rot = [f"userId {int(perfil_rev_pd['userId'].iloc[idx_p1[p]])} (grupo {int(grupos_amostra[p])}"
           f"{', atípico' if atipico_p1[idx_p1[p]] else ''})" for p in (a, b)]
    print(f"  eixo {eixo}: A = {rot[0]}; B = {rot[1]}; d(A,B) no eixo = {Y_fastmap[b, eixo - 1] - Y_fastmap[a, eixo - 1]:.4f}")

sub = np.sort(np.random.default_rng(42).choice(n_am, 2000, replace=False))
d_entrada = pdist(pontos[sub])
dm_entrada = pdist(pontos[n_am:n_am + k_estrela])
variancia_entrada = pontos[:n_am].var(axis=0).sum()
linhas_proj = [("entrada (7 dimensões)", 1.0, 0.0, 100.0, silhouette_score(pontos[:n_am], grupos_amostra), 1.0)]
centralidade = {}
for nome, Y in {"entrada (7 dimensões)": pontos, **projecoes}.items():
    frac = []
    for g in range(k_estrela):
        no_grupo = np.flatnonzero((grupos_amostra == g) & (idx_p1 != idx_medoides[g]))  # o medoide não conta como outro
        membros_am = Y[no_grupo]
        media_membros = cdist(membros_am, membros_am).sum(axis=1) / (len(membros_am) - 1)
        media_med = cdist(Y[n_am + g][None, :], membros_am).mean()
        frac.append(100 * float((media_membros < media_med).mean()))
    centralidade[nome] = frac
for nome, Y in projecoes.items():
    d_proj = pdist(Y[sub])
    rho = stats.spearmanr(d_entrada, d_proj).statistic
    stress = float(np.sqrt(((d_entrada - d_proj) ** 2).sum() / (d_entrada ** 2).sum()))
    rho_med = stats.spearmanr(dm_entrada, pdist(Y[n_am:n_am + k_estrela])).statistic
    variancia = 100 * Y[:n_am].var(axis=0).sum() / variancia_entrada
    linhas_proj.append((nome, rho, stress, variancia, silhouette_score(Y[:n_am], grupos_amostra), rho_med))
tabela_proj = pd.DataFrame(linhas_proj, columns=["espaço", "Spearman das distâncias", "stress-1", "% da variância mantida",
                                                 "silhueta", "Spearman entre medoides"])
print("\nPreservação das distâncias e separação dos grupos (amostra fixa; distâncias em 2.000 usuários sorteados):")
print(tabela_proj.round(4).to_string(index=False))
print("\nCentralidade do medoide: % dos usuários do grupo na amostra mais centrais que ele (0% = o mais central)")
print(pd.DataFrame(centralidade, index=[f"grupo {g}" for g in range(k_estrela)]).round(1).to_string())

fig, axes = plt.subplots(1, 2, figsize=(19, 7.5))
ordem_pontos = np.random.default_rng(42).permutation(n_am)
for ax, (nome, Y) in zip(axes, projecoes.items()):
    ax.scatter(Y[ordem_pontos, 0], Y[ordem_pontos, 1], s=4, alpha=.35,
               color=[cores_grupo[g % len(cores_grupo)] for g in grupos_amostra[ordem_pontos]])
    for g in range(k_estrela):
        cor = cores_grupo[g % len(cores_grupo)]
        xc, yc = Y[n_am + k_estrela + g]
        xm, ym = Y[n_am + g]
        ax.plot([xc, xm], [yc, ym], color="black", lw=.8, zorder=3)
        ax.scatter(xm, ym, marker="*", s=320, color=cor, edgecolor="black", linewidth=1.2, zorder=4)
        ax.scatter(xc, yc, marker="X", s=70, color="white", edgecolor="black", linewidth=1, zorder=5)
        ax.annotate(f"M{g}", (xm, ym), xytext=(6, 6), textcoords="offset points", fontsize=11, fontweight="bold")
    for g in range(k_estrela):
        ax.scatter([], [], s=30, color=cores_grupo[g % len(cores_grupo)], label=f"grupo {g}")
    ax.scatter([], [], marker="*", s=150, color="white", edgecolor="black", label="medoide (M)")
    ax.scatter([], [], marker="X", s=80, color="white", edgecolor="black", label="centroide do k-médias")
    if nome == "FastMap":
        for eixo, (a, b) in enumerate(pivos_fm, start=1):
            for letra, p in (("A", a), ("B", b)):
                ax.scatter(*Y[p], marker="D", s=45, facecolor="none", edgecolor="black", zorder=5)
                ax.annotate(f"{letra}{eixo}", Y[p], xytext=(5, -11), textcoords="offset points", fontsize=9)
        ax.scatter([], [], marker="D", s=45, facecolor="none", edgecolor="black", label="pivôs do FastMap")
    ax.set_aspect("equal", adjustable="datalim")
    rho = tabela_proj.set_index("espaço").loc[nome, "Spearman das distâncias"]
    ax.set(title=f"{nome}: amostra de {milhar(n_am)} usuários (Spearman das distâncias = {dec(rho, 2)})",
           xlabel="CP1" if nome == "PCA clássico" else "FastMap: eixo 1", ylabel="CP2" if nome == "PCA clássico" else "FastMap: eixo 2")
    ax.legend(fontsize=8, loc="best")
plt.tight_layout()
plt.show()

# %% [markdown]
# **Leitura dos resultados.**
#
# - Medoides: em todos os grupos, o medoide fica perto do centroide do k-médias (0,032 a 0,053), muito mais perto do que do centroide vizinho (0,248 a 0,304; a distância típica entre centroides é 0,342). A distância média do medoide aos outros membros (0,22 a 0,26) fica bem abaixo da mediana do grupo (0,30 a 0,34), e na amostra cada medoide é também o usuário mais central do grupo na entrada (0% na tabela).
# - Quem são: os medoides dos grupos 0, 1, 2, 4 e 5 têm o traço principal do grupo. O do grupo 4 tem 398 avaliações (atividade +1,54 DP); o do grupo 5 é de aventura e ficção (+1,77 e +1,37 DP); o do grupo 1, de romance e drama; o do grupo 2, de comédia. O do grupo 0 tem o desvio-padrão da nota alto (+1,16 DP), como o grupo, mas também frações altas de gêneros raros (+2,23 DP) e de Action (+1,41 DP). Entre os três maiores desvios do medoide do grupo 3 (diversidade +1,09, Mystery +0,92 e ano médio de lançamento +0,79 DP) não aparecem Thriller nem Crime, que definem o grupo. O medoide é o usuário mais central, e não um usuário médio, e pode ter traços próprios.
# - Preservação: o PCA clássico preserva melhor as distâncias que o FastMap (Spearman 0,752 contra 0,654; stress 0,383 contra 0,474) e mantém mais variância (50,2% contra 39,1%), como esperado para a projeção ortogonal de menor erro. Três dos quatro pivôs do FastMap são atípicos; na figura, eles ficam nas bordas e a nuvem se concentra no meio.
# - Posição dos medoides: o PCA preserva melhor a ordem das distâncias entre os medoides (Spearman 0,868) que o FastMap (0,425). No FastMap, os medoides dos grupos 0, 2, 4 e 1 ficam em fila, na parte de cima do centro, o do 5 à esquerda e o do 3 embaixo. No PCA, os medoides se espalham: os dos grupos 1 e 2 à esquerda, o do 4 em cima, o do 5 à direita, o do 3 embaixo, à direita, e o do 0 no centro.
# - Centralidade: nas duas projeções, cada medoide continua entre os mais centrais do grupo (no máximo 4,7% dos usuários do grupo ficam mais centrais que ele).
# - Separação: a silhueta cai de 0,166 na entrada para 0,092 no PCA e 0,029 no FastMap: em duas dimensões, os grupos se sobrepõem ainda mais.
#
# **Limitação:** as projeções mostram 2 das 7 dimensões (50% e 39% da variância), e a posição dos medoides no plano não substitui as distâncias na entrada. O FastMap depende dos pivôs, escolhidos entre usuários extremos (aqui, quase todos atípicos).
#
# **Consequência:** o medoide confirma o centroide: cada grupo tem um usuário real perto do centro, que em cinco dos seis grupos tem o traço principal do grupo e serve para descrevê-lo por um exemplo real. Para ver os grupos em duas dimensões, o PCA clássico é a projeção mais fiel aqui; com a distância euclidiana, o FastMap perde para o PCA, e sua vantagem aparece quando só se conhecem as distâncias.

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
d2_entrada_5000 = dimensao_correlacao(X_p1_principal, semente=42, n=5000)[0]
print(f"Dentro de cada grupo (até {N_DENTRO:,} usuários) × 5 subconjuntos sorteados do mesmo tamanho; "
      f"D2 da entrada principal em 5.000 usuários sorteados: {d2_entrada_5000:.2f} "
      f"(o D2 de {res_sem_dp['d2']:.2f} da 3.8-b é do min-max de 19 atributos, antes do PCA)")
print(tabela_dentro.round(3).to_string(index=False))

# %% [markdown]
# **Leitura dos resultados.**
#
# - Dimensão de correlação: dentro de cada grupo, D2 vai de 5,08 (grupo 3) a 5,29 (grupo 4), um pouco acima dos subconjuntos sorteados do mesmo tamanho (de 4,96 a 5,07; média 5,00). Todos os grupos ficam com ⌈D2⌉ = 6; nos sorteados, ⌈D2⌉ é 6 na média e 5 no menor. Na mesma entrada, o D2 de 5.000 usuários sorteados é 4,98 (saída acima), dentro da faixa dos sorteados de 2.000; o 6,41 que deu d′ = 7 na 3.8-b foi medido no vetor min-max de 19 atributos, antes do PCA. A comparação usa sorteados do mesmo tamanho para não misturar o efeito do tamanho da amostra.
# - Concentração de distâncias: a variância relativa cai de 0,339 nos sorteados para 0,316 a 0,330 dentro dos grupos: dentro de um grupo, as distâncias ficam mais parecidas entre si.
#
# **Consequência:** o agrupamento tira a variação entre perfis, que é a estrutura de escala grande, e deixa em cada grupo uma nuvem mais homogênea, sem dimensão menor. Os grupos não são subespaços mais simples, e sim partes do mesmo núcleo. Antes do agrupamento (3.5-c), os públicos de cada gênero não pediam outro número de componentes, e os grupos da P1 também não.

# %% [markdown]
# #### Dimensionalidade local de cada usuário
#
# A 4.6 mede a dimensão dentro de cada grupo como um todo. Aqui a medida é local, de cada usuário: o estimador de máxima verossimilhança de Levina e Bickel com os k = 10 a 20 vizinhos mais próximos na entrada principal (média das 11 estimativas), calculado para os 162.541 usuários com uma kd-tree, o índice escolhido na 3.9. O resultado é resumido por grupo da P1 e por gênero dominante (mediana, intervalo interquartil e n), e os grupos são comparados pelo Kruskal-Wallis com ε².

# %%
# [4.6-b] Dimensionalidade intrínseca local (MLE de Levina-Bickel) de cada usuário, por grupo e por gênero dominante
K1_LID, K2_LID = 10, 20
dist_lid = NearestNeighbors(n_neighbors=K2_LID + 1, algorithm="kd_tree").fit(X_p1_principal).kneighbors(X_p1_principal)[0][:, 1:]
dist_lid = np.maximum(dist_lid, 1e-12)
estimativas_lid = [(k - 1) / np.maximum(np.log(dist_lid[:, [k - 1]] / dist_lid[:, :k - 1]).sum(axis=1), 1e-12)
                   for k in range(K1_LID, K2_LID + 1)]
lid_usuario = np.mean(estimativas_lid, axis=0)
del dist_lid
perfil_rev_pd["lid_local"] = lid_usuario


def resumo_lid(chave):
    return (pd.DataFrame({"chave": chave, "lid": lid_usuario}).groupby("chave")["lid"]
            .agg(n="size", mediana="median", q1=lambda s: s.quantile(.25), q3=lambda s: s.quantile(.75)))


print(f"LID local (k = {K1_LID} a {K2_LID}) nos {len(lid_usuario):,} usuários: média {lid_usuario.mean():.2f}; "
      f"DP {lid_usuario.std(ddof=1):.2f}; mediana {np.median(lid_usuario):.2f}")
print("\nPor grupo da P1:")
print(resumo_lid(grupo_p1).round(2).to_string())
h_lid, p_lid = stats.kruskal(*[lid_usuario[grupo_p1 == g] for g in range(k_estrela)])
print(f"Kruskal-Wallis entre os grupos: H = {h_lid:.1f}; p = {p_lid:.3g}; ε² = {(h_lid - k_estrela + 1) / (len(lid_usuario) - k_estrela):.4f}")
print("\nPor gênero dominante (grupos do perfil com pelo menos 1.000 usuários):")
por_genero = resumo_lid(perfil_rev_pd["genero_dominante"].to_numpy())
print(por_genero[por_genero["n"] >= 1000].sort_values("mediana").round(2).to_string())

fig, ax = plt.subplots(figsize=(10, 4.5))
histograma_media_dp(ax, lid_usuario, "Dimensionalidade intrínseca local por usuário (MLE, k = 10 a 20)", cor="#397461",
                    rotulo_x="LID local")
plt.tight_layout()
plt.show()

# %% [markdown]
# **Leitura dos resultados.**
#
# - Nos 162.541 usuários, a dimensão local tem média de 7,42 (DP 2,12) e mediana de 7,07. Como a entrada tem 7 componentes, 7 é o teto; a média acima de 7 vem do viés do estimador com poucos vizinhos, que superestima por cerca de (k − 1)/(k − 2), 1,08 em média para k = 10 a 20. Descontado esse fator, a média fica perto de 6,9: em volta de cada usuário, os dados ocupam as 7 direções. Os valores individuais bem acima de 7 (o quartil superior passa de 8,4 em todos os grupos) vêm da variância do estimador com 10 a 20 vizinhos.
# - Por grupo, as medianas vão de 6,97 (grupo 5) a 7,12 (grupo 0). O Kruskal-Wallis dá p < 0,001 por causa do tamanho da amostra, mas o efeito é desprezível (ε² = 0,0005). Por gênero dominante, as medianas vão de 6,83 (Adventure) a 7,10 (Drama).
#
# **Consequência:** a dimensão local é a mesma em todos os grupos. O agrupamento separa regiões do núcleo, mas a estrutura em volta de cada usuário é igual em todas elas, como a 4.6 já mostrava para cada grupo inteiro.

# %% [markdown]
# ### 4.7 Resultado de P1 e entrada de P2
#
# | Objeto | Conteúdo | Uso em P2 |
# |---|---|---|
# | `perfil_rev_pd["grupo_p1"]` (também em `perfil_pd`) | o grupo (0 a 5) de cada um dos 162.541 usuários | minerar as regras dentro de cada grupo e comparar com a população geral |
# | `modelo_final` | os 6 centroides na entrada principal | atribuir ao grupo mais próximo um usuário que não estava na base |
# | `resumo_grupos`, `diferenca_dp`, `eta2` | tamanho e perfil de cada grupo | interpretar as regras de cada grupo |
#
# **Resultados desta execução:**
#
# - k-médias: 6 grupos, escolhidos pela regra fixada antes (maior ganho de silhueta sobre uma nuvem normal com a mesma covariância, entre os k estáveis e com grupos de pelo menos 2%). Silhueta de 0,167, contra 0,127 na maior réplica da nuvem normal; estabilidade de 0,961 entre metades dos usuários.
# - Hierárquico: as ligações simples e média só separam usuários isolados, em boa parte atípicos; a completa divide o núcleo, com silhueta menor (0,092 contra 0,166), e concorda em parte com o k-médias (Rand 0,793; Jaccard 0,309; ARI 0,345).
# - Robustez: a partição quase não muda sem os atípicos (ARI 0,985) nem com os desvios relativos (ARI 0,914); com o vetor base, os grupos são outros (ARI 0,306).
# - Grupos: notas variadas e baixas (13,6%), drama (14,5%), comédia e romance (13,0%), suspense e crime (22,4%), muito ativos e ecléticos (21,6%) e ação, aventura e ficção (14,9%).
# - Dimensão dentro dos grupos: D2 um pouco acima do dos sorteados do mesmo tamanho (5,08 a 5,29 contra 4,96 a 5,07), com distâncias um pouco mais concentradas; a dimensão local de cada usuário também não muda entre os grupos (ε² = 0,0005).
# - Teste de Monte Carlo: p = 0,01 contra a nuvem normal e contra pontos uniformes (99 réplicas de cada).
# - DBSCAN: um grupo só, com 2,6% de ruído; não há regiões vazias entre os perfis.
# - Medoides (4.5-c): cada grupo tem um usuário real perto do centroide (0,032 a 0,053), em geral com o perfil do grupo (o traço principal aparece em cinco dos seis medoides). Em duas dimensões, o PCA clássico preserva melhor as distâncias que o FastMap (Spearman 0,752 contra 0,654) e a posição relativa dos medoides; nas duas projeções, os grupos se sobrepõem.
# - Validação com atributos externos: os grupos diferem em atributos que não entraram na formação; a época de entrada (grupo 5 em 2015; grupos 1 e 2 em 2002 e 2003) acompanha em parte o ano médio dos filmes.
#
# **Consequência para P2:** cada grupo tem de 21.190 a 36.453 usuários, todos acima do mínimo de 2%, e P2 minera as regras dentro de cada grupo e na população geral, para comparar. Como a separação entre os grupos é fraca, diferenças entre as regras de dois grupos devem ser lidas como diferenças de ênfase, e não de populações separadas. O grupo 4 tem muito mais avaliações por usuário; com o mesmo suporte relativo de 2%, ele gera muito mais filmes e pares frequentes que os outros (5.4).

# %%
# [4.7] Carga: perfil por usuário com o grupo de P1, gravado em Parquet e relido com conferência
colunas_carga = ["userId", "grupo_p1", "n_avaliacoes", "nota_media"] + sem_dprel + ["genero_dominante", "atipico_rev_sem_dp", "lid_local"]
perfil_carga = perfil_rev_pd[colunas_carga].copy()
perfil_carga["atipico_rev_sem_dp"] = perfil_carga["atipico_rev_sem_dp"].astype(bool)
spark.createDataFrame(perfil_carga).write.mode("overwrite").parquet(str(PASTA_CARGA / "perfil_usuarios"))
perfil_relido = spark.read.parquet(str(PASTA_CARGA / "perfil_usuarios"))
assert perfil_relido.count() == len(perfil_carga)
contagem_grupos = perfil_relido.groupBy("grupo_p1").count().toPandas().set_index("grupo_p1")["count"].sort_index()
assert (contagem_grupos.to_numpy() == np.bincount(grupo_p1)).all()
print(f"Carga em {PASTA_CARGA}/perfil_usuarios (Parquet): {perfil_relido.count():,} usuários, {len(colunas_carga)} colunas; "
      "usuários por grupo conferidos na releitura:", contagem_grupos.to_dict())
