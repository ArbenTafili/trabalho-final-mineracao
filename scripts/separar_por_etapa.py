"""Separa o notebook executado em um notebook por etapa do KDD, com as mesmas células e as mesmas saídas.

Uso: python scripts/separar_por_etapa.py <notebook executado> <pasta de destino>

As partes servem para ler os resultados por etapa. Elas não rodam sozinhas, porque cada etapa usa as variáveis e os
dados em memória das anteriores; para executar, usa-se o notebook completo. O script confere que, juntando as partes
(sem os cabeçalhos de navegação), sai exatamente o notebook completo.
"""
import copy
import json
import sys
from pathlib import Path

import nbformat

AUTORES = "Arben Hajrullah Silva Tafili e Arthur Alves Poustka"
# (título da seção que abre a parte, número, nome da etapa, arquivo)
PARTES = [
    (None, 0, "problema, roteiro e requisitos", "0_Problema_e_roteiro.ipynb"),
    ("## 1.", 1, "seleção de dados", "1_Selecao.ipynb"),
    ("## 2.", 2, "pré-processamento e ETL", "2_Preprocessamento_ETL.ipynb"),
    ("## 3.", 3, "transformação", "3_Transformacao.ipynb"),
    ("## 4.", 4, "mineração, P1 (agrupamento de usuários)", "4_Mineracao_P1_agrupamento.ipynb"),
    ("## 5.", 5, "mineração, P2 (recomendação por padrões frequentes)", "5_Mineracao_P2_padroes_frequentes.ipynb"),
    ("## 6.", 6, "interpretação e avaliação", "6_Interpretacao.ipynb"),
]


def tabela_navegacao(atual):
    linhas = ["| Parte | Etapa do KDD | Arquivo |", "|---|---|---|"]
    for _, n, nome, arquivo in PARTES:
        marca = " (esta parte)" if n == atual else ""
        linhas.append(f"| {n} | {nome}{marca} | `{arquivo}` |")
    return "\n".join(linhas)


def cabecalho(n, nome):
    if n == 1:
        execucao = ("Esta parte abre a execução (baixa os dados e cria a sessão Spark) e roda sozinha, mas as partes "
                    "seguintes dependem dela: para executar tudo, use o notebook completo.")
    elif n == 6:
        execucao = "Esta parte só tem texto: a interpretação dos resultados das etapas anteriores."
    else:
        execucao = ("As células usam as variáveis e os dados em memória das etapas anteriores, então não rodam "
                    "sozinhas: para executar, use o notebook completo, com todas as etapas.")
    return nbformat.v4.new_markdown_cell(
        f"# Trabalho Final — MovieLens 25M · Parte {n} (partes 0 a 6): {nome}\n\n"
        f"**Mineração de Dados (TIC10027) · {AUTORES}**\n\n"
        "Esta parte reúne uma etapa do processo KDD, com as tabelas, as figuras e as leituras da execução completa "
        f"no Google Colab. Para ver os resultados, basta abrir. {execucao}\n\n"
        + tabela_navegacao(n))


def separar(caminho, destino):
    nb = nbformat.read(caminho, as_version=4)
    inicios = [0]
    for titulo, *_ in PARTES[1:]:
        posicoes = [i for i, c in enumerate(nb.cells) if c.cell_type == "markdown" and c.source.startswith(titulo)]
        assert len(posicoes) == 1, (titulo, posicoes)
        inicios.append(posicoes[0])
    assert inicios == sorted(inicios)
    limites = list(zip(inicios, inicios[1:] + [len(nb.cells)]))
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    remontado, resumo = [], []
    for (ini, fim), (_, n, nome, arquivo) in zip(limites, PARTES):
        celulas = [copy.deepcopy(c) for c in nb.cells[ini:fim]]
        remontado.extend(celulas)
        if n == 0:  # a célula 0 já tem o título e os autores; a navegação entra logo depois dela
            navegacao = nbformat.v4.new_markdown_cell("**Partes por etapa do KDD.** O mesmo notebook, com os mesmos "
                                                      "resultados, separado por etapa:\n\n" + tabela_navegacao(0))
            celulas = celulas[:1] + [navegacao] + celulas[1:]
        else:
            celulas = [cabecalho(n, nome)] + celulas
        parte = nbformat.v4.new_notebook(cells=celulas, metadata=copy.deepcopy(nb.metadata))
        for i, c in enumerate(parte.cells):
            c.id = f"p{n}c{i:03d}"
        nbformat.validate(parte)
        nbformat.write(parte, destino / arquivo)
        codigo = [c for c in celulas if c.cell_type == "code"]
        figuras = sum("image/png" in o.get("data", {}) for c in codigo for o in c.outputs)
        resumo.append((arquivo, len(celulas), len(codigo), figuras, (destino / arquivo).stat().st_size / 2**20))
    # Conferência: juntando as partes, sai o notebook completo (mesmas células, mesmas saídas)
    chave = lambda c: (c.cell_type, c.source, c.get("execution_count"), json.dumps(c.get("outputs", []), sort_keys=True))
    assert [chave(c) for c in remontado] == [chave(c) for c in nb.cells]
    for arquivo, n_cel, n_cod, n_fig, mb in resumo:
        print(f"{arquivo:45s} {n_cel:4d} células ({n_cod:3d} de código, {n_fig:2d} figuras), {mb:4.1f} MB")
    print(f"Juntando as partes, sai o notebook completo: {len(remontado)} células, mesmas saídas.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    separar(sys.argv[1], sys.argv[2])
