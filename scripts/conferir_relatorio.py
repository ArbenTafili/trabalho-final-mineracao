"""Confere se cada número do relatório aparece no notebook executado (saídas ou leituras).

Uso: python scripts/conferir_relatorio.py <notebook executado>

Lê os textos e as tabelas de scripts/gerar_relatorio.py. Um número que não aparece no notebook é listado para
conferência à mão (pode ser um arredondamento ou uma conta simples a partir de números do notebook).
"""
import re
import sys
from pathlib import Path

import nbformat

sys.path.insert(0, str(Path(__file__).parent))
import gerar_relatorio as g  # noqa: E402

NUM = re.compile(r"(?<![\w])[−-]?\d[\d.]*(?:,\d+)?%?")


def texto_notebook(caminho):
    nb = nbformat.read(caminho, as_version=4)
    partes = []
    for c in nb.cells:
        partes.append(c.source)
        for o in c.get("outputs", []):
            if "text" in o:
                partes.append(o["text"])
            for chave in ("text/plain", "text/html", "text/markdown"):
                if chave in o.get("data", {}):
                    partes.append(o["data"][chave])
    return "\n".join(partes)


def formas(n):
    n = n.replace("−", "-").rstrip("%")
    sem_milhar = n.replace(".", "") if re.fullmatch(r"-?\d{1,3}(\.\d{3})+(,\d+)?", n) else n
    ponto = sem_milhar.replace(",", ".")
    return {n, sem_milhar, ponto, n.replace(".", ",")}


def arredondado(n, txt):
    """n (com vírgula decimal) é o arredondamento de algum número do notebook com mais casas?"""
    n = n.replace("−", "-")
    if "," not in n:
        return False
    inteiro, dec = n.replace(".", "").split(",")
    alvo = float(f"{inteiro}.{dec}")
    for m in re.finditer(r"(?<![\d.,])" + re.escape(inteiro) + r"[.,](\d{" + str(len(dec) + 1) + r",})", txt):
        if round(float(f"{inteiro}.{m.group(1)}"), len(dec)) == alvo:
            return True
    return False


def main():
    txt = texto_notebook(sys.argv[1]).replace("−", "-")
    textos = [p for _, ps in g.SECOES for p in ps]
    for t in (g.TABELA_TESTES, g.TABELA_FALTANTES, g.TABELA_PERFIS, g.TABELA_P2, g.TABELA_CRITERIOS):
        textos += [" ".join(map(str, linha)) for linha in t[1:]]
    textos += [g.TITULO, g.RESUMO] + list(g.LEGENDAS.values())
    # citações como [Harper e Konstan 2015] não são números do notebook
    textos = [re.sub(r"\[[^\[\]]*\d{4}\]", "", t) for t in textos]
    pendentes = [t[:60] for t in textos if "PENDENTE" in t]
    if pendentes:
        sys.exit(f"Há textos com PENDENTE: {pendentes}")
    faltam, arredondados = [], []
    vistos = set()
    for t in textos:
        for n in NUM.findall(t):
            base = n.rstrip("%").rstrip(".")
            if base in vistos or re.fullmatch(r"\d", base):
                continue
            vistos.add(base)
            if not any(f and re.search(r"(?<![\d,.])" + re.escape(f) + r"(?![\d])", txt) for f in formas(base)):
                if arredondado(base, txt):
                    arredondados.append(base)
                else:
                    faltam.append(base)
    print(f"{len(vistos)} números conferidos; {len(arredondados)} são arredondamentos de números do notebook "
          f"({', '.join(arredondados)}); {len(faltam)} não aparecem:")
    for n in faltam:
        print("  ", n)


if __name__ == "__main__":
    main()
