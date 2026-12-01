"""Testes do notebook.

- Estrutura (segundos): as fontes montam um notebook válido e seguem as regras do material para o professor.
- Execução com dados sintéticos (poucos minutos, marcado como `lento`): o notebook roda inteiro, sem erro, sobre
  um MovieLens sintético com os casos de borda.

    pytest                 # tudo
    pytest -m "not lento"  # só a estrutura
"""
import re
import sys
from pathlib import Path

import nbformat
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
from executar_notebook import executar  # noqa: E402
from gerar_sinteticos import gerar  # noqa: E402
from montar_notebook import montar  # noqa: E402
from numeros_controle import controles, textos_por_celula  # noqa: E402


@pytest.fixture(scope="module")
def notebook():
    nb, _, _, _ = montar()
    return nb


def test_fontes_montam_notebook_valido(notebook):
    nbformat.validate(notebook)
    assert sum(c.cell_type == "code" for c in notebook.cells) > 0


def test_cada_celula_de_codigo_tem_cabecalho(notebook):
    sem_cabecalho = [c.source[:60] for c in notebook.cells
                     if c.cell_type == "code" and not re.match(r"# \[\d+\.\d+(-[a-z])?\] ", c.source)]
    assert not sem_cabecalho, sem_cabecalho


def test_material_nao_cita_slides_nem_aulas(notebook):
    texto = "\n".join(c.source for c in notebook.cells).lower()
    assert "slide" not in texto
    assert not re.search(r"\baulas?\b", texto)


def test_texto_nao_fala_de_versoes_nem_do_processo(notebook):
    """O professor só vê esta versão: o texto não compara com versões anteriores nem cita o professor ou o Claude."""
    proibidos = [r"(?i)vers[ãa]o (anterior|seguinte)", r"(?i)\besta vers[ãa]o\b", r"(?i)\bv\d+\b", r"(?i)\bprofessor",
                 r"(?i)\bclaude\b", r"\bTODO\b", r"(?i)\blec-\d", r"\bp\. ?\d"]  # TODO em maiúsculas: "todo" é português
    achados = [(i, m.group(0)) for i, c in enumerate(notebook.cells) if c.cell_type == "markdown"
               for p in proibidos for m in re.finditer(p, c.source)]
    assert not achados, achados


def test_nenhuma_leitura_pendente(notebook):
    pendentes = [c.source[:60] for c in notebook.cells if "PENDENTE" in c.source]  # LEITURA_PENDENTE e números a preencher
    assert not pendentes, pendentes


def test_notebook_tem_as_seis_secoes(notebook):
    """P1 (seção 4), P2 (seção 5) e interpretação (seção 6); nada além disso."""
    titulos = [c.source.splitlines()[0] for c in notebook.cells if c.cell_type == "markdown" and c.source.startswith("## ")]
    for secao in ("## 4.", "## 5.", "## 6."):
        assert any(t.startswith(secao) for t in titulos), (secao, titulos)
    assert not any(re.match(r"## [7-9]\.", t) for t in titulos), titulos


ENTREGUE = RAIZ / "notebook" / "MovieLens25M_KDD.ipynb"


def test_entregue_igual_as_fontes(notebook):
    """O notebook entregue tem exatamente as células das fontes (nenhuma edição ficou sem montar)."""
    entregue = nbformat.read(ENTREGUE, as_version=4)
    assert [(c.cell_type, c.source) for c in entregue.cells] == [(c.cell_type, c.source) for c in notebook.cells]


def test_entregue_completo():
    """Todas as células de código executadas em ordem, sem erro, sem caminhos locais e com os controles achados."""
    codigo = [c for c in nbformat.read(ENTREGUE, as_version=4).cells if c.cell_type == "code"]
    assert all(c.outputs for c in codigo)
    assert not [o for c in codigo for o in c.outputs if o.output_type == "error"]
    assert [c.execution_count for c in codigo] == list(range(1, len(codigo) + 1))
    texto = "".join(o.get("text", "") + str(o.get("data", {}).get("text/plain", "")) for c in codigo for o in c.outputs)
    assert not re.findall(r"/Users/|/home/|/var/folders/|[\w.+-]+@[\w-]+\.[a-z]{2,}", texto)
    assert "—" not in controles(textos_por_celula(ENTREGUE)).values()


def test_partes_por_etapa_remontam_o_entregue(tmp_path):
    """As partes por etapa do KDD, juntas, são o notebook entregue (a conferência fica dentro do script)."""
    from separar_por_etapa import PARTES, separar
    separar(ENTREGUE, tmp_path)
    assert sorted(p.name for p in tmp_path.glob("*.ipynb")) == sorted(arquivo for *_, arquivo in PARTES)


@pytest.mark.lento
def test_executa_inteiro_com_dados_sinteticos(tmp_path_factory):
    dados = tmp_path_factory.mktemp("ml-25m-sintetico")
    gerar(dados, n_usuarios=12000, n_filmes=3000)
    saida = tmp_path_factory.mktemp("execucao") / "sintetico.ipynb"
    executar(dados, saida)  # termina com SystemExit se alguma célula falhar
    valores = controles(textos_por_celula(saida))
    assert valores["cópias fundidas (títulos repetidos)"] == "1"  # só a "Cópia Duplicada"; as outras ficam separadas
    assert valores["filmes excluídos (sem gênero)"] not in ("—", "0")
    assert float(valores["diferença máxima da nota após tratamento (p.p.)"]) < 0.5
    assert valores["grupos do perfil (vetor revisado)"] == "17"  # 18 gêneros (IMAX saiu na 2.2), Animation + Children juntos
    assert valores["filmes com IMAX retirado do gênero"] not in ("—", "0")
    assert valores["filmes só com IMAX preenchidos pelo IMDb"] == "1 de 1"  # fica sem gênero e o IMDb preenche
    assert valores["k* da P1 (regra fixada)"] not in ("—",)  # a P1 roda até o fim e escolhe um k
    assert valores["confiança mínima da P2"] not in ("—",)  # a P2 roda até o fim
    for nome in ("d′ do vetor base (⌈D2⌉)", "d′ do vetor base (broken-stick)", "d′ do vetor revisado (⌈D2⌉)"):
        assert valores[nome] != "—", nome
    assert valores["filmes com gênero do IMDb"] != "—"
    assert valores["mínimo de avaliadores (kNN)"] != "—"
