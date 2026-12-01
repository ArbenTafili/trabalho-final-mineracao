"""Monta a pasta e o zip de entrega: relatório, notebook completo e notebooks por etapa do KDD.

Uso: python scripts/montar_entrega.py <pasta de destino>

Tudo vem do repositório: o notebook executado (notebook/MovieLens25M_KDD.ipynb), as partes por etapa
(geradas de novo aqui a partir dele, com a conferência de que juntas são o notebook completo) e o relatório
(relatorio/Relatorio_MovieLens25M.pdf). O zip é conferido no fim: cada arquivo dentro dele tem o mesmo MD5 do original.
"""
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
from separar_por_etapa import PARTES, separar  # noqa: E402

NOME = "TrabalhoFinal_MovieLens25M_Arben_Arthur"
LEIAME = """Trabalho Final de Mineração de Dados (TIC10027)
MovieLens 25M: perfis de usuários (P1) e recomendação de filmes por padrões frequentes (P2)
Arben Hajrullah Silva Tafili e Arthur Alves Poustka

CONTEÚDO

1. Relatorio_MovieLens25M.pdf
   Relatório curto, no formato de artigo da SBC (9 páginas).

2. MovieLens25M_KDD_completo.ipynb
   Notebook completo, com todas as etapas do KDD, executado no Google Colab, com todas as saídas
   (tabelas, figuras e leituras). Para ver os resultados, basta abrir no Colab (Arquivo > Fazer upload
   de notebook) ou no Jupyter; não é preciso executar.

3. Notebooks_por_etapa_KDD/
   O mesmo notebook, com os mesmos resultados, separado por etapa do KDD:
{partes}
   As partes são só para leitura: da 2 à 5, as células usam as variáveis e os dados em memória das
   etapas anteriores e não rodam sozinhas. Sem as células de navegação, juntas elas são exatamente o
   notebook completo.

PARA EXECUTAR DE NOVO

Abra o notebook completo no Google Colab gratuito e use Ambiente de execução > Executar tudo
(cerca de 72 minutos; usa até cerca de 10 GB de memória). O MovieLens 25M é baixado automaticamente
de uma cópia no Hugging Face; se ela não estiver disponível, descompacte antes o ml-25m.zip oficial do
GroupLens na pasta /content (os arquivos ficam em /content/ml-25m). Para repetir exatamente os números, envie antes para a pasta /content o
recorte do IMDb usado (imdb_recorte_movielens.tsv.gz, MD5 f041a014c94b30678e0d4e9a18bc9c6d), que os
autores enviam a pedido; sem ele, o notebook baixa a versão do dia do IMDb, avisa na saída, e alguns
números mudam pouco.

Algumas leituras citam medições complementares feitas fora do notebook (arquivos analises/...). Esses
scripts e resultados não fazem parte do pacote; os autores os enviam a pedido, como o recorte do IMDb.
"""


def md5(caminho):
    return hashlib.md5(Path(caminho).read_bytes()).hexdigest()


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    destino = Path(sys.argv[1]).resolve()
    pasta = destino / NOME
    shutil.rmtree(pasta, ignore_errors=True)
    pasta.mkdir(parents=True)
    shutil.copy2(RAIZ / "relatorio" / "Relatorio_MovieLens25M.pdf", pasta / "Relatorio_MovieLens25M.pdf")
    shutil.copy2(RAIZ / "notebook" / "MovieLens25M_KDD.ipynb", pasta / "MovieLens25M_KDD_completo.ipynb")
    separar(RAIZ / "notebook" / "MovieLens25M_KDD.ipynb", pasta / "Notebooks_por_etapa_KDD")
    partes = "\n".join(f"     {arquivo}: {nome}" for _, _, nome, arquivo in PARTES)
    (pasta / "LEIA-ME.txt").write_text(LEIAME.format(partes=partes), encoding="utf-8")
    arquivo_zip = destino / f"{NOME}.zip"
    arquivo_zip.unlink(missing_ok=True)
    arquivos = sorted(p for p in pasta.rglob("*") if p.is_file())
    with zipfile.ZipFile(arquivo_zip, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in arquivos:
            z.write(p, Path(NOME) / p.relative_to(pasta))
    # Conferência: o zip abre, e cada arquivo dentro dele é igual ao original
    with zipfile.ZipFile(arquivo_zip) as z:
        assert z.testzip() is None
        nomes = z.namelist()
        assert len(nomes) == len(arquivos)
        for p in arquivos:
            dentro = z.read(str(Path(NOME) / p.relative_to(pasta)))
            assert hashlib.md5(dentro).hexdigest() == md5(p), p
    assert md5(pasta / "MovieLens25M_KDD_completo.ipynb") == md5(RAIZ / "notebook" / "MovieLens25M_KDD.ipynb")
    assert md5(pasta / "Relatorio_MovieLens25M.pdf") == md5(RAIZ / "relatorio" / "Relatorio_MovieLens25M.pdf")
    print(f"\nZip: {arquivo_zip} ({arquivo_zip.stat().st_size / 2**20:.1f} MB, {len(nomes)} arquivos, conferidos):")
    for n in nomes:
        print("  ", n)


if __name__ == "__main__":
    main()
