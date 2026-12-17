"""Copia para painel/dados/ somente o que o painel precisa para funcionar online.

O painel publicado (Streamlit Community Cloud) só recebe o conteúdo do GitHub, e os arquivos
grandes de preprocessamento_saida/ e mlp_saida/*.npz não ficam no repositório (.gitignore).
Este script extrai deles apenas as previsões do teste, a persistência e duas tabelas pequenas.
Não treina nada e não altera nenhum resultado: os arquivos são cópias.

Rodar a partir da raiz do projeto, depois de gerar os resultados:  python painel/preparar_dados.py
"""
import shutil
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
DESTINO = Path(__file__).resolve().parent / "dados"


def main():
    DESTINO.mkdir(exist_ok=True)
    for nome in ("previsoes_base.npz", "previsoes_sem_radiacao.npz", "previsoes_log1p.npz",
                 "curvas_base.csv"):
        shutil.copy2(RAIZ / "mlp_saida" / nome, DESTINO / nome)
    shutil.copy2(RAIZ / "resultados_tc" / "tabela_comparacao_teste.csv",
                 DESTINO / "tabela_comparacao_teste.csv")
    c = np.load(RAIZ / "preprocessamento_saida" / "conjuntos.npz", allow_pickle=True)
    np.savez_compressed(DESTINO / "persistencia_teste.npz",
                        datas_teste=c["datas_teste"], persist_teste=c["persist_teste"])
    print(f"Arquivos do painel gravados em {DESTINO}")


if __name__ == "__main__":
    main()
