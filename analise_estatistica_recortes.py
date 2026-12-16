"""Complemento de analise_estatistica.py: compara a MLP com a regressao linear separando as horas
com chuva (observado > 0) das horas secas. Le apenas arquivos ja gerados e grava em resultados_tc/.

Uso:  python analise_estatistica_recortes.py
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LinearRegression

NPZ = os.path.join("preprocessamento_saida", "conjuntos.npz")
PREV = os.path.join("mlp_saida", "previsoes_base.npz")
SAIDA = os.path.join("resultados_tc", "analise_testes_recortes.csv")


def main():
    z = np.load(NPZ, allow_pickle=True)
    p = np.load(PREV, allow_pickle=True)
    y = p["y_teste"]
    assert np.allclose(y, z["y_teste"]), "y_teste difere entre os arquivos"
    lin = np.clip(LinearRegression().fit(z["X_treino"], z["y_treino"]).predict(z["X_teste"]), 0, None)
    prev = {f"semente {s}": p[f"prev_semente_{s}"] for s in range(5)}
    prev["média das 5 sementes"] = np.mean(list(prev.values()), axis=0)
    chuva = y > 0
    linhas = []
    for nome, pr in prev.items():
        for rotulo, m in (("horas com chuva", chuva), ("horas sem chuva", ~chuva)):
            ea, la = np.abs(y[m] - pr[m]), np.abs(y[m] - lin[m])
            eq = (y[m] - pr[m]) ** 2 - (y[m] - lin[m]) ** 2
            linhas.append({
                "modelo": nome, "recorte": rotulo, "n_horas": int(m.sum()),
                "MAE_MLP": ea.mean(), "MAE_linear": la.mean(), "dif_MAE": ea.mean() - la.mean(),
                "p_Wilcoxon_erro_absoluto": wilcoxon(ea - la).pvalue,
                "RMSE_MLP": float(np.sqrt(np.mean((y[m] - pr[m]) ** 2))),
                "RMSE_linear": float(np.sqrt(np.mean((y[m] - lin[m]) ** 2))),
                "p_Wilcoxon_erro_quadratico": wilcoxon(eq).pvalue,
            })
    os.makedirs("resultados_tc", exist_ok=True)
    df = pd.DataFrame(linhas)
    df.to_csv(SAIDA, index=False, encoding="utf-8-sig")
    print(df.round(4).to_string(index=False))
    print(f"\nGravado: {SAIDA}")

    # Previsoes nas horas secas: quanto cada modelo preve de chuva quando nao choveu
    seca = ~chuva
    linhas2 = []
    for nome, pr in [("regressão linear", lin)] + list(prev.items()):
        s = np.clip(pr[seca], 0, None)
        linhas2.append({
            "modelo": nome, "n_horas_secas": int(seca.sum()),
            "previsao_media_mm": s.mean(), "previsao_mediana_mm": float(np.median(s)),
            "pct_acima_0.1mm": (s > 0.1).mean() * 100, "pct_acima_0.5mm": (s > 0.5).mean() * 100,
            "pct_acima_1mm": (s > 1).mean() * 100, "soma_previsoes_mm": s.sum(),
        })
    saida2 = os.path.join("resultados_tc", "analise_previsoes_horas_secas.csv")
    df2 = pd.DataFrame(linhas2)
    df2.to_csv(saida2, index=False, encoding="utf-8-sig")
    print(df2.round(3).to_string(index=False))
    print(f"\nGravado: {saida2}")


if __name__ == "__main__":
    main()
