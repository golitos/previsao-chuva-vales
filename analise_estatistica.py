"""Análises estatísticas complementares do TC (sugestões da banca).

Gera, a partir de arquivos já produzidos pelo pipeline (nada é retreinado):
  1. estatística descritiva das variáveis da série horária limpa e histograma da chuva;
  2. viés (erro médio, previsto - observado) de todos os modelos no conjunto de teste;
  3. testes de hipótese da diferença entre a MLP e a regressão linear (teste).

Uso (na pasta do projeto):  python analise_estatistica.py
Entradas : preprocessamento_saida/{conjuntos.npz,serie_limpa.csv,resultados_baselines.csv}
           mlp_saida/previsoes_{base,sem_radiacao,log1p}.npz
Saídas   : resultados_tc/analise_*.csv|md|txt e resultados_tc/figura_histograma_chuva.png
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SAIDA = "resultados_tc"
os.makedirs(SAIDA, exist_ok=True)
v = lambda x, n=4: f"{x:.{n}f}".replace(".", ",")
rel = []  # linhas do relatório de texto


def log(s=""):
    print(s)
    rel.append(s)


# ---------------------------------------------------------------- 1. descritiva
serie = pd.read_csv("preprocessamento_saida/serie_limpa.csv", index_col=0, parse_dates=True)
vars_ = [("chuva", "Chuva (mm/h)"), ("temp", "Temperatura (°C)"), ("pres", "Pressão (hPa)"),
         ("vel", "Velocidade do vento (km/h)"), ("rad", "Radiação solar (W/m²)"),
         ("umid", "Umidade relativa (%) *")]
linhas = []
for col, nome in vars_:
    s = serie[col].dropna()
    linhas.append([nome, len(s), s.mean(), s.std(), s.min(), s.quantile(.25), s.median(), s.quantile(.75), s.max()])
chuva = serie["chuva"].dropna()
c1 = chuva[chuva > 0]
linhas.insert(1, ["Chuva, só horas com chuva (mm/h)", len(c1), c1.mean(), c1.std(), c1.min(),
                  c1.quantile(.25), c1.median(), c1.quantile(.75), c1.max()])
desc = pd.DataFrame(linhas, columns=["Variável", "N", "Média", "Desvio-padrão", "Mín.", "Q1", "Mediana", "Q3", "Máx."])
desc.round(2).to_csv(f"{SAIDA}/analise_estatistica_descritiva.csv", index=False, encoding="utf-8-sig")
md = ["| " + " | ".join(desc.columns) + " |", "|" + "---|" * len(desc.columns)]
for _, r in desc.iterrows():
    md.append("| " + " | ".join([r["Variável"], f"{int(r['N']):,}".replace(",", ".")] + [v(r[c], 2) for c in desc.columns[2:]]) + " |")
open(f"{SAIDA}/analise_estatistica_descritiva.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
log("== Estatística descritiva (série horária limpa, 01/10/2024 a 01/10/2026) ==")
log("\n".join(md))
log("* excluída do modelo por indícios de perda de calibração. Direção do vento é variável circular e não entra na tabela.")
log(f"Horas com chuva: {len(c1)} de {len(chuva)} ({100*len(c1)/len(chuva):.1f}%); total {chuva.sum():.1f} mm")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
cor = "#1B2A4A"
ax[0].hist(chuva, bins=60, color=cor)
ax[0].set_title("Todas as horas", fontsize=11)
ax[1].hist(c1, bins=60, color="#7A1F2B")
ax[1].set_title("Somente horas com chuva", fontsize=11)
for a in ax:
    a.set_xlabel("Chuva horária (mm/h)"); a.set_ylabel("Número de horas (escala log)")
    a.set_yscale("log"); a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(f"{SAIDA}/figura_histograma_chuva.png", dpi=200); plt.close()

# ---------------------------------------------------------------- 2. viés
z = np.load("preprocessamento_saida/conjuntos.npz", allow_pickle=True)
y = z["y_teste"]
lr = LinearRegression().fit(z["X_treino"], z["y_treino"])
base = {"Previsão zero": np.zeros_like(y), "Persistência": z["persist_teste"],
        "Média do treino": np.full_like(y, z["y_treino"].mean()),
        "Regressão linear": np.clip(lr.predict(z["X_teste"]), 0, None)}
chk = pd.read_csv("preprocessamento_saida/resultados_baselines.csv", encoding="utf-8-sig")
chk = chk[(chk.conjunto == "teste") & (chk.recorte == "todas_as_horas")].set_index("modelo")
nomes = {"Previsão zero": "zero", "Persistência": "persistencia", "Média do treino": "media_treino", "Regressão linear": "regressao_linear"}
for m, p in base.items():  # confere que o recálculo reproduz os valores publicados
    assert abs(np.sqrt(np.mean((y - p) ** 2)) - chk.loc[nomes[m], "RMSE"]) < 5e-4, m
mlps = {}
for rot, arq in [("MLP (base)", "base"), ("MLP sem radiação", "sem_radiacao"), ("MLP log(1+y)", "log1p")]:
    pz = np.load(f"mlp_saida/previsoes_{arq}.npz", allow_pickle=True)
    assert np.array_equal(pz["y_teste"], y)
    mlps[rot] = [pz[f"prev_semente_{k}"] for k in range(5)]
ch = y > 0
tab = [["Modelo", "Viés (mm/h)", "Viés nas horas com chuva (mm/h)"]]
for m, p in base.items():
    tab.append([m, np.mean(p - y), np.mean((p - y)[ch])])
for m, ps in mlps.items():
    b = [np.mean(p - y) for p in ps]; bc = [np.mean((p - y)[ch]) for p in ps]
    tab.append([m, f"{np.mean(b):.4f} ± {np.std(b, ddof=1):.4f}", f"{np.mean(bc):.4f} ± {np.std(bc, ddof=1):.4f}"])
vies = pd.DataFrame(tab[1:], columns=tab[0])
vies.to_csv(f"{SAIDA}/analise_vies.csv", index=False, encoding="utf-8-sig")
log("\n== Viés no teste (previsto - observado; negativo = subestima). Média observada = %s mm/h ==" % v(y.mean()))
for r in tab[1:]:
    f = lambda x: x if isinstance(x, str) else f"{x:+.4f}"
    log(f"{r[0]:20s} {f(r[1]):>18s}   chuva: {f(r[2]):>18s}")

# ---------------------------------------------------------------- 3. testes
lin = base["Regressão linear"]


def dm(d, lag=0):
    n = len(d); dc = d - d.mean(); s = np.sum(dc * dc) / n
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * np.sum(dc[k:] * dc[:-k]) / n
    t = d.mean() / np.sqrt(s / n)
    return t, 2 * (1 - stats.norm.cdf(abs(t)))


def ic_bloco(p1, p2, bloco=24, B=5000):
    rng = np.random.default_rng(0); n = len(y); nb = int(np.ceil(n / bloco))
    e1, e2 = (y - p1) ** 2, (y - p2) ** 2; dif = []
    for _ in range(B):
        ini = rng.integers(0, n - bloco + 1, nb); i = (ini[:, None] + np.arange(bloco)).ravel()[:n]
        dif.append(np.sqrt(e1[i].mean()) - np.sqrt(e2[i].mean()))
    return np.percentile(dif, [2.5, 97.5])


rmse = lambda p: float(np.sqrt(np.mean((y - p) ** 2)))
sem = mlps["MLP (base)"]
lista = [(f"semente {k}", p) for k, p in enumerate(sem)] + [("média das 5 sementes", np.mean(sem, axis=0))]
res = []
for nome, p in lista:
    d = (y - p) ** 2 - (y - lin) ** 2
    t0, p0 = dm(d); t24, p24 = dm(d, 24); ic = ic_bloco(p, lin)
    res.append(dict(modelo=nome, RMSE_MLP=rmse(p), RMSE_linear=rmse(lin), dif_RMSE=rmse(p) - rmse(lin),
                    p_Wilcoxon_erro_absoluto=stats.wilcoxon(np.abs(y - p), np.abs(y - lin)).pvalue,
                    p_Wilcoxon_erro_quadratico=stats.wilcoxon((y - p) ** 2, (y - lin) ** 2).pvalue,
                    DM=t0, p_DM=p0, p_DM_HAC24=p24, IC95_dif_RMSE_inf=ic[0], IC95_dif_RMSE_sup=ic[1]))
res = pd.DataFrame(res)
res.to_csv(f"{SAIDA}/analise_testes_mlp_vs_linear.csv", index=False, encoding="utf-8-sig")
log("\n== MLP (base) x regressão linear, teste (n=%d horas) ==" % len(y))
log("dif_RMSE < 0 significa MLP melhor. IC95 por bootstrap em blocos de 24 h.")
log(res.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
open(f"{SAIDA}/analise_estatistica_relatorio.txt", "w", encoding="utf-8").write("\n".join(rel) + "\n")
