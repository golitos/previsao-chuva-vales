"""Testes unitários dos scripts do TC. Uso (na pasta do projeto):  pytest -v

Os testes de dados reais (marcados com a fixture `reais`) conferem os arquivos gerados
pelo pipeline e são pulados se esses arquivos não existirem (eles não vão para o Git).
Os testes que treinam a rede são pulados se o PyTorch não estiver instalado.
"""
import os

import numpy as np
import pandas as pd
import pytest

import inspecionar_demetra as insp
import preprocessamento_baselines as prep
import treinar_mlp as mlp

NPZ = os.path.join("preprocessamento_saida", "conjuntos.npz")
CSV_BASE = os.path.join("preprocessamento_saida", "resultados_baselines.csv")


@pytest.fixture(scope="module")
def reais():
    if not (os.path.exists(NPZ) and os.path.exists(CSV_BASE)):
        pytest.skip("arquivos gerados pelo pipeline não encontrados")
    return np.load(NPZ, allow_pickle=True), pd.read_csv(CSV_BASE, encoding="utf-8-sig")


def serie_sintetica(inicio="2025-05-07 00:00", horas=120):
    idx = pd.date_range(inicio, periods=horas, freq="h")
    return pd.DataFrame({"chuva": 0.0, "temp": 20.0, "umid": 80.0, "pres": 1010.0,
                         "vel": 5.0, "dir": 90.0, "rad": 100.0}, index=idx)


# ------------------------------------------------------------ inspecionar_demetra.py
def test_converter_datas_aceita_formato_brasileiro_e_iso():
    s = pd.Series(["01/10/2024 00:05:00", "2024-10-01 00:10:00", "texto invalido"])
    d = insp.converter_datas(s)
    assert d.iloc[0] == pd.Timestamp("2024-10-01 00:05")
    assert d.iloc[1] == pd.Timestamp("2024-10-01 00:10")
    assert pd.isna(d.iloc[2])


def test_estimar_frequencia_retorna_o_intervalo_mais_comum():
    t = pd.Series(pd.to_datetime(["2024-10-01 00:00", "2024-10-01 00:05", "2024-10-01 00:10", "2024-10-01 00:30"]))
    assert insp.estimar_frequencia(t) == pd.Timedelta(minutes=5)


def test_analisar_intervalos_conta_registros_ausentes_na_lacuna():
    t = pd.Series(pd.to_datetime(["2024-10-01 00:00", "2024-10-01 00:05", "2024-10-01 00:25"]))
    r = insp.analisar_intervalos(t, pd.Timedelta(minutes=5))
    assert len(r) == 1
    assert r[0]["tipo"] == "lacuna" and r[0]["intervalos_esperados_ausentes"] == 3


def test_maior_sequencia_constante():
    g = pd.DataFrame({"Data": pd.date_range("2024-01-01", periods=6, freq="h"),
                      "Valor": [1.0, 0.0, 0.0, 0.0, 2.0, 0.0]})
    tam, valor, ini, fim = insp.maior_sequencia_constante(g)
    assert (tam, valor) == (3, 0.0)
    assert ini == pd.Timestamp("2024-01-01 01:00") and fim == pd.Timestamp("2024-01-01 03:00")


# ------------------------------------------------------------ preprocessamento: limpeza
def test_leitura_de_pressao_fora_da_faixa_fisica_vira_ausente():
    df = serie_sintetica("2025-06-01 00:00")               # período sem episódio de falha
    df.loc["2025-06-01 10:00", "pres"] = 849.68          # caso real de 04/04/2025
    out = prep.limpar(df, [])
    assert np.isnan(out.loc["2025-06-01 10:00", "pres"])
    assert out["pres"].notna().sum() == len(df) - 1       # só essa leitura foi removida


def test_episodio_de_falha_marca_todas_as_variaveis_como_ausentes():
    df = serie_sintetica(horas=200)
    out = prep.limpar(df, [])
    ini, fim = prep.EPISODIOS_FALHA[0]
    m = (out.index >= ini) & (out.index <= fim)
    assert m.sum() == 39                                   # 08/05 18h a 10/05 08h
    assert out.loc[m].isna().all().all()
    assert out.loc[~m].notna().all().all()


def test_chuva_acima_do_limite_vira_ausente_e_chuva_valida_permanece():
    df = serie_sintetica("2025-06-01 00:00")
    df.loc["2025-06-01 05:00", "chuva"] = 250.0
    df.loc["2025-06-01 06:00", "chuva"] = 38.4
    out = prep.limpar(df, [])
    assert np.isnan(out.loc["2025-06-01 05:00", "chuva"])
    assert out.loc["2025-06-01 06:00", "chuva"] == 38.4


def test_nenhum_valor_ausente_e_preenchido():
    df = serie_sintetica("2025-06-01 00:00")
    df.loc["2025-06-01 08:00", "temp"] = np.nan
    out = prep.limpar(df, [])
    assert np.isnan(out.loc["2025-06-01 08:00", "temp"])


def test_salto_de_pressao_acima_de_10_hpa_e_removido_e_o_retorno_e_mantido():
    idx = pd.date_range("2025-04-09 00:00", periods=5, freq="h")
    p = pd.Series([1010.0, 1010.0, 1030.0, 1010.0, 1010.0], index=idx)
    out, inval = prep.limpar_pressao(p)
    assert inval == [idx[2]]
    assert out.notna().sum() == 4


def test_queda_gradual_de_pressao_nao_e_removida():
    idx = pd.date_range("2025-12-09 00:00", periods=12, freq="h")
    p = pd.Series(np.linspace(1010.0, 987.6, 12), index=idx)  # cerca de 2 hPa por hora
    out, inval = prep.limpar_pressao(p)
    assert inval == [] and out.notna().all()


def test_pressao_aceita_novo_patamar_apos_24_horas_rejeitadas():
    idx = pd.date_range("2025-04-01 00:00", periods=40, freq="h")
    p = pd.Series([1010.0] + [1030.0] * 39, index=idx)
    out, inval = prep.limpar_pressao(p)
    assert len(inval) == prep.REINICIO_PRESSAO_HORAS      # 24 rejeitadas
    assert out.iloc[-1] == 1030.0                          # depois o patamar novo é aceito


# ------------------------------------------------------------ preprocessamento: atributos e janelas
def test_atributos_por_hora_sao_12_na_configuracao_do_tc():
    f = prep.criar_atributos(serie_sintetica(), usar_umidade=False, usar_radiacao=True, codif_temporal=True)
    assert list(f.columns) == ["chuva", "temp", "pres", "dpres3", "vel", "dir_sen", "dir_cos", "rad",
                               "hora_sen", "hora_cos", "mes_sen", "mes_cos"]
    assert "umid" not in f.columns                         # umidade fora do modelo principal


def test_codificacao_ciclica_fica_entre_menos_um_e_um():
    f = prep.criar_atributos(serie_sintetica(horas=500), False, True, True)
    for c in ("dir_sen", "dir_cos", "hora_sen", "hora_cos", "mes_sen", "mes_cos"):
        assert f[c].between(-1, 1).all()


def test_variacao_de_pressao_em_3_horas():
    df = serie_sintetica()
    df["pres"] = 1000.0 + np.arange(len(df))
    f = prep.criar_atributos(df, False, True, True)
    assert f["dpres3"].iloc[3:].eq(3.0).all() and f["dpres3"].iloc[:3].isna().all()


def test_janela_de_6_horas_gera_72_entradas_e_alvo_em_t_mais_1():
    df = serie_sintetica(horas=60)
    df["chuva"] = 1000.0 + np.arange(len(df))              # valores distintos para rastrear cada hora
    f = prep.criar_atributos(df, False, True, True)
    X, y, datas, persist, nomes = prep.montar_janelas(f, df["chuva"], janela=6, horizonte=1)
    assert X.shape[1] == 72 and len(nomes) == 72
    assert datas[0] == df.index[9]                          # primeira janela válida termina em t=8
    assert y[0] == df["chuva"].iloc[9] and persist[0] == df["chuva"].iloc[8]


def test_janela_nao_contem_o_valor_do_alvo():
    df = serie_sintetica(horas=60)
    df["chuva"] = 5000.0 + np.arange(len(df))              # fora da faixa dos demais atributos
    f = prep.criar_atributos(df, False, True, True)
    X, y, *_ = prep.montar_janelas(f, df["chuva"], 6, 1)
    assert not any(y[i] in X[i] for i in range(len(y)))


def test_amostras_com_valor_ausente_sao_descartadas_sem_preenchimento():
    df = serie_sintetica(horas=80)
    df["chuva"] = 1000.0 + np.arange(len(df))
    df.loc[df.index[50], "temp"] = np.nan
    f = prep.criar_atributos(df, False, True, True)
    _, _, datas, _, _ = prep.montar_janelas(f, df["chuva"], 6, 1)
    descartadas = set(df.index[51:57])                      # janelas que incluem a hora 50
    assert descartadas.isdisjoint(set(datas))
    assert df.index[58] in set(datas)


def test_metricas_do_preprocessamento_conferem_com_calculo_manual():
    y = np.array([0.0, 1.0, 2.0, 5.0]); p = np.array([0.0, 2.0, 2.0, 3.0])
    m = prep.metricas(y, p)
    assert m["MAE"] == pytest.approx(0.75)
    assert m["RMSE"] == pytest.approx(np.sqrt(5 / 4))
    assert m["R2"] == pytest.approx(1 - 5 / np.sum((y - y.mean()) ** 2))


# ------------------------------------------------------------ dados reais gerados pelo pipeline
def test_divisao_cronologica_sem_sobreposicao_e_com_as_contagens_do_tc(reais):
    z, _ = reais
    tr, va, te = (pd.to_datetime(z[f"datas_{n}"]) for n in ("treino", "validacao", "teste"))
    assert tr.max() < va.min() and va.max() < te.min()
    assert (len(tr), len(va), len(te)) == (12900, 2184, 2215)
    assert tr.min() >= pd.Timestamp("2024-10-01") and te.max() <= pd.Timestamp("2026-10-01 23:00")


def test_normalizacao_foi_ajustada_so_no_treino(reais):
    z, _ = reais
    assert np.abs(z["X_treino"].mean(axis=0)).max() < 1e-6
    assert np.allclose(z["X_treino"].std(axis=0), 1.0, atol=1e-6)
    assert np.abs(z["X_teste"].mean(axis=0)).max() > 1e-3   # teste não tem média zero: não entrou no ajuste
    assert z["X_treino"].shape[1] == 72


def test_baselines_simples_reproduzem_o_csv_publicado(reais):
    z, base = reais
    y = z["y_teste"]
    t = base[(base.conjunto == "teste") & (base.recorte == "todas_as_horas")].set_index("modelo")
    rmse = lambda p: float(np.sqrt(np.mean((y - p) ** 2)))
    assert rmse(np.zeros_like(y)) == pytest.approx(t.loc["zero", "RMSE"], abs=5e-5)
    assert rmse(z["persist_teste"]) == pytest.approx(t.loc["persistencia", "RMSE"], abs=5e-5)
    assert rmse(np.full_like(y, z["y_treino"].mean())) == pytest.approx(t.loc["media_treino", "RMSE"], abs=5e-5)


def test_regressao_linear_reproduz_o_csv_publicado(reais):
    from sklearn.linear_model import LinearRegression
    z, base = reais
    lr = LinearRegression().fit(z["X_treino"], z["y_treino"])
    p = np.clip(lr.predict(z["X_teste"]), 0, None)
    esperado = base[(base.conjunto == "teste") & (base.modelo == "regressao_linear")
                    & (base.recorte == "todas_as_horas")]["RMSE"].iloc[0]
    assert float(np.sqrt(np.mean((z["y_teste"] - p) ** 2))) == pytest.approx(esperado, abs=5e-5)


# ------------------------------------------------------------ treinar_mlp.py (sem PyTorch)
def test_grade_tem_48_configuracoes_unicas_e_inclui_a_final():
    cfgs = mlp.configs_da_grade()
    ids = [mlp.id_config(c) for c in cfgs]
    assert len(cfgs) == 48 and len(set(ids)) == 48
    assert "L1_N16_lr0.001_d0.2_b64" in ids
    assert mlp.config_por_id("L1_N16_lr0.001_d0.2_b64")["neuronios"] == 16


def test_metricas_da_mlp_e_recorte_de_horas_com_chuva():
    y = np.array([0.0, 0.0, 2.0, 4.0]); p = np.array([1.0, 0.0, 2.0, 2.0])
    m = mlp.metricas_conjunto("t", y, p)
    assert m["t_MAE"] == pytest.approx(0.75)
    assert m["t_RMSE"] == pytest.approx(np.sqrt(5 / 4))
    assert m["t_MAE_chuva"] == pytest.approx(1.0)           # só y > 0: erros 0 e 2
    assert m["t_RMSE_chuva"] == pytest.approx(np.sqrt(2.0))


def test_previsao_perfeita_tem_r2_igual_a_1():
    y = np.array([0.0, 1.0, 3.0]); m = mlp.metricas_conjunto("t", y, y.copy())
    assert m["t_RMSE"] == 0 and m["t_R2"] == pytest.approx(1.0)


def test_inverter_corta_negativos_em_zero_e_desfaz_o_log():
    assert (mlp.inverter(np.array([-1.0, 0.5]), "mm") == [0.0, 0.5]).all()
    y = np.array([0.0, 1.0, 10.0, 38.4])
    assert mlp.inverter(mlp.transformar(y, "log1p"), "log1p") == pytest.approx(y)
    assert np.isfinite(mlp.inverter(np.array([1e6]), "log1p")).all()  # trava contra overflow


def test_ranking_ordena_pelo_menor_rmse_medio_de_validacao():
    df = pd.DataFrame({"id_config": ["A", "A", "B", "B"], "semente": [0, 1, 0, 1],
                       "val_RMSE": [1.0, 1.0, 0.9, 0.9], "val_MAE": 0.2, "val_R2": 0.1, "teste_RMSE": 1.0,
                       "teste_MAE": 0.3, "teste_R2": 0.2, "epocas": 10, "tempo_s": 1.0})
    assert mlp.ranking(df).index[0] == "B"


# ------------------------------------------------------------ treinar_mlp.py (com PyTorch)
def dados_pequenos(n=300, k=72):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, k)).astype(np.float32)
    y = np.clip(X[:, 0] + rng.normal(scale=0.3, size=n), 0, None)
    return {"X_treino": X, "y_treino": y, "X_validacao": X[:100], "y_validacao": y[:100],
            "X_teste": X[:80], "y_teste": y[:80]}


def test_treino_e_reprodutivel_com_a_mesma_semente():
    pytest.importorskip("torch")
    cfg = mlp.config_por_id("L1_N16_lr0.001_d0.2_b64")
    a = mlp.treinar_uma(cfg, 0, dados_pequenos(), "mm", "cpu")
    b = mlp.treinar_uma(cfg, 0, dados_pequenos(), "mm", "cpu")
    assert np.allclose(a[1], b[1])


def test_treino_respeita_parada_antecipada_e_devolve_previsoes_do_tamanho_certo():
    pytest.importorskip("torch")
    cfg = mlp.config_por_id("L1_N16_lr0.001_d0.2_b64")
    pv, pt, info = mlp.treinar_uma(cfg, 1, dados_pequenos(), "mm", "cpu")
    assert len(pv) == 100 and len(pt) == 80
    assert 1 <= info["melhor_epoca"] <= info["epocas"] <= mlp.MAX_EPOCAS
    assert info["epocas"] - info["melhor_epoca"] <= mlp.PACIENCIA or info["epocas"] == mlp.MAX_EPOCAS
