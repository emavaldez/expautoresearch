"""C0: ¿cuánto importa el orden de los meses? (diagnóstico de la línea "secuencias mensuales", estilo EBES)

Si un LightGBM rinde igual con los lags 1 a 5 desordenados que ordenados, una red que lee la secuencia en orden tiene
poco para ganar mirando el orden. Cinco versiones de las columnas, con el mismo modelo, los mismos clientes y las mismas
semillas:

    a  sólo el mes actual (las 152 crudas)
    b  actual + lags 1 y 2 y deltas 1 y 2 (como el baseline de la cátedra)
    c  actual + resúmenes sin orden de m-5 a m-1: media, mínimo, máximo y desvío
    d  actual + lags 1 a 5 con los meses mezclados al azar en cada fila (la misma permutación para todas las variables
       de la fila: se conserva qué valores van juntos en un mes, se pierde cuál mes es cuál)
    e  actual + lags 1 a 5 ordenados

Pliegues (un mes de entrenamiento, dos meses de distancia, como en el aula): 201906 -> 201908 y 201907 -> 201909. Los
dos meses de entrenamiento tienen sus 5 meses previos en los datos. 201910 (el test de v4) no se toca.

    ~/.venvs/dmeyf/bin/python lineas/c0_orden.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
import prepare  # noqa: E402

ID, MES, CLASE = prepare.ID, prepare.MES, prepare.CLASE
PLIEGUES = [(201906, 201908), (201907, 201909)]
SEMILLAS = prepare.semillas("screening")[:3]
LAGS = 5
SUBMUESTREO = 0.2
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.5,
              max_bin=255, verbosity=-1, num_threads=3)
RONDAS = 300
SALIDA = RAIZ / "lineas" / "resultados" / "c0_orden.json"


def lags_calendario(df: pd.DataFrame, cols: list, meses: list) -> np.ndarray:
    """(filas de `meses`, LAGS, variables): el valor de cada variable k meses antes, por mes calendario (NaN si falta)."""
    idx = pd.MultiIndex.from_arrays([df[ID].to_numpy(), df[MES].to_numpy()])
    tabla = pd.DataFrame(df[cols].to_numpy(np.float32), index=idx)
    filas = df[df[MES].isin(meses)]
    out = np.full((len(filas), LAGS, len(cols)), np.nan, np.float32)
    for k in range(1, LAGS + 1):
        previo = [prepare.sumar_meses(m, -k) for m in filas[MES]]
        clave = pd.MultiIndex.from_arrays([filas[ID].to_numpy(), np.asarray(previo)])
        out[:, k - 1, :] = tabla.reindex(clave).to_numpy(np.float32)
    return out


def variantes(X0: np.ndarray, L: np.ndarray, cols: list, semilla: int) -> dict:
    """Las cinco matrices de columnas (como DataFrames con nombres)."""
    def df(bloques):
        return pd.DataFrame(np.concatenate([b for _, b in bloques], axis=1),
                            columns=[f"{n}{c}" for n, b in bloques for c in cols])
    with np.errstate(all="ignore"):
        d1, d2 = X0 - L[:, 0], X0 - L[:, 1]
        previos = L  # m-1 .. m-5
        res = [("media", np.nanmean(previos, 1)), ("min", np.nanmin(previos, 1)), ("max", np.nanmax(previos, 1)),
               ("desvio", np.nanstd(previos, 1))]
    perm = np.argsort(np.random.default_rng(semilla).random((len(L), LAGS)), axis=1)
    mezclados = np.take_along_axis(L, perm[:, :, None], axis=1)
    return {
        "a": df([("x", X0)]),
        "b": df([("x", X0), ("lag1_", L[:, 0]), ("lag2_", L[:, 1]), ("d1_", d1), ("d2_", d2)]),
        "c": df([("x", X0)] + res),
        "d": df([("x", X0)] + [(f"lag{k + 1}_", mezclados[:, k]) for k in range(LAGS)]),
        "e": df([("x", X0)] + [(f"lag{k + 1}_", L[:, k]) for k in range(LAGS)]),
    }


def main() -> int:
    t0 = time.time()
    df = prepare.cargar()
    cols = [c for c in df.columns if c not in (ID, MES, CLASE)]
    meses = sorted({m for p in PLIEGUES for m in p})
    L = lags_calendario(df, cols, meses)
    filas = df[df[MES].isin(meses)].reset_index(drop=True)
    X0 = filas[cols].to_numpy(np.float32)
    print(f"lags listos ({time.time() - t0:.0f} s): {L.shape}", flush=True)
    res = {}
    for tr_mes, te_mes in PLIEGUES:
        ftr, fte = (filas[MES] == tr_mes).to_numpy(), (filas[MES] == te_mes).to_numpy()
        clase_tr = filas.loc[ftr, CLASE].astype(str).to_numpy()
        y_tr = (clase_tr != "CONTINUA").astype(int)
        y_te = (filas.loc[fte, CLASE] == "BAJA+2").to_numpy()
        for s in SEMILLAS:
            V = variantes(X0, L, cols, s)
            sigue = (np.random.default_rng(s).random(ftr.sum()) < SUBMUESTREO) | (y_tr == 1)
            for v, X in V.items():
                t1 = time.time()
                Xtr = X[ftr].iloc[np.flatnonzero(sigue)]
                m = lgb.train({**PARAMS, "seed": s}, lgb.Dataset(Xtr, label=y_tr[sigue]), num_boost_round=RONDAS)
                p = m.predict(X[fte])
                gm, nm = prepare.ganancia_suavizada(p, y_te)
                res.setdefault(v, {}).setdefault(str(te_mes), {})[str(s)] = {"auc": prepare.auc(p, y_te), "meseta": gm}
                print(f"{tr_mes}->{te_mes} semilla {s} {v}: AUC {prepare.auc(p, y_te):.4f} meseta {gm / 1e6:.1f} M "
                      f"({X.shape[1]} columnas, {time.time() - t1:.0f} s)", flush=True)
    resumen = {}
    for v in res:
        auc = np.mean([x["auc"] for mes in res[v].values() for x in mes.values()])
        mes_ = np.mean([x["meseta"] for mes in res[v].values() for x in mes.values()])
        d = [np.mean([res[v][m][s]["meseta"] - res["b"][m][s]["meseta"] for m in res[v]]) for s in map(str, SEMILLAS)]
        resumen[v] = {"auc": auc, "meseta": mes_, "vs_b_meseta": float(np.mean(d)),
                      "vs_b_se": float(np.std(d, ddof=1) / np.sqrt(len(d)))}
        print(f"{v}: AUC {auc:.4f} | meseta {mes_ / 1e6:.1f} M | contra b {np.mean(d) / 1e6:+.1f} ± "
              f"{resumen[v]['vs_b_se'] / 1e6:.1f} M", flush=True)
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    SALIDA.write_text(json.dumps({"resumen": resumen, "detalle": res}, indent=1) + "\n", encoding="utf-8")
    print(f"listo en {time.time() - t0:.0f} s -> {SALIDA}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
