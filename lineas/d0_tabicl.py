"""D0: un modelo fundacional tabular (TabICL v2, checkpoint 2026-02) contra LightGBM con los mismos datos.

El benchmark de ICML 2026 sobre churn dice que los modelos fundacionales tabulares le ganan a XGBoost; sus datasets son
chicos y sin historia. Acá: las variables de R6 (con lags y deltas), la ventana de v4 y la clase BAJA+1 o BAJA+2. Un
modelo de contexto no puede leer cientos de miles de filas, así que la comparación justa es con el mismo contexto:

    lgb_todo     LightGBM con todas las filas de entrenamiento (CONTINUA al 20%) y las 200 columnas
    lgb_ctx      LightGBM con el mismo contexto que TabICL (todas las bajas + CONTINUA hasta N_CONTEXTO filas)
    tabicl_ctx   TabICL con ese contexto
    r6           referencia: el ensamble de R6 en ese mes (de las corridas del loop), si está guardado

Las 200 columnas son las que más usa lgb_todo (ganancia). Pliegues: 201907 y 201908 (decisión de v4); 201910 no.

    ~/.venvs/dmeyf/bin/python lineas/d0_tabicl.py            # los dos pliegues, el mes entero
    ~/.venvs/dmeyf/bin/python lineas/d0_tabicl.py --prueba   # 2.000 filas del mes, para medir el tiempo
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "v4"))
import arnes  # noqa: E402
import prepare  # noqa: E402

MESES = [201907, 201908]
N_CONTEXTO = 20_000
N_COLS = 200
SEMILLA = 800011
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.5,
              max_bin=255, verbosity=-1, num_threads=4)
RONDAS = 400
SALIDA = RAIZ / "lineas" / "resultados" / "d0_tabicl.json"


def metricas(p, y):
    return {"auc": prepare.auc(p, y), "meseta": prepare.ganancia_suavizada(p, y)[0]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prueba", action="store_true")
    a = ap.parse_args()
    from tabicl import TabICLClassifier
    import torch
    disp = "mps" if torch.backends.mps.is_available() else "cpu"
    df = prepare.cargar()
    mod = arnes.cargar_modulo(RAIZ / "v4" / "train.py", "r6")
    res = {}
    for mes in MESES[:1] if a.prueba else MESES:
        t0 = time.time()
        train, score, y, info, _ = prepare.datos_fold(df, mod, mes)
        cols = mod._cols(train)
        ytr = (train.clase_ternaria.astype(str) != "CONTINUA").to_numpy().astype(int)
        rng = np.random.default_rng(SEMILLA)
        sigue = (rng.random(len(train)) < 0.2) | (ytr == 1)
        m = lgb.train({**PARAMS, "seed": SEMILLA}, lgb.Dataset(train.loc[sigue, cols], label=ytr[sigue]), num_boost_round=RONDAS)
        top = list(np.array(cols)[np.argsort(-m.feature_importance("gain"))[:N_COLS]])
        m200 = lgb.train({**PARAMS, "seed": SEMILLA}, lgb.Dataset(train.loc[sigue, top], label=ytr[sigue]), num_boost_round=RONDAS)
        pos = np.flatnonzero(ytr == 1)
        neg = rng.choice(np.flatnonzero(ytr == 0), N_CONTEXTO - len(pos), replace=False)
        ctx = np.sort(np.concatenate([pos, neg]))
        mctx = lgb.train({**PARAMS, "seed": SEMILLA}, lgb.Dataset(train.iloc[ctx][top], label=ytr[ctx]), num_boost_round=RONDAS)
        filas = np.arange(len(score))
        if a.prueba:
            filas = np.sort(rng.choice(filas, 2000, replace=False))
        S = score.iloc[filas][top]
        r = {"lgb_todo": metricas(m200.predict(S), y[filas]), "lgb_ctx": metricas(mctx.predict(S), y[filas])}
        t1 = time.time()
        clf = TabICLClassifier(device=disp, random_state=SEMILLA)
        X = train.iloc[ctx][top].to_numpy(np.float32)
        clf.fit(X, ytr[ctx])
        p = np.concatenate([clf.predict_proba(S.iloc[i:i + 4096].to_numpy(np.float32))[:, 1] for i in range(0, len(S), 4096)])
        r["tabicl_ctx"] = metricas(p, y[filas])
        r["tabicl_segundos"] = round(time.time() - t1)
        guardado = arnes.PROBS / "R6" / "screening_p5h3" / f"{mes}.npz"
        if guardado.exists() and not a.prueba:
            z = np.load(guardado)
            r["r6"] = metricas(z["prob"], z["y"])
        res[str(mes)] = r
        print(mes, json.dumps(r), f"({time.time() - t0:.0f} s)", flush=True)
    if not a.prueba:
        SALIDA.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
