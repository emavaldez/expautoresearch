"""D0: un modelo fundacional tabular (TabICL v2, checkpoint 2026-02) contra LightGBM con los mismos datos.

El benchmark de ICML 2026 sobre churn dice que los modelos fundacionales tabulares le ganan a XGBoost; sus datasets son
chicos y sin historia. Acá: las variables de R6 (con lags y deltas), la ventana de v4 y la clase BAJA+1 o BAJA+2. Un
modelo de contexto no puede leer cientos de miles de filas, así que la comparación justa es con el mismo contexto:

    lgb_todo     LightGBM con todas las filas de entrenamiento (CONTINUA al 20%) y las 200 columnas
    lgb_ctx      LightGBM con el mismo contexto que TabICL (todas las bajas + CONTINUA hasta N_CONTEXTO filas)
    tabicl_ctx   TabICL con ese contexto
    r6           referencia: el ensamble de R6 en ese mes (de las corridas del loop), si está guardado

Las 200 columnas son las que más usa lgb_todo (ganancia). Pliegues: 201907 y 201908 (decisión de v4); 201910 no.
TabICL corre en un proceso aparte, sin LightGBM: juntos en un proceso se cuelgan o se caen (OpenMP), como la GRU de
H29. Los datos van y vienen por archivos .npy en la caché.

    ~/.venvs/dmeyf/bin/python lineas/d0_tabicl.py            # los dos pliegues, el mes entero
    ~/.venvs/dmeyf/bin/python lineas/d0_tabicl.py --prueba   # 2.000 filas del mes, para medir el tiempo
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
MESES = [201907, 201908]
N_CONTEXTO = 10_000  # con 20.000 la atención pasa el máximo de la GPU de la Mac (INT_MAX)
N_COLS = 200
SEMILLA = 800011
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.5,
              max_bin=255, verbosity=-1, num_threads=4)
RONDAS = 400
SALIDA = RAIZ / "lineas" / "resultados" / "d0_tabicl.json"


def trabajador(carpeta: Path) -> None:
    """El proceso de TabICL: lee ctx_X, ctx_y y test_X, escribe prob.npy. No importa LightGBM."""
    import torch
    from tabicl import TabICLClassifier
    torch.set_num_threads(2)  # la GPU hace el trabajo; así no le saca núcleos al loop de v4
    disp = "mps" if torch.backends.mps.is_available() else "cpu"
    X, y, T = (np.load(carpeta / f"{n}.npy") for n in ("ctx_X", "ctx_y", "test_X"))
    t0 = time.time()
    clf = TabICLClassifier(device=disp, random_state=SEMILLA, batch_size=1, kv_cache=True)
    clf.fit(X, y)
    p = []
    for i in range(0, len(T), 1024):
        p.append(clf.predict_proba(T[i:i + 1024])[:, 1])
        print(f"tabicl {i + len(p[-1]):,}/{len(T):,} filas ({time.time() - t0:.0f} s)", flush=True)
    np.save(carpeta / "prob.npy", np.concatenate(p))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prueba", action="store_true")
    ap.add_argument("--trabajador")
    a = ap.parse_args()
    if a.trabajador:
        trabajador(Path(a.trabajador))
        return 0
    import lightgbm as lgb
    sys.path.insert(0, str(RAIZ))
    sys.path.insert(0, str(RAIZ / "v4"))
    import arnes
    import prepare

    def metricas(p, y):
        return {"auc": prepare.auc(p, y), "meseta": prepare.ganancia_suavizada(p, y)[0]}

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
        print(mes, "lightgbm listo", json.dumps(r), f"({time.time() - t0:.0f} s)", flush=True)
        carpeta = arnes.C.CACHE / "lineas" / f"d0_{mes}{'_prueba' if a.prueba else ''}"
        carpeta.mkdir(parents=True, exist_ok=True)
        np.save(carpeta / "ctx_X.npy", train.iloc[ctx][top].to_numpy(np.float32))
        np.save(carpeta / "ctx_y.npy", ytr[ctx])
        np.save(carpeta / "test_X.npy", S.to_numpy(np.float32))
        t1 = time.time()
        subprocess.run([sys.executable, __file__, "--trabajador", str(carpeta)], check=True)
        r["tabicl_ctx"] = metricas(np.load(carpeta / "prob.npy"), y[filas])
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
