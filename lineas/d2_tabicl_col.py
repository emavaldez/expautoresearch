"""D2: la probabilidad de TabICL como columna del general (perilla red_columnas, familia "tab").

D0 dio que TabICL empata con LightGBM cuando los dos ven el mismo contexto de 10.000 filas, y que los dos quedan ~25 M
debajo de R6. Como columna, el árbol puede usar la opinión de otra familia de modelo donde aporte. Para cada mes que
se puntúa (m), con lo que se sabía en m:

- las 200 columnas que más usa un LightGBM de BAJA+1 o BAJA+2 en los meses de entrenamiento (como en D0);
- las filas de entrenamiento reciben la probabilidad FUERA DE MUESTRA: dos mitades por cliente; cada mitad la puntúa un
  contexto sacado de la otra (todas sus bajas + CONTINUA hasta 10.000 filas);
- el intermedio (m-1) y el mes que se puntúa, un contexto sacado de todo el entrenamiento.

TabICL corre en el proceso de d0_tabicl.py --trabajador (sin LightGBM). Salida: C.CACHE/lineas/tabicl_sup.parquet con
(numero_de_cliente, foto_mes, mes_puntua, tabicl).

    ~/.venvs/dmeyf/bin/python lineas/d2_tabicl_col.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
MESES = [201907, 201908, 201909, 201910]
N_CONTEXTO = 10_000
N_COLS = 200
SEMILLA = 800011
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.5,
              max_bin=255, verbosity=-1, num_threads=4)


def tabicl(carpeta: Path, X, y, T) -> np.ndarray:
    carpeta.mkdir(parents=True, exist_ok=True)
    np.save(carpeta / "ctx_X.npy", X.astype(np.float32))
    np.save(carpeta / "ctx_y.npy", y)
    np.save(carpeta / "test_X.npy", T.astype(np.float32))
    subprocess.run([sys.executable, str(RAIZ / "lineas" / "d0_tabicl.py"), "--trabajador", str(carpeta)], check=True,
                   stdout=subprocess.DEVNULL)
    return np.load(carpeta / "prob.npy")


def contexto(y: np.ndarray, filas: np.ndarray, rng) -> np.ndarray:
    pos = filas[y[filas] == 1]
    neg = rng.choice(filas[y[filas] == 0], N_CONTEXTO - len(pos), replace=False)
    return np.sort(np.concatenate([pos, neg]))


def main() -> int:
    import lightgbm as lgb
    sys.path.insert(0, str(RAIZ))
    sys.path.insert(0, str(RAIZ / "v4"))
    import arnes
    import prepare
    df = prepare.cargar()
    mod = arnes.cargar_modulo(RAIZ / "v4" / "train.py", "r6")
    salida, diag = [], {}
    t0 = time.time()
    for m in MESES:
        train, score, y, info, inter = prepare.datos_fold(df, mod, m)
        cols = mod._cols(train)
        ytr = (train.clase_ternaria.astype(str) != "CONTINUA").to_numpy().astype(np.int64)
        rng = np.random.default_rng(SEMILLA + m)
        sigue = (rng.random(len(train)) < 0.2) | (ytr == 1)
        g = lgb.train({**PARAMS, "seed": SEMILLA}, lgb.Dataset(train.loc[sigue, cols], label=ytr[sigue]), num_boost_round=400)
        top = list(np.array(cols)[np.argsort(-g.feature_importance("gain"))[:N_COLS]])
        X = train[top].to_numpy(np.float32)
        cli = train.numero_de_cliente.to_numpy()
        u = np.unique(cli)
        mitad = pd.Series(rng.permutation(len(u)) % 2, index=u).reindex(cli).to_numpy()
        oof = np.zeros(len(train))
        base = arnes.C.CACHE / "lineas" / f"d2_{m}"
        for h in (0, 1):
            ctx = contexto(ytr, np.flatnonzero(mitad != h), rng)
            oof[mitad == h] = tabicl(base / f"mitad{h}", X[ctx], ytr[ctx], X[mitad == h])
            print(f"{m}: mitad {h} lista ({time.time() - t0:.0f} s)", flush=True)
        ctx = contexto(ytr, np.arange(len(train)), rng)
        resto = pd.concat([inter.drop(columns=["baja1"]), score])
        p = tabicl(base / "puntua", X[ctx], ytr[ctx], resto[top].to_numpy(np.float32))
        for f, v in ((train, oof), (resto, p)):
            salida.append(pd.DataFrame({"numero_de_cliente": f.numero_de_cliente.to_numpy(), "foto_mes": f.foto_mes.to_numpy(),
                                        "mes_puntua": m, "tabicl": v.astype(np.float32)}))
        ps = p[len(inter):]
        diag[str(m)] = {"auc": prepare.auc(ps, y), "meseta": prepare.ganancia_suavizada(ps, y)[0],
                        "auc_oof_entrenamiento": prepare.auc(oof, ytr)}
        print(f"{m}: TabICL solo AUC {diag[str(m)]['auc']:.4f} | meseta {diag[str(m)]['meseta'] / 1e6:.1f} M | AUC fuera de "
              f"muestra en entrenamiento {diag[str(m)]['auc_oof_entrenamiento']:.4f} ({time.time() - t0:.0f} s)", flush=True)
        pd.concat(salida, ignore_index=True).to_parquet(arnes.C.CACHE / "lineas" / "tabicl_sup.parquet")
    (RAIZ / "lineas" / "resultados" / "d2_tabicl_col.json").write_text(json.dumps(diag, indent=1) + "\n", encoding="utf-8")
    print(f"listo en {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
