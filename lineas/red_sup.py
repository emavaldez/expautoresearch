"""C1: la probabilidad de una red de secuencias como columna del general (stacking, como Mena et al.).

La red preentrenada sin etiquetas (lineas/red_pre.py) se ajusta con la clase (BAJA+1 o BAJA+2 contra CONTINUA) y su
probabilidad entra al general como una columna más (perilla red_columnas, familia "sup"); no se promedia con LightGBM
como en H29 o V121. Para cada mes que se puntúa (m), con lo que se sabía en m:

- entrena con los meses de la ventana de v4 que tienen clase completa (m-5 a m-2, como el general);
- las filas de entrenamiento reciben la probabilidad FUERA DE MUESTRA: 5 pliegues por cliente (nunca por fila: el mismo
  cliente aparece en varios meses y la red lo reconocería);
- el intermedio (m-1) y el mes que se puntúa reciben la de la red entrenada con todos.

Salida: C.CACHE/lineas/red_sup_v{ventana}.parquet con (numero_de_cliente, foto_mes, mes_puntua, red_sup) y un
diagnóstico: la AUC de la red sola en cada mes que se puntúa.

    ~/.venvs/dmeyf/bin/python lineas/red_sup.py --ventana 3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "lineas"))
import config as C  # noqa: E402
import prepare  # noqa: E402
import red_pre  # noqa: E402

ID, MES, CLASE = prepare.ID, prepare.MES, prepare.CLASE
MESES_PUNTUA = [201907, 201908, 201909, 201910]
PLIEGUES = 5
EPOCAS, LOTE, LR = 3, 1024, 1e-3
SUBMUESTREO = 0.2
SEMILLA = 800011


class Sup(torch.nn.Module):
    def __init__(self, base: red_pre.Red):
        super().__init__()
        self.base = base
        self.cabeza = torch.nn.Linear(base.gru.hidden_size, 1)

    def forward(self, x):
        z, _ = self.base(x)
        return self.cabeza(z[:, -1]).squeeze(-1)


def entrenar(P, pres, c, t, y, estado, disp, semilla):
    torch.manual_seed(semilla)
    base = red_pre.Red(2 * P.shape[2] + 1, red_pre.H, P.shape[2])
    base.load_state_dict(estado)
    red = Sup(base).to(disp)
    opt = torch.optim.Adam(red.parameters(), lr=LR)
    perdida = torch.nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(semilla)
    for _ in range(EPOCAS):
        red.train()
        orden = rng.permutation(len(c))
        for i in range(0, len(orden), LOTE):
            j = orden[i:i + LOTE]
            x, _, _ = red_pre.entrada(P, pres, c[j], t[j])
            opt.zero_grad()
            perdida(red(torch.from_numpy(x).to(disp)), torch.from_numpy(y[j].astype(np.float32)).to(disp)).backward()
            opt.step()
    red.eval()
    return red


def predecir(red, P, pres, c, t, disp):
    out = []
    with torch.no_grad():
        for i in range(0, len(c), 16384):
            x, _, _ = red_pre.entrada(P, pres, c[i:i + 16384], t[i:i + 16384])
            out.append(torch.sigmoid(red(torch.from_numpy(x).to(disp))).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ventana", type=int, default=3)
    a = ap.parse_args()
    red_pre.VENTANA = a.ventana
    torch.set_num_threads(2)
    disp = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.time()
    df = prepare.cargar()
    cols = [c for c in df.columns if c not in (ID, MES, CLASE)]
    P, pres, ids, meses, ci, mi = red_pre.panel(df, cols)
    estado = torch.load(C.CACHE / "lineas" / f"red_pre_v{a.ventana}.pt")
    clase = df[CLASE].astype(str).to_numpy()
    mes_fila = df[MES].to_numpy()
    salida, diag = [], {}
    for m in MESES_PUNTUA:
        tm = [prepare.sumar_meses(m, -k) for k in range(5, 1, -1)]  # m-5 .. m-2
        tm = [x for x in tm if prepare.sumar_meses(x, -2) >= 201901]  # con 2 meses de historia, como el general
        ftr = np.isin(mes_fila, tm)
        y = (clase[ftr] != "CONTINUA")
        rng = np.random.default_rng(SEMILLA + m)
        cli = df[ID].to_numpy()[ftr]
        pliegue = pd.Series(rng.permutation(len(np.unique(cli))) % PLIEGUES, index=np.unique(cli)).reindex(cli).to_numpy()
        sigue = (rng.random(ftr.sum()) < SUBMUESTREO) | y
        c_tr, t_tr = ci[ftr], mi[ftr]
        oof = np.zeros(ftr.sum(), np.float32)
        for k in range(PLIEGUES):
            e = sigue & (pliegue != k)
            red = entrenar(P, pres, c_tr[e], t_tr[e], y[e], estado, disp, SEMILLA + k)
            oof[pliegue == k] = predecir(red, P, pres, c_tr[pliegue == k], t_tr[pliegue == k], disp)
        red = entrenar(P, pres, c_tr[sigue], t_tr[sigue], y[sigue], estado, disp, SEMILLA)
        fsc = np.isin(mes_fila, [prepare.sumar_meses(m, -1), m])
        p_sc = predecir(red, P, pres, ci[fsc], mi[fsc], disp)
        for f, p in ((ftr, oof), (fsc, p_sc)):
            salida.append(pd.DataFrame({ID: df[ID].to_numpy()[f], MES: mes_fila[f], "mes_puntua": m, "red_sup": p.astype(np.float32)}))
        fm = mes_fila == m
        yb2 = clase[fm] == "BAJA+2"
        p_m = p_sc[mes_fila[fsc] == m]
        oof_auc = prepare.auc(oof, y)
        diag[str(m)] = {"auc": prepare.auc(p_m, yb2), "meseta": prepare.ganancia_suavizada(p_m, yb2)[0],
                        "auc_oof_entrenamiento": oof_auc, "meses_entrenamiento": tm}
        print(f"{m}: red sola AUC {diag[str(m)]['auc']:.4f} | meseta {diag[str(m)]['meseta'] / 1e6:.1f} M | AUC fuera de "
              f"muestra en entrenamiento {oof_auc:.4f} ({time.time() - t0:.0f} s)", flush=True)
    out = pd.concat(salida, ignore_index=True)
    ruta = C.CACHE / "lineas" / f"red_sup_v{a.ventana}.parquet"
    out.to_parquet(ruta)
    (RAIZ / "lineas" / "resultados" / f"red_sup_v{a.ventana}.json").write_text(json.dumps(diag, indent=1) + "\n", encoding="utf-8")
    print(f"listo en {time.time() - t0:.0f} s -> {ruta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
