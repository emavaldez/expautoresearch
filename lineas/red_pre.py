"""B: preentrenamiento sin etiquetas sobre la secuencia mensual de cada cliente (línea "modelos fundacionales").

Una GRU lee los 6 meses de un cliente (m-5 a m, las 152 crudas pasadas a percentil dentro de cada mes) y en cada paso
predice el mes siguiente. Nunca ve la clase ni si el cliente sigue al mes siguiente: el objetivo son los valores del mes
siguiente cuando el cliente está. Se preentrena SÓLO con ventanas que terminan a lo sumo en 201906 (el primer mes de
decisión de v4 es 201907), así que ninguna columna que sale de acá ve nada posterior a un mes que se puntúa.

Salidas por cliente y mes, para el general de v4 (perilla red_columnas):
- emb_0..emb_{H-1}: el estado de la red en m (la huella del comportamiento);
- sor_*: la sorpresa, el error de predecir el mes m desde m-1, en total y por grupo de variables;
- red_meses: cuántos de los 6 meses de la ventana tiene el cliente;
- pron_<v> y pron_<v>_d (Plan C2): el mes m+1 que pronostica la red para las 20 variables que más usa un LightGBM, y
  su diferencia con el valor de m.

Y un diagnóstico antes de usarlo: regresión logística sobre la huella sola contra la logística sobre las crudas del
mes, entrenadas en 201904 y medidas en 201907 (AUC de BAJA+2).

    ~/.venvs/dmeyf/bin/python lineas/red_pre.py --ventana 6   # o 3 (sin el desfase de los primeros meses de 2019)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
import config as C  # noqa: E402
import prepare  # noqa: E402

ID, MES, CLASE = prepare.ID, prepare.MES, prepare.CLASE
VENTANA = 6  # se cambia con --ventana
H = 64
ENTRENA_HASTA = 201906
EPOCAS, LOTE, LR, PACIENCIA = 12, 1024, 2e-3, 2
SEMILLA = 800011
N_PRONOSTICO = 20
SALIDA = C.CACHE / "lineas" / "red_pre_v{}.parquet"
INFORME = RAIZ / "lineas" / "resultados" / "red_pre_v{}.json"
GRUPOS = {
    "cuentas": ("cuenta", "caja", "plazo_fijo", "inversion", "payroll", "pasivos", "saldo"),
    "tarjetas": ("Visa_", "Master_", "tarjeta"),
    "trx": ("ctrx", "transacciones", "_trx", "homebanking", "callcenter", "cajeros", "mobile", "atm"),
    "prestamos": ("prestamo",),
}


class Red(torch.nn.Module):
    def __init__(self, d: int, h: int, nv: int):
        super().__init__()
        self.entrada = torch.nn.Linear(d, h)
        self.gru = torch.nn.GRU(h, h, batch_first=True)
        self.salida = torch.nn.Linear(h, nv)

    def forward(self, x):
        z, _ = self.gru(torch.relu(self.entrada(x)))
        return z, torch.sigmoid(self.salida(z))  # pred[:, t] es el mes t + 1 (los valores son percentiles en [0, 1])


def panel(df: pd.DataFrame, cols: list):
    """(valores en percentil [clientes, VENTANA - 1 + meses, variables], presente [clientes, ...], ids, meses): con
    VENTANA - 1 meses vacíos adelante, así toda ventana de 6 meses tiene lugar."""
    meses = sorted(df[MES].unique())
    ids = np.sort(df[ID].unique())
    ci = np.searchsorted(ids, df[ID].to_numpy())
    mi = np.searchsorted(meses, df[MES].to_numpy()) + VENTANA - 1
    pct = df.groupby(MES)[cols].rank(pct=True).to_numpy(np.float32)
    P = np.full((len(ids), len(meses) + VENTANA - 1, len(cols)), np.nan, np.float32)
    P[ci, mi] = pct
    pres = np.zeros(P.shape[:2], bool)
    pres[ci, mi] = True
    return P, pres, ids, np.asarray(meses), ci, mi


def entrada(P, pres, c, t):
    """El lote de ventanas que terminan en (cliente c, columna t): (x [B, 6, 2v + 1], valores, válidos)."""
    pasos = t[:, None] + np.arange(-VENTANA + 1, 1)[None, :]
    v = P[c[:, None], pasos]
    pr = pres[c[:, None], pasos]
    nan = np.isnan(v)
    x = np.concatenate([np.where(nan, 0, v), (nan & pr[:, :, None]).astype(np.float32), pr[:, :, None].astype(np.float32)], 2)
    return x, np.where(nan, 0, v), (~nan) & pr[:, :, None]


def perdida(red, P, pres, c, t, disp):
    x, v, ok = entrada(P, pres, c, t)
    x, v, ok = (torch.from_numpy(a).to(disp) for a in (x, v, ok.astype(np.float32)))
    _, pred = red(x)
    e = (pred[:, :-1] - v[:, 1:]) ** 2 * ok[:, 1:]
    return e.sum() / ok[:, 1:].sum().clamp(min=1)


def preentrenar(P, pres, mi_max, disp):
    torch.manual_seed(SEMILLA)
    rng = np.random.default_rng(SEMILLA)
    c, t = np.nonzero(pres[:, : mi_max + 1])
    val = (np.random.default_rng(SEMILLA + 1).random(P.shape[0]) < 0.1)[c]
    ctr, ttr, cva, tva = c[~val], t[~val], c[val], t[val]
    red = Red(2 * P.shape[2] + 1, H, P.shape[2]).to(disp)
    opt = torch.optim.Adam(red.parameters(), lr=LR)
    mejor, sin_mejora, estado = np.inf, 0, None
    for ep in range(EPOCAS):
        t0 = time.time()
        red.train()
        orden = rng.permutation(len(ctr))
        for i in range(0, len(orden), LOTE):
            j = orden[i:i + LOTE]
            opt.zero_grad()
            perdida(red, P, pres, ctr[j], ttr[j], disp).backward()
            opt.step()
        red.eval()
        with torch.no_grad():
            pv = np.mean([float(perdida(red, P, pres, cva[i:i + 8192], tva[i:i + 8192], disp))
                          for i in range(0, len(cva), 8192)])
        print(f"época {ep + 1}: pérdida de validación {pv:.5f} ({time.time() - t0:.0f} s)", flush=True)
        if pv < mejor - 1e-5:
            mejor, sin_mejora, estado = pv, 0, {k: x.detach().clone() for k, x in red.state_dict().items()}
        else:
            sin_mejora += 1
            if sin_mejora >= PACIENCIA:
                break
    red.load_state_dict(estado)
    return red, mejor, len(ctr)


def columnas_pronostico(df: pd.DataFrame, cols: list) -> list:
    """Las 20 variables que más usa un LightGBM de BAJA+1 o BAJA+2 entrenado con 201903-201904 (clase completa en 201906)."""
    tr = df[df[MES].isin([201903, 201904])]
    y = (tr[CLASE].astype(str) != "CONTINUA").astype(int)
    m = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.5,
                       verbosity=-1, num_threads=4, seed=SEMILLA), lgb.Dataset(tr[cols], label=y), num_boost_round=200)
    g = pd.Series(m.feature_importance("gain"), index=cols).sort_values(ascending=False)
    return list(g.index[:N_PRONOSTICO])


def salidas(red, P, pres, ci, mi, cols, pron, disp) -> pd.DataFrame:
    grupo = {g: np.array([any(s in c for s in pref) for c in cols]) for g, pref in GRUPOS.items()}
    ip = np.array([cols.index(c) for c in pron])
    bloques = []
    with torch.no_grad():
        for i in range(0, len(ci), 16384):
            c, t = ci[i:i + 16384], mi[i:i + 16384]
            x, v, ok = entrada(P, pres, c, t)
            z, pred = red(torch.from_numpy(x).to(disp))
            z, pred = z.cpu().numpy(), pred.cpu().numpy()
            e = (pred[:, -2] - v[:, -1]) ** 2
            okm = ok[:, -1]
            fila = {f"emb_{k}": z[:, -1, k] for k in range(H)}
            with np.errstate(invalid="ignore"):
                fila["sor_total"] = (e * okm).sum(1) / okm.sum(1)
                for g, f in grupo.items():
                    fila[f"sor_{g}"] = (e[:, f] * okm[:, f]).sum(1) / okm[:, f].sum(1)
            fila["red_meses"] = pres[c[:, None], t[:, None] + np.arange(-VENTANA + 1, 1)[None, :]].sum(1)
            for k, c_ in zip(ip, pron):
                actual = np.where(okm[:, k], v[:, -1, k], np.nan)
                fila[f"pron_{c_}"] = pred[:, -1, k]
                fila[f"pron_{c_}_d"] = pred[:, -1, k] - actual
            bloques.append(pd.DataFrame(fila).astype(np.float32))
    return pd.concat(bloques, ignore_index=True)


def diagnostico(df: pd.DataFrame, out: pd.DataFrame, cols: list) -> dict:
    """Logística sobre la huella sola contra logística sobre las crudas en percentil (201904 -> 201907, AUC BAJA+2)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    emb = [c for c in out.columns if c.startswith("emb_")]
    res = {}
    tr, te = (df[MES] == 201904).to_numpy(), (df[MES] == 201907).to_numpy()
    ytr = (df.loc[tr, CLASE].astype(str) != "CONTINUA").to_numpy()
    yte = (df.loc[te, CLASE] == "BAJA+2").to_numpy()
    pct = df.groupby(MES)[cols].rank(pct=True).fillna(-1).to_numpy(np.float32)
    for nombre, X in [("crudas", pct), ("huella", out[emb].to_numpy()),
                      ("crudas+huella", np.concatenate([pct, out[emb].to_numpy()], 1))]:
        sc = StandardScaler().fit(X[tr])
        lr = LogisticRegression(C=0.1, max_iter=2000).fit(sc.transform(X[tr]), ytr)
        p = lr.decision_function(sc.transform(X[te]))
        res[nombre] = {"auc": prepare.auc(p, yte), "meseta": prepare.ganancia_suavizada(p, yte)[0]}
        print(f"logística {nombre}: AUC {res[nombre]['auc']:.4f} | meseta {res[nombre]['meseta'] / 1e6:.1f} M", flush=True)
    return res


def main() -> int:
    global VENTANA, SALIDA, INFORME
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ventana", type=int, default=VENTANA)
    VENTANA = ap.parse_args().ventana
    SALIDA, INFORME = Path(str(SALIDA).format(VENTANA)), Path(str(INFORME).format(VENTANA))
    t0 = time.time()
    torch.set_num_threads(2)
    disp = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    df = prepare.cargar()
    cols = [c for c in df.columns if c not in (ID, MES, CLASE)]
    P, pres, ids, meses, ci, mi = panel(df, cols)
    mi_max = int(np.searchsorted(meses, ENTRENA_HASTA)) + VENTANA - 1
    print(f"panel {P.shape} en {time.time() - t0:.0f} s; preentrena con ventanas hasta {meses[mi_max - VENTANA + 1]} en {disp}",
          flush=True)
    red, val, n = preentrenar(P, pres, mi_max, disp)
    red.eval()
    pron = columnas_pronostico(df, cols)
    out = salidas(red, P, pres, ci, mi, cols, pron, disp)
    out.insert(0, MES, df[MES].to_numpy())
    out.insert(0, ID, df[ID].to_numpy())
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(SALIDA)
    torch.save(red.state_dict(), SALIDA.with_suffix(".pt"))
    diag = diagnostico(df, out, cols)
    INFORME.parent.mkdir(parents=True, exist_ok=True)
    INFORME.write_text(json.dumps({"perdida_validacion": val, "ventanas": n, "pronostico": pron, "diagnostico": diag,
                                   "columnas": out.shape[1] - 2, "segundos": round(time.time() - t0)}, indent=1,
                                  ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"listo en {time.time() - t0:.0f} s -> {SALIDA}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
