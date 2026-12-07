"""Reglas de program.md que se pueden chequear (sin datos): python -m unittest discover -s tests

- prepare.py y config.py definen el problema y cómo se mide: no cambian sin actualizar tests/arnes.sha256.
- train.py no mira 2020: ni cargar(produccion=True) ni tools/produccion.py.
- Nada de datos en git.
"""
import hashlib
import re
import subprocess
import sys
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
ARNES = ("prepare.py", "config.py")
MANIFIESTO = RAIZ / "tests" / "arnes.sha256"


def hashes() -> dict[str, str]:
    return {n: hashlib.sha256((RAIZ / n).read_bytes()).hexdigest() for n in ARNES}


class Reglas(unittest.TestCase):
    def test_arnes_fijo(self):
        esperado = dict(l.split("  ", 1)[::-1] for l in MANIFIESTO.read_text().splitlines() if l.strip())
        self.assertEqual(hashes(), esperado,
                         "prepare.py y config.py definen el problema: tocarlos es hacer trampa. Si es un cambio de "
                         "protocolo acordado, anotalo en PROTOCOLO.md y corré `python tests/test_reglas.py --actualizar`.")

    def test_train_no_mira_2020(self):
        fuente = (RAIZ / "train.py").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"produccion\s*=\s*True|tools[./]produccion|import produccion", fuente),
                          "train.py no usa 2020: la producción la corre una persona sobre el modelo ya elegido.")

    def test_nada_de_datos_en_git(self):
        rutas = subprocess.run(["git", "ls-files"], cwd=RAIZ, capture_output=True, text=True).stdout.split()
        malos = [r for r in rutas if r.endswith((".parquet", ".feather", ".pkl", ".npy", ".csv.gz"))
                 or r.startswith(("datos/", "cache/"))]
        self.assertEqual(malos, [], "nada de datos ni caché en git")


if __name__ == "__main__":
    if "--actualizar" in sys.argv:
        MANIFIESTO.write_text("".join(f"{h}  {n}\n" for n, h in hashes().items()))
    else:
        unittest.main()
