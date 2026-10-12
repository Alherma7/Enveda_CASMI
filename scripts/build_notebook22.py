"""Writes notebooks/22_rank_fusion.ipynb (plan docs/research/2026-10-12-status-and-plan.md, phase 2.1). Read-only: it
reads data/processed/ranker_gfi/fusion/ written by `scripts/rank_fusion_premise.py`. Refuses to overwrite an existing
notebook unless --force is passed."""
import json
import sys
from pathlib import Path

CELLS = []


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")})


md("""
# 22 — Fusión por posiciones de nuestros dos motores: ¿suma algo?

Tenemos dos formas de ordenar los mismos candidatos de cada molécula:

- **Referencia** (kernel v35, 0,359 en el LB): el **ranker** más la señal de espectros simulados ISDB.
- **Fórmula** (kernel v29, 0,336): la suma a mano de librería, análogos, red de huellas e ISDB, con la compuerta de
  librería.

En los notebooks públicos, el paso con mejor evidencia (+0,016 en su LB) es **fusionar dos motores por posiciones**:
cada candidato recibe `1 / (3 + puesto en el motor A) + a / (3 + puesto en el motor B)` y se reordena. Este cuaderno
mira si hacer eso con nuestros dos motores mejora a la referencia. No calcula nada pesado: lee las tablas que dejó
`scripts/rank_fusion_premise.py`.

**Vocabulario mínimo:**

- **a**: el peso del segundo motor (la fórmula). **a = 0,6 es el que decide** (el valor público, sin ajustar); 0,3 y
  1,0 solo enseñan la forma.
- La fusión se aplica solo cuando la mejor coincidencia de librería es **menor de 0,9** (como la receta pública); en
  el resto se deja el orden de la referencia. `fuse_0.6_all` la aplica siempre.
- **A2 / A1**: los 250 productos naturales de report A tratados como Clase 2 (sin espectro de referencia) y como
  Clase 1 (con él). **B2**: las moléculas poco estudiadas de report B, como Clase 2.
- **Acierto**: recíproco del puesto de la molécula correcta (1 = primera, 0,5 = segunda, 0 = fuera de las 25).
- **Diferencia**: fusión menos referencia sobre las mismas moléculas, con intervalo de confianza al 95 %.

**En qué se apoya:** un notebook público (su barrido de pesos es coherente: 0,370 / 0,378 / 0,382 / 0,366) y esta
medición propia. Ningún artículo. Diferencia importante: los motores públicos son de autores distintos, con
candidatos y señales distintas; los nuestros comparten la misma red de huellas, los mismos análogos y el mismo ISDB.

**Listón fijado antes de ejecutar** (plan del 2026-10-12): la fusión entra en el paquete de la fase 2 si en B2 la
diferencia es ≥ +0,005 **y** en A1 no baja de −0,005.
""")

code("""
from pathlib import Path
import pandas as pd

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
FUSION = ROOT / "data" / "processed" / "ranker_gfi" / "fusion"
pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda v: f"{v:+.4f}")
resumen = pd.read_csv(FUSION / "summary.csv")
grupos = pd.read_parquet(FUSION / "groups.parquet")
CORTES = ["A2 (class 2)", "A1 (class 1)", "B2 (class 2)"]
""")

md("""
## 1. Los dos motores por separado

**Qué analizamos:** el acierto de cada motor por separado, cuántas veces coinciden en el primer candidato y cuántas
veces **al menos uno** de los dos pone primera a la correcta.

**Qué hallazgo buscamos:** para que una fusión sirva, los motores tienen que equivocarse en moléculas distintas. Si
"alguno de los dos acierta" es mucho mayor que "acierta la referencia", hay margen; si es casi igual, la fórmula no
sabe nada que el ranker no sepa ya.
""")

code("""
filas = []
for corte in CORTES:
    g = grupos[grupos["slice"] == corte]
    ref, form = g["truth_rank_reference"] == 1, g["truth_rank_formula"] == 1
    filas.append({"corte": corte, "grupos": len(g), "acierto referencia": g["reference"].mean(),
                  "acierto fórmula": g["formula_isdb"].mean(), "mismo primer candidato": g["same_top1"].mean(),
                  "correcta 1.ª: referencia": ref.mean(), "correcta 1.ª: fórmula": form.mean(),
                  "correcta 1.ª: alguno": (ref | form).mean(), "solo la fórmula": (form & ~ref).mean(),
                  "solo la referencia": (ref & ~form).mean()})
print(pd.DataFrame(filas).set_index("corte").T.to_string(float_format=lambda v: f"{v:.3f}"))
""")

md("""
**Qué hallazgo hemos encontrado:** la fórmula sola es claramente peor que la referencia en la Clase 2 (−0,091 en A2,
−0,057 en B2) e igual en la Clase 1 (−0,009). Los dos motores coinciden en el primer candidato en el 55–75 % de los
grupos. En la Clase 2, "alguno de los dos pone primera a la correcta" apenas supera a la referencia sola (54,1 %
frente a 51,7 % en A2; 42,6 % frente a 38,9 % en B2): la fórmula solo acierta ella sola en un 2–4 % de los grupos.
En la Clase 1 el margen es mayor (86,0 % frente a 77,7 %).

**Qué significa para el proyecto:** en la Clase 2, que es donde están los puntos, la fórmula casi no sabe nada que
el ranker no sepa ya. Es lo esperable: el ranker se entrenó con las mismas señales que la fórmula suma a mano. No son
dos motores independientes, son dos formas de combinar la misma información.
""")

md("""
## 2. La fusión frente a la referencia

**Qué analizamos:** la diferencia "fusión − referencia" para los tres pesos y para la variante sin compuerta de
librería, en los tres cortes.

**Qué hallazgo buscamos:** con a = 0,6, B2 ≥ +0,005 y A1 ≥ −0,005 (el listón). Y la forma: si al subir el peso de la
fórmula mejora o empeora.
""")

code("""
fus = resumen[resumen["slice"].isin(CORTES) & resumen["arm"].str.startswith("fuse")]
tabla = fus.pivot(index="arm", columns="slice", values="mean")[CORTES]
print("Fusión - referencia (media):")
print(tabla.to_string())
print("\\nCon intervalo de confianza al 95 %:")
print(fus.set_index(["slice", "arm"])[["mean", "ci_low", "ci_high", "n"]].to_string())
decide = fus[fus["arm"] == "fuse_0.6"].set_index("slice")["mean"]
b2, a1 = decide["B2 (class 2)"], decide["A1 (class 1)"]
print(f"\\nListón (a = 0,6): B2 {b2:+.4f} (>= +0.005: {'CUMPLE' if b2 >= 0.005 else 'NO CUMPLE'}); "
      f"A1 {a1:+.4f} (>= -0.005: {'CUMPLE' if a1 >= -0.005 else 'NO CUMPLE'})")
""")

md("""
**Qué hallazgo hemos encontrado:** con a = 0,6 la fusión da B2 −0,003 [−0,008, +0,002], A2 −0,003 [−0,008, +0,002]
y A1 −0,008 [−0,017, −0,001]. **No cumple ninguna de las dos condiciones.** La forma es monótona: cuanto más peso
tiene la fórmula, peor (a = 0,3: −0,001 / −0,001 / −0,005; a = 1,0: −0,011 / −0,013 / −0,013, en el orden B2 / A2 /
A1). Quitar la compuerta de librería no lo arregla.

**Qué significa para el proyecto:** la fusión de nuestros dos motores no entra en el paquete. No es que la idea
pública sea falsa: su ganancia viene de juntar motores de autores distintos, con candidatos y señales distintas. Para
obtenerla haría falta un segundo motor de verdad independiente, que no tenemos.
""")

md("""
## 3. Molécula a molécula (a = 0,6)

**Qué analizamos:** para cada molécula (media de sus sorteos), si la fusión acierta más, igual o menos que la
referencia.

**Qué hallazgo buscamos:** si el resultado medio esconde un grupo de moléculas donde la fusión ayuda de verdad.
""")

code("""
for corte in CORTES:
    m = grupos[grupos["slice"] == corte].groupby("molecule")[["reference", "fuse_0.6"]].mean()
    dif = m["fuse_0.6"] - m["reference"]
    print(f"{corte}: {len(m)} moléculas; la fusión gana en {(dif > 0.01).sum()} ({(dif > 0.01).mean():.0%}), "
          f"empata en {(dif.abs() <= 0.01).sum()} ({(dif.abs() <= 0.01).mean():.0%}), pierde en {(dif < -0.01).sum()} "
          f"({(dif < -0.01).mean():.0%}); ganancia media de las que suben {dif[dif > 0.01].mean():+.3f}, "
          f"pérdida media de las que bajan {dif[dif < -0.01].mean():+.3f}")
""")

md("""
**Qué hallazgo hemos encontrado:** la fusión no cambia el resultado en el 69–78 % de las moléculas. En la Clase 2 pierde en más moléculas de las que gana (A2: gana 18, pierde 36; B2: gana 52, pierde 79) con tamaños parecidos (≈ +0,07 frente a ≈ −0,06). En la Clase 1 gana y pierde en las mismas (29 y 28), pero cuando pierde, pierde el doble (−0,126 frente a +0,054).

**Qué significa para el proyecto:** no hay un grupo de moléculas donde la fusión ayude de forma clara; mover
candidatos según la fórmula cambia pocas listas y, cuando las cambia, pierde más a menudo de lo que gana.
""")

md("""
## 4. Qué significa para el proyecto

- **La fusión de la fórmula con el ranker no se adopta** (fase 2.1 del plan del 2026-10-12): no cumple el listón
  fijado antes de medir, y empeora de forma monótona con el peso.
- No cuenta como fallo de una línea nueva: es una comprobación barata, sin entrenar y sin envíos. Tampoco es
  evidencia contra la fusión pública, que junta motores independientes.
- **Lección:** el ranker ya contiene a la fórmula. Cualquier "segundo motor" construido con nuestras mismas señales
  dará lo mismo. Un segundo motor útil tendría que traer candidatos o evidencia que hoy no usamos.
- Aviso sobre la medida: es una combinación de señales ya existentes, el tipo de cambio para el que report A tiene
  peor historial; report B, que acierta el signo más a menudo, también sale negativo.
- El paquete de la fase 2 se queda, por ahora, con la higiene de la fase 0 (métrica y duplicados), que sola no
  justifica un envío. Lo que decide el siguiente paso son los dos envíos de diagnóstico de la fase 1.
""")

notebook = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
target = Path(__file__).resolve().parents[1] / "notebooks" / "22_rank_fusion.ipynb"
if target.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{target} exists; pass --force to overwrite it")
target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {target} ({len(CELLS)} cells)")
