"""Writes notebooks/23_glacier_premise.ipynb (sheet docs/research/2026-10-13-glacier-premise-sheet.md). Read-only: it
reads data/processed/glacier/ranker_posthoc/ written by `scripts/glacier_ranker_posthoc.py`. Refuses to overwrite a
notebook whose findings are already filled in."""
import json
from pathlib import Path

CELLS = []


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")})


def findings():
    md("**Qué hallazgo hemos encontrado:** _(pendiente de ejecución)_\n\n**Qué significa para el proyecto:** _(pendiente)_")


md("""
# 23 — GLACIER sobre la referencia: ¿reordena mejor los candidatos que ya tenemos?

La referencia (kernel v35, 0,359 en el LB) ordena los candidatos de cada molécula con el **ranker** y le suma
**ISDB** con peso 0,25. Los cuatro envíos de diagnóstico del 2026-10-12 dicen que la respuesta correcta está en
nuestra lista en unas 60–75 de las 130 moléculas del LB, pero solo en unas 39 es la primera. Este cuaderno mira si
un simulador moderno, **GLACIER**, sube a la correcta dentro de la lista. No calcula nada pesado: lee las tablas que
dejó `scripts/glacier_ranker_posthoc.py`.

**Vocabulario mínimo:**

- **Simulador de espectros**: programa que, a partir de la estructura de un candidato, predice el espectro que daría
  en el aparato. Si el espectro medido se parece al simulado, ese candidato sube.
- **ISDB**: simulador antiguo; solo un tercio de nuestros candidatos tiene espectro. Ya está en la referencia.
- **ICEBERG**: simulador moderno (2025), medido el 10-08 (notebook 17): pasó su regla por muy poco.
- **GLACIER**: sucesor de ICEBERG (2026), del mismo grupo. Permitido por el organizador. Sus pesos públicos solo
  conocen el modo positivo, así que solo se compara con los espectros medidos de tipo `[M+H]+`.
- **Ventana de 40**: el simulador solo reordena los 40 primeros candidatos de la referencia; el resto no se mueve.
  Es lo que se podría hacer en el envío real, donde no hay tiempo de simular todos.
- **Cómo se suma**: dentro de la ventana, orden = referencia + a · z(GLACIER). "z" pone la señal en la misma escala
  entre los candidatos de la ventana; un candidato sin espectro simulado recibe 0.
- **a**: el peso. **a = 0,5 es el que decide**; 0,25 y 1,0 se muestran solo para ver la forma.
- **Report A**: 250 productos naturales de Enveda medidos en el mismo tipo de aparato que el test. **A1** = tratados
  como Clase 1 (tienen espectro de referencia), **A2** = como Clase 2 (no lo tienen).
- **Report B (B2)**: 500 moléculas poco estudiadas de librerías públicas, tratadas como Clase 2.
- **Vistas / no vistas**: los simuladores se entrenaron con una colección pública de espectros (MassSpecGym). Con
  una molécula que vieron juegan con ventaja; en el test eso no pasa con la Clase 2. Cuentan las **no vistas**.
- **Acierto**: recíproco del puesto de la correcta (1 = primera, 0,5 = segunda, 0 = fuera de las 25).
- **Diferencia**: con el simulador menos la referencia, sobre las mismas moléculas. Intervalo de confianza al 95 %.

**En qué se apoya:** el artículo de GLACIER (mejor que ICEBERG ordenando candidatos; leído por resumen y con una
auditoría que rebaja esas cifras), notebooks públicos de la competición (+0,004 a +0,007 en dos líneas y un
resultado nulo: todo por debajo del ruido del LB) y medida propia (ICEBERG el 10-08; el reparto de la nota por
puestos del 10-12).

**Lectura fijada antes de medir** (hoja `docs/research/2026-10-13-glacier-premise-sheet.md`): decide la ventana de
40 con a = 0,5.

- **Pasa** si B2 no vistas ≥ +0,020, A1 ≥ −0,005 y ningún corte no visto de report A tiene todo el intervalo bajo 0.
- **Zona gris** si B2 no vistas queda entre 0 y +0,020 sin daño: no se construye solo y no cuenta como fallo.
- **Falla** (fallo 1 de 2) si B2 no vistas ≤ 0 o hay daño en report A.

Un +0,020 local son unos +0,007 en el LB (por debajo del ruido, 0,013): "pasa" significa "pieza de paquete", no
"mejora demostrada". **Predicción:** B2 no vistas entre +0,005 y +0,020; A1 entre −0,005 y +0,003; lo más probable,
zona gris.
""")

code("""
from pathlib import Path
import pandas as pd

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
POST = ROOT / "data" / "processed" / "glacier" / "ranker_posthoc"
pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda v: f"{v:+.3f}")
resumen = pd.read_csv(POST / "summary.csv")
grupos = pd.read_parquet(POST / "groups.parquet")
puestos = pd.read_csv(POST / "rank_split.csv")
CORTES = ["A2 (class 2)", "A1 (class 1)", "B2 (class 2)"]
COLUMNAS = ["mean", "ci_low", "ci_high", "n"]
DECIDE = "gl_w40_0.5"
HAY_GLACIER = DECIDE in grupos.columns
VISTAS = (("todas", ""), ("vistas", ", seen by the simulator"), ("no vistas", ", not seen by the simulator"))
if not HAY_GLACIER:
    print("AVISO: las tablas todavía no tienen los brazos de GLACIER (falta la simulación). Solo vale la sección 1.")


def fila(corte, brazo, menos="reference"):
    sel = resumen[(resumen["slice"] == corte) & (resumen["arm"] == brazo) & (resumen["minus"] == menos)]
    return sel.iloc[0][COLUMNAS]
""")

md("""
## 1. Dónde está la respuesta correcta: nuestras validaciones frente al LB

**Qué analizamos:** con la referencia, en qué puesto queda la correcta en cada cohorte local (sobre todas sus
moléculas) y cuánta nota aporta cada tramo. Al lado, el reparto real del LB que dieron los envíos recortados a 1, 2
y 4 candidatos.

**Qué hallazgo buscamos:** si nuestras validaciones se parecen al test en lo que un simulador puede arreglar (la
correcta en los puestos 2 a 40). Avisamos de antemano de una diferencia de construcción: en las cohortes locales
la correcta está casi siempre entre los candidatos; en el test falta en torno a la mitad de las veces.
""")

code("""
ref = puestos[puestos["arm"] == "reference"]
ORDEN = ["1", "2", "3-4", "5-25", "26+", "not among the candidates"]
NOMBRES = {"1": "1.º", "2": "2.º", "3-4": "3.º-4.º", "5-25": "5.º-25.º", "26+": "más allá del 25",
           "not among the candidates": "fuera de los candidatos"}
mol = ref.pivot(index="bucket", columns="slice", values="molecules").reindex(ORDEN)[CORTES]
nota = ref.pivot(index="bucket", columns="slice", values="mrr").reindex(ORDEN)[CORTES]
lb_nota = pd.Series({"1": 0.299, "2": 0.043, "3-4": 0.010, "5-25": 0.007, "26+": 0.0, "not among the candidates": 0.0})
lb_mol = pd.Series({"1": "30 %", "2": "~9 %", "3-4": "~3-4 %", "5-25": "4-15 %", "26+": "40-55 % (los dos",
                    "not among the candidates": "  tramos juntos)"})
print("Parte de las moléculas con la correcta en cada tramo:")
tabla = mol.rename(index=NOMBRES).map(lambda v: f"{v:.1%}")
tabla["LB (envíos de diagnóstico)"] = lb_mol.rename(index=NOMBRES)
print(tabla.to_string())
print("\\nNota (MRR@25) que aporta cada tramo:")
tabla = nota.rename(index=NOMBRES).map(lambda v: f"{v:.3f}")
tabla["LB"] = lb_nota.rename(index=NOMBRES).map(lambda v: f"{v:.3f}")
tabla.loc["total"] = [f"{nota[c].sum():.3f}" for c in CORTES] + ["0.359"]
print(tabla.to_string())
print("\\nDe las moléculas con la correcta entre las 25 primeras, cuántas la tienen la primera:")
dentro = mol.loc[["1", "2", "3-4", "5-25"]].sum()
print((mol.loc["1"] / dentro).map(lambda v: f"{v:.0%}").to_string(), "\\nLB                52-66 % (39 de 59-75)")
al_alcance = mol.loc[["2", "3-4", "5-25"]].sum()
print("\\nMoléculas que un simulador con ventana de 40 puede mejorar (correcta entre el 2.º y el 25.º):")
print(al_alcance.map(lambda v: f"{v:.1%}").to_string(), "\\nLB                15-27 % (20-35 de 130)")
""")

findings()

md("""
## 2. Comprobación y resultado que decide

**Qué analizamos:** primero, que las tablas son las de siempre: la referencia − ranker debe repetir lo que dio ISDB
(A2 +0,044, A1 +0,018), y el script ya exigió reproducir la cifra de ICEBERG del 10-08 antes de escribir nada.
Después, la diferencia "GLACIER (ventana 40, a = 0,5) − referencia" en los cortes que deciden.

**Qué hallazgo buscamos:** B2 no vistas ≥ +0,020 (pasa) o entre 0 y +0,020 (zona gris); A1 ≥ −0,005; cortes no
vistos de report A sin todo el intervalo bajo 0.
""")

code("""
print("Referencia (ranker + 0,25 ISDB) - ranker solo:")
print(pd.DataFrame({c: fila(c, "reference", "ranker") for c in CORTES}).T.to_string())
print("\\nCobertura por corte:")
print(grupos.groupby("slice").agg(con_espectro_MH=("has_mh", "mean"), candidatos_con_GLACIER=("candidates_gl", "mean"),
                                  candidatos_con_ICEBERG=("candidates_ice", "mean"),
                                  correcta_en_la_ventana=("rank_reference", lambda r: ((r > 0) & (r <= 40)).mean()))
      .to_string(float_format=lambda v: f"{v:.1%}"))
if HAY_GLACIER:
    b2 = fila("B2 (class 2), not seen by the simulator", DECIDE)
    a1 = fila("A1 (class 1)", DECIDE)
    a1n = fila("A1 (class 1), not seen by the simulator", DECIDE)
    a2n = fila("A2 (class 2), not seen by the simulator", DECIDE)
    print("\\nGLACIER (ventana 40, a = 0,5) - referencia:")
    print(pd.DataFrame({"B2, no vistas": b2, "A1, todas": a1, "A1, no vistas": a1n, "A2, no vistas": a2n}).T.to_string())
    dano = b2["mean"] <= 0 or a1["mean"] < -0.005 or a1n["ci_high"] < 0 or a2n["ci_high"] < 0
    lectura = "FALLA (fallo 1 de 2)" if dano else "PASA" if b2["mean"] >= 0.020 else "ZONA GRIS (no se construye solo)"
    print(f"\\nB2 no vistas {b2['mean']:+.4f} (pasa >= +0.020; daño <= 0)")
    print(f"A1 {a1['mean']:+.4f} (daño < -0.005)")
    print(f"No vistas de report A: A1 techo del intervalo {a1n['ci_high']:+.4f}, A2 {a2n['ci_high']:+.4f} (daño si < 0)")
    print("Lectura:", lectura)
    print(f"Traducción aproximada al LB (x 0,3 a 0,4): {0.3 * b2['mean']:+.3f} a {0.4 * b2['mean']:+.3f}; ruido del LB 0,013")
""")

findings()

md("""
## 3. Vistas frente a no vistas, y GLACIER frente a ICEBERG

**Qué analizamos:** la misma diferencia separando las moléculas con las que los simuladores entrenaron de las que
no, para GLACIER y para ICEBERG con el mismo protocolo (ventana de 40, a = 0,5, solo `[M+H]+`).

**Qué hallazgo buscamos:** cuánto de la ganancia es ventaja por haber visto el espectro real (no se repetirá en la
Clase 2 del test), y si GLACIER mejora a ICEBERG en las no vistas, como dice su artículo. En report A las no vistas
son solo 34–36: su intervalo será ancho.
""")

code("""
for nombre, brazo in (("GLACIER", DECIDE), ("ICEBERG", "ice_w40_0.5")):
    if brazo not in grupos.columns:
        continue
    filas = {(corte, etiqueta): fila(corte + sufijo, brazo) for corte in CORTES for etiqueta, sufijo in VISTAS}
    print(f"{nombre} (ventana 40, a = 0,5) - referencia:")
    print(pd.DataFrame(filas).T.to_string(), "\\n")
if HAY_GLACIER:
    print("GLACIER - ICEBERG, mismas moléculas (positivo = GLACIER mejor):")
    for corte in CORTES:
        g = grupos[grupos["slice"] == corte]
        for etiqueta, mascara in (("todas", g["seen"] | ~g["seen"]), ("no vistas", ~g["seen"])):
            m = g[mascara].groupby("molecule")[[DECIDE, "ice_w40_0.5"]].mean()
            dif = m[DECIDE] - m["ice_w40_0.5"]
            print(f"  {corte}, {etiqueta}: {dif.mean():+.4f} (n = {len(m)}, error típico {dif.std() / len(m) ** 0.5:.4f})")
""")

findings()

md("""
## 4. Forma: pesos, ventana, los dos simuladores, y qué moléculas se mueven (no deciden)

**Qué analizamos:** la diferencia frente a la referencia con a = 0,25, 0,5 y 1,0; sin ventana (`gl_all_0.5`); y con
los dos simuladores a la vez (`both_w40_0.5`). Y, molécula a molécula, cuántas suben y cuántas bajan, y en concreto
cuántas pasan del segundo puesto al primero y al revés, que es donde los envíos de diagnóstico dicen que están los
puntos.

**Qué hallazgo buscamos:** si el resultado depende mucho del peso (mala señal: habría que afinarlo contra el LB) y
si lo que gana son segundos puestos que pasan a primeros. Ninguna variante se elige aquí.
""")

code("""
if HAY_GLACIER:
    brazos = ["gl_w40_0.25", "gl_w40_0.5", "gl_w40_1.0", "gl_all_0.5", "both_w40_0.5", "ice_w40_0.5"]
    cortes = ["A1 (class 1)", "A1 (class 1), not seen by the simulator", "A2 (class 2), not seen by the simulator",
              "B2 (class 2), not seen by the simulator", "B2 (class 2)"]
    print(pd.DataFrame({c: {b: fila(c, b)["mean"] for b in brazos} for c in cortes}).T.to_string())
    print()
    for corte in CORTES:
        g = grupos[(grupos["slice"] == corte) & ~grupos["seen"]]
        m = g.groupby("molecule")[["reference", DECIDE]].mean()
        dif = m[DECIDE] - m["reference"]
        sube, baja = dif > 0.01, dif < -0.01
        a_primera = ((g["rank_reference"] == 2) & (g["rank_glacier"] == 1)).mean()
        de_primera = ((g["rank_reference"] == 1) & (g["rank_glacier"] > 1)).mean()
        print(f"{corte}, no vistas: {len(m)} moléculas; sube {sube.sum()} ({sube.mean():.0%}), igual "
              f"{(~sube & ~baja).sum()} ({(~sube & ~baja).mean():.0%}), baja {baja.sum()} ({baja.mean():.0%}); "
              f"de 2.º a 1.º {a_primera:.1%} de los casos, de 1.º a peor {de_primera:.1%}")
""")

findings()

md("""
## 5. Qué significa para el proyecto

_(pendiente de ejecución)_
""")

notebook = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for cell in notebook["cells"]:
    cell["source"] = cell["source"].splitlines(keepends=True)
out = Path(__file__).resolve().parent.parent / "notebooks" / "23_glacier_premise.ipynb"
if out.exists() and "_(pendiente de ejecución)_" not in out.read_text(encoding="utf-8"):
    raise SystemExit(f"{out} already has its findings filled in; not overwriting")
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {out}")
