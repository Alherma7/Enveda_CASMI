"""Writes notebooks/21_fpnet_simulated_training.ipynb (sheet docs/research/2026-10-05-fpnet-simulated-training-sheet.md,
arm T; the sheet calls it "notebook 14", a number taken since then). Read-only: it reads
data/processed/iceberg/simtrain/ written by `scripts/compare_fpnet_simtrain.py` and the two training histories.
Refuses to overwrite a notebook whose findings are already filled in."""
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
# 21 — FPNet entrenada con espectros simulados por ICEBERG (brazo T)

**FPNet** es nuestra red: mira un espectro y predice una "huella" de la molécula, que se compara con la de cada
candidato. Solo hay espectros reales de unas 275.000 moléculas. Este cuaderno mira si la red ordena mejor cuando,
además, estudia espectros **simulados** de los candidatos. No calcula nada pesado: lee las tablas que dejó
`scripts/compare_fpnet_simtrain.py`.

**Vocabulario mínimo:**

- **ICEBERG**: simulador moderno. A partir de la estructura de un candidato predice el espectro que daría en el
  aparato. Aquí no puntúa candidatos: solo fabrica material de estudio para la red.
- **Control**: la red R2 de siempre (semilla 1), entrenada solo con espectros reales.
- **Nueva**: la misma red, misma semilla y configuración, con 327.372 espectros simulados añadidos (12 % del total)
  de 54.562 estructuras: los candidatos de report A y B, **incluidas las moléculas correctas** (246 de report A y 434
  de report B), de las que la red solo ve espectros simulados, nunca los reales.
- **Brazo T ("como en el test")**: en el envío podríamos simular todo el pool de candidatos, y la respuesta de la
  Clase 2 está en el pool. Por eso enseñar a la red el espectro simulado de la correcta no es trampa: es lo que
  haríamos de verdad.
- **Report A**: 250 productos naturales de Enveda. **A1** = tratados como Clase 1 (tienen espectro de referencia),
  **A2** = como Clase 2 (no lo tienen). **Report B (B2)**: 500 moléculas poco estudiadas, como Clase 2.
- **Vistas / no vistas**: ICEBERG se entrenó con una colección pública (MassSpecGym). Si entrenó con el espectro real
  de una molécula, su simulación es casi una copia del real y la red juega con ventaja; en la Clase 2 del test eso no
  pasa. Lo que cuenta son las **no vistas**.
- **Acierto**: recíproco del puesto de la correcta (1 = primera, 0.5 = segunda, 0 = fuera de las 25), medido con la
  fórmula completa de la referencia local de la hoja (red + análogos + ISDB).
- **Diferencia**: nueva menos control sobre las mismas moléculas y los mismos sorteos. Intervalo de confianza al 95 %.

**En qué se apoya:** un artículo (auditoría de MassSpecGym, arXiv 2606.19624: una red parecida pasa de 9.6 % a 53.8 %
de aciertos a la primera con espectros de ICEBERG, pero no es una comparación controlada) y una medida propia en
contra (R2 con espectros de ISDB, notebook 10: +0.0004).

**Regla fijada antes de entrenar** (hoja): pasa si **B2 no vistas ≥ +0.02 con intervalo > 0** y **A1 ≥ −0.005**.
Report A no vistas (36) solo informa. Si no pasa, la hoja se cierra. No se ajusta nada después de ver el resultado.
Ruido entre dos entrenamientos iguales: ~0.01.
""")

code("""
from pathlib import Path
import pandas as pd

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
SIM = ROOT / "data" / "processed" / "iceberg" / "simtrain"
pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda v: f"{v:+.3f}")
resumen = pd.concat([pd.read_csv(SIM / f"summary_{c}.csv") for c in "AB"], ignore_index=True)
filas = pd.concat([pd.read_parquet(SIM / f"rows_{c}.parquet") for c in "AB"], ignore_index=True)
NOMBRES = {"all": "todas", "seen by the simulator": "vistas", "not seen": "no vistas"}
resumen["molecules"] = resumen["molecules"].map(NOMBRES)


def fila(corte, moleculas):
    return resumen[(resumen["cond"] == corte) & (resumen["molecules"] == moleculas)].iloc[0]
""")

md("""
## 1. El entrenamiento: ¿aprendió la red igual de bien?

**Qué analizamos:** la validación interna de las dos redes durante el entrenamiento (2.000 moléculas reales apartadas,
nunca consultadas con simulados). `window_mrr` es el acierto de la red sola entre candidatos parecidos; `hardneg_top1`
es la fracción en la que pone primera a la correcta frente a sus competidores más difíciles.

**Qué hallazgo buscamos:** que añadir simulados no estropee la red con espectros reales. Aquí no se espera mejora:
las moléculas de la validación interna no tienen sus candidatos simulados.
""")

code("""
hist = {n: pd.read_csv(ROOT / "models" / "fpnet" / d / "history.csv")
        for n, d in (("control", "m_ctr_aug_seed1"), ("nueva", "m_ctr_aug_icesim_seed1"))}
print(pd.DataFrame({n: h.iloc[-1][["step", "seconds", "val_bce", "window_mrr", "hardneg_top1"]] for n, h in hist.items()})
      .to_string(float_format=lambda v: f"{v:.4f}"))
ax = None
for n, h in hist.items():
    ax = h.plot(x="step", y="window_mrr", label=n, ax=ax, figsize=(7, 3.5), title="Validación interna durante el entrenamiento")
ax.set_xlabel("pasos de entrenamiento")
ax.set_ylabel("window_mrr");
""")

findings()

md("""
## 2. El resultado que decide

**Qué analizamos:** la diferencia nueva − control con la fórmula completa, en los dos cortes de la regla.

**Qué hallazgo buscamos:** B2 no vistas ≥ +0.02 con el intervalo entero por encima de 0, y A1 ≥ −0.005.
""")

code("""
COLUMNAS = ["n", "control", "new", "delta", "ci_low", "ci_high"]
b2, a1 = fila("B2", "no vistas"), fila("A1", "todas")
print(pd.DataFrame({"B2, no vistas": b2[COLUMNAS], "A1, todas": a1[COLUMNAS]}).T.to_string())
cumple_b = b2["delta"] >= 0.02 and b2["ci_low"] > 0
cumple_a = a1["delta"] >= -0.005
print(f"\\nB2 no vistas >= +0.02 con intervalo > 0: {b2['delta']:+.4f} [{b2['ci_low']:+.4f}, {b2['ci_high']:+.4f}] -> "
      f"{'CUMPLE' if cumple_b else 'NO CUMPLE'}")
print(f"A1 >= -0.005: {a1['delta']:+.4f} -> {'CUMPLE' if cumple_a else 'NO CUMPLE'}")
print("Premisa:", "PASA" if cumple_b and cumple_a else "NO PASA")
""")

findings()

md("""
## 3. Vistas frente a no vistas, en los tres cortes

**Qué analizamos:** la misma diferencia separando las moléculas con las que el simulador entrenó de las que no.

**Qué hallazgo buscamos:** si hay ganancia solo en las vistas, la red está aprovechando que el espectro simulado es
casi una copia del real, y eso no se repetirá en la Clase 2 del test.
""")

code("""
print(resumen.set_index(["cond", "molecules"])[COLUMNAS].to_string())
""")

findings()

md("""
## 4. ¿Aprende la red, o es la fórmula la que no lo aprovecha?

**Qué analizamos:** la red sola, sin el resto de la fórmula: en qué fracción de los casos pone primera a la correcta
entre los candidatos, con el control y con la nueva; y, caso a caso, cuántas veces la nueva acierta donde el control
no y al revés. No decide nada.

**Qué hallazgo buscamos:** distinguir "la red no aprende de los simulados" (la red sola no cambia) de "aprende pero la
fórmula lo diluye" (la red sola mejora y el acierto final no).
""")

code("""
dentro = filas[filas["truth_in_candidates"]].copy()
dentro["moleculas"] = dentro["seen"].map({True: "vistas", False: "no vistas"})
solo = dentro.groupby(["cond", "moleculas"]).agg(
    casos=("molecule", "size"), control_primera=("fp_top1_control", "mean"), nueva_primera=("fp_top1_new", "mean"),
    puesto_mediano_control=("fp_rank_control", "median"), puesto_mediano_nueva=("fp_rank_new", "median"))
solo["gana_la_nueva"] = dentro[(dentro["fp_top1_new"] == 1) & (dentro["fp_top1_control"] == 0)].groupby(["cond", "moleculas"]).size()
solo["gana_el_control"] = dentro[(dentro["fp_top1_new"] == 0) & (dentro["fp_top1_control"] == 1)].groupby(["cond", "moleculas"]).size()
print(solo.fillna(0).to_string(float_format=lambda v: f"{v:.3f}"))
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
out = Path(__file__).resolve().parent.parent / "notebooks" / "21_fpnet_simulated_training.ipynb"
if out.exists() and "_(pendiente de ejecución)_" not in out.read_text(encoding="utf-8"):
    raise SystemExit(f"{out} already has its findings filled in; not overwriting")
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {out}")
