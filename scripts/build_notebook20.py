"""Writes notebooks/20_pubchem_join_anchored.ipynb (sheet docs/research/2026-10-08-pubchem-join-premise-sheet.md,
section "Diagnóstico posterior"). Read-only: it reads data/processed/pubchem_join/anchored/ written by
`scripts/pubchem_join_anchored.py`."""
import json
from pathlib import Path

CELLS = []


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")})


md("""
# 20 — Por qué costaba tanto competir con PubChem, y qué queda si se arregla

El cuaderno 19 midió que dejar competir a 50 estructuras de PubChem hunde el acierto cuando la correcta ya estaba en
nuestra lista (−0,15 a −0,19) y la premisa no pasó. Este cuaderno busca **por qué**. Es un análisis **exploratorio,
hecho después de ver aquel resultado**: lo que salga aquí es una hipótesis para una hoja nueva, no una decisión.

**Vocabulario mínimo:**

- **Variables relativas:** muchas de las señales que usa el ranker no describen al candidato solo, sino su posición
  dentro de su lista: "es el 3.º que más gusta a la red de huellas", "está a tanto del mejor", "la lista tiene N
  candidatos". Si la lista cambia, cambian aunque el candidato sea el mismo.
- **Lista conjunta** (`joint`): lo que midió el cuaderno 19. Al añadir las 50 de PubChem se recalculan las variables
  relativas de **todos**, también las de los candidatos del pool.
- **Anclado** (`anchored`): los candidatos del pool conservan la puntuación que tienen hoy (lista sin PubChem); solo
  las de PubChem reciben su puntuación de la lista conjunta. Es realizable en el kernel.
- **k:** cuántas estructuras de PubChem compiten (las k que más gustan a la red de huellas).
- **Rebaja** (`discount`): una cantidad fija que se resta a toda estructura de PubChem en el orden final (en
  unidades de desviación típica de la lista). Con rebaja 0 compiten de igual a igual.
- **Neto menos puestos fijos:** lo mismo que en el cuaderno 19 (17 % Clase 1, 40 % Clase 2 dentro del pool, f fuera
  del pool y dentro de PubChem), comparado con lo que hace hoy el kernel.

**En qué se apoya:** solo medidas propias (las tablas del cuaderno 19). Ningún artículo ni notebook público.
""")

code("""
from pathlib import Path
import pandas as pd

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
AN = ROOT / "data" / "processed" / "pubchem_join" / "anchored"
pd.set_option("display.width", 220)
anatomia = pd.read_csv(AN / "anatomy.csv", index_col=0)
rejilla = pd.read_csv(AN / "grid.csv")
""")

md("""
## 1. Qué le pasa a la correcta cuando entran las 50 de PubChem

**Qué analizamos:** la puntuación del ranker y el puesto según la red de huellas de la molécula correcta, en la
lista de hoy y en la lista conjunta; y cuántos candidatos quedan por delante de ella, separando los del pool y los
de PubChem.

**Qué hallazgo buscamos:** si la correcta pierde porque las de PubChem son mejores candidatas, o porque su propia
puntuación cae al cambiar la lista.
""")

code("""
nombres = {"truth_score_pool_list": "puntuación de la correcta, lista de hoy",
           "truth_score_joined_list": "puntuación de la correcta, lista conjunta",
           "truth_fp_rank_pool_list": "puesto de la correcta según la red de huellas, lista de hoy",
           "truth_fp_rank_joined_list": "puesto de la correcta según la red de huellas, lista conjunta",
           "best_extra_score": "puntuación de la mejor de PubChem",
           "pool_above_reference": "candidatos del pool por delante, lista de hoy",
           "pool_above_joint": "candidatos del pool por delante, lista conjunta",
           "extras_above_joint": "de PubChem por delante, lista conjunta",
           "extras_above_anchored": "de PubChem por delante, anclado",
           "share_groups_extra_above_joint": "grupos con alguna de PubChem por delante, lista conjunta",
           "share_groups_extra_above_anchored": "grupos con alguna de PubChem por delante, anclado"}
print(anatomia.loc[list(nombres)].rename(index=nombres).round(2).to_string())
""")

md("""
**Qué hallazgo hemos encontrado:** al entrar las 50 de PubChem, la correcta pasa de ser de media la 8.ª que más gusta
a la red de huellas a ser la 32.ª (en report B, de la 15.ª a la 37.ª), porque las 50 se eligieron precisamente por
gustarle a esa red. Su puntuación del ranker cae de 0,86 a −0,41 en la Clase 2 de report A y de −0,07 a −0,85 en
report B, sin que la molécula ni su espectro hayan cambiado. La mejor de PubChem puntúa alrededor de 0: por debajo de
la correcta de hoy, por encima de la correcta hundida. Con la lista conjunta quedan 8 de PubChem por delante de la
correcta (report A) y 14 (report B); anclando, 2,6 y 6,5.

**Qué significa para el proyecto:** la mayor parte del coste del cuaderno 19 no era "PubChem gana a la correcta",
sino un efecto lateral de cómo se calculan las variables relativas. Es un fallo del diseño que medimos, y tiene
arreglo: no recalcular las variables de los candidatos del pool.
""")

md("""
## 2. Coste y beneficio con las dos formas de puntuar

**Qué analizamos:** con las 50 compitiendo, el cambio de acierto frente a la referencia sin PubChem (coste, Clase 1 y
Clase 2), el acierto de una correcta que solo está en PubChem (beneficio), el neto frente a los puestos fijos con
f = 10 % y el punto de equilibrio, para la lista conjunta y para el anclado, con rebaja 0, 0,5 y 1.

**Qué hallazgo buscamos:** cuánto baja el coste al anclar y cuánto beneficio se conserva.
""")

code("""
cols = {"cohort": "cohorte", "mode": "forma", "discount": "rebaja", "class1_vs_reference": "Clase 1", "class2_vs_reference": "Clase 2",
        "benefit": "beneficio", "benefit_slots": "beneficio puestos fijos", "net_minus_slots_f10": "neto - puestos fijos (f=10%)",
        "ci_low_f10": "ci_low", "ci_high_f10": "ci_high", "break_even_f": "equilibrio f"}
for condicion in ["always", "lib < 0.7"]:
    parte = rejilla[(rejilla["k"] == 50) & rejilla["discount"].isin([0.0, 0.5, 1.0]) & (rejilla["condition"] == condicion)]
    print("Compite siempre" if condicion == "always" else "Compite solo si la mejor coincidencia de librería < 0.7 (si no, puestos fijos)")
    print(parte[list(cols)].rename(columns=cols).round(4).to_string(index=False), "\\n")
""")

md("""
**Qué hallazgo hemos encontrado:** con las 50 compitiendo de igual a igual, anclar reduce el coste en la Clase 2 de
−0,183 a −0,023 en report A y de −0,186 a −0,057 en report B, y el beneficio apenas baja (0,27 y 0,26 frente a 0,32
y 0,28). El punto de equilibrio pasa del 27–35 % al 4 % (report A) y 11 % (report B). El diseño más parecido al de
la hoja (anclado, condición de librería 0,7, sin rebaja) da frente a los puestos fijos +0,011 [+0,005, +0,017] en
report A y −0,001 [−0,007, +0,003] en report B, con la Clase 1 en −0,007: **tampoco pasa la regla de la hoja**, por
report B y por la Clase 1. Con una rebaja de 0,5: +0,010 [+0,005, +0,015] en report A, +0,010 [+0,006, +0,013] en
report B, Clase 1 −0,003.

**Qué significa para el proyecto:** arreglado el efecto lateral, competir deja de ser una mala idea y pasa a ser una
mejora pequeña. Pero la rebaja se ha elegido mirando estos mismos datos, así que ese +0,010 es optimista.
""")

md("""
## 3. ¿Es un punto suelto o una zona entera?

**Qué analizamos:** el neto frente a los puestos fijos (f = 10 %, anclado, con la condición de librería 0,7) para
cada número de competidores k y cada rebaja, el extremo inferior de su intervalo, la Clase 1 y el punto de equilibrio.

**Qué hallazgo buscamos:** si la mejora aparece en una zona ancha de la rejilla y en las dos cohortes (creíble) o
solo en una casilla (casualidad de haber mirado 56).
""")

code("""
ancla = rejilla[(rejilla["mode"] == "anchored") & (rejilla["condition"] == "lib < 0.7")]
tabla = lambda cohorte, columna: ancla[ancla["cohort"] == cohorte].pivot(index="k", columns="discount", values=columna)
for cohorte in ["report A", "report B"]:
    print(f"{cohorte}: neto menos puestos fijos, f = 10 % (filas k, columnas rebaja)")
    print(tabla(cohorte, "net_minus_slots_f10").round(4).to_string(), "\\n")
    print(f"{cohorte}: extremo inferior del intervalo")
    print(tabla(cohorte, "ci_low_f10").round(4).to_string(), "\\n")
    print(f"{cohorte}: punto de equilibrio f")
    print(tabla(cohorte, "break_even_f").round(3).to_string(), "\\n")
print("Clase 1 de report A frente a la referencia (límite de la hoja: -0.005)")
print(tabla("report A", "class1_vs_reference").round(4).to_string(), "\\n")
print("Con f = 5 %:")
for cohorte in ["report A", "report B"]:
    print(cohorte); print(tabla(cohorte, "net_minus_slots_f5").round(4).to_string(), "\\n")
""")

md("""
**Qué hallazgo hemos encontrado:** es una zona, no un punto. Con 10 o más competidores y una rebaja entre 0,5 y 1,5,
el neto frente a los puestos fijos queda entre +0,005 y +0,011 en las dos cohortes, con el extremo inferior del
intervalo por encima de 0 en todas esas casillas; la Clase 1 baja como mucho 0,003 y el punto de equilibrio está por
debajo del 4 %. Sin rebaja, report B queda en 0 o algo negativo. Con f = 5 % la mejora se queda en +0,002 a +0,007.

**Qué significa para el proyecto:** la forma del resultado es creíble (zona ancha, dos cohortes, mismo signo), pero
el tamaño es pequeño: como mucho +0,01 si un 10 % del test está fuera del pool y dentro de PubChem, y menos si el
beneficio simulado está exagerado, como avisa el foro. Es del mismo orden que el ruido de un envío (0,013).
""")

md("""
## 4. Qué significa para el proyecto

- **La premisa de la hoja sigue sin pasar.** Lo que cambia es el motivo: el diseño medido tenía un efecto lateral
  (recalcular las variables relativas de los candidatos del pool) que explica casi todo el coste.
- **Hipótesis nueva, sin decidir:** "competir anclado, con rebaja". En local da entre +0,005 y +0,011 frente a los
  puestos fijos con f = 10 %, en report A y en report B. Está elegida después de mirar los datos; para adoptarla
  haría falta una hoja nueva con su regla y, sobre todo, el LB, que es quien puede decir cuánto vale f.
- **Lección que sirve para más cosas:** el ranker es frágil a cambios en la composición de la lista. Cualquier
  idea que añada candidatos (más pool, PubChemLite, generar moléculas) pagará ese mismo coste lateral si no se
  anclan las variables. Parte del coste medido al ampliar el pool en el pasado puede tener este origen.
- **Qué no se ha medido:** un ranker entrenado con señuelos de PubChem (podría aprender la rebaja por sí mismo), y
  el coste real de calcular en el kernel las variables de 50 candidatos más por espectro.
""")

notebook = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for cell in notebook["cells"]:
    cell["source"] = cell["source"].splitlines(keepends=True)
out = Path(__file__).resolve().parent.parent / "notebooks" / "20_pubchem_join_anchored.ipynb"
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {out}")
