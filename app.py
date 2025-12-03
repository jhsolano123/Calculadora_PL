# app.py
# Calculadora didáctica de Programación Lineal (PL)
# Stack: Streamlit (UI) + PuLP (solver) + Matplotlib (gráfico 2D)

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from typing import List, Tuple, Dict, Optional
from pulp import (
    LpProblem, LpVariable, LpMaximize, LpMinimize, LpStatus, value, LpContinuous,
)
from pulp import PULP_CBC_CMD

# Intentar importar GLPK (para precios sombra, si está instalado en el sistema)
try:
    from pulp import GLPK_CMD
    HAS_GLPK = True
except Exception:
    HAS_GLPK = False


# ----------------------------- Utilidades PL ----------------------------- #

def build_and_solve_lp(
    c: List[float],
    sense: str,
    A: List[List[float]],
    signs: List[str],
    b: List[float],
    nonneg: bool = True,
    solver_preference: str = "auto",
):
    """
    Construye y resuelve un PL general:
        max/min c^T x
        s.a. A_i x (<=,=,>=) b_i
        x >= 0 (opcional)

    Retorna: dict con estado, Z*, solución, duales (si disponibles), slack, solver usado.
    """
    n = len(c)
    prob = LpProblem("LP_Model", LpMaximize if sense == "Maximizar" else LpMinimize)

    # Variables
    lowBound = 0 if nonneg else None
    x = [LpVariable(f"x{i+1}", lowBound=lowBound, cat=LpContinuous) for i in range(n)]

    # Objetivo
    prob += sum(c[i] * x[i] for i in range(n)), "Z"

    # Restricciones
    for i, row in enumerate(A):
        lhs = sum(row[j] * x[j] for j in range(n))
        sgn = signs[i]
        rhs = b[i]
        if sgn == "<=":
            prob += lhs <= rhs, f"c{i+1}"
        elif sgn == "=":
            prob += lhs == rhs, f"c{i+1}"
        elif sgn == ">=":
            prob += lhs >= rhs, f"c{i+1}"
        else:
            raise ValueError("Signo de restricción inválido")

        # Selección de solver: usamos siempre CBC para evitar depender de GLPK
    solver_used = "CBC"
    solver = PULP_CBC_CMD(msg=False)

    prob.solve(solver)


    prob.solve(solver)

    status = LpStatus[prob.status]
    z_star = value(prob.objective) if prob.status != 0 else None
    x_star = [value(v) for v in x] if prob.status != 0 else None

    # Intento de extraer precios sombra y holguras (si el solver lo permite)
    duals = None
    slacks = None
    try:
        cons = list(prob.constraints.values())
        duals = [c.pi for c in cons]
        slacks = [c.slack for c in cons]
    except Exception:
        pass

    return {
        "status": status,
        "solver": solver_used,
        "Z_star": z_star,
        "x_star": x_star,
        "duals": duals,
        "slacks": slacks,
    }


# ----------------------- Método gráfico (N <= 2) ------------------------ #

def halfplane_feasible_points_2d(
    A: List[List[float]], signs: List[str], b: List[float], include_nonneg: bool = True
) -> List[Tuple[float, float]]:
    """
    Calcula vértices factibles de la intersección de semiplanos en 2D.
    Incluye x>=0, y>=0 si include_nonneg=True
    Devuelve lista de puntos (x,y) factibles.
    """
    A2 = [row[:] for row in A]
    signs2 = signs[:]
    b2 = b[:]

    if include_nonneg:
        # x >= 0  =>  -x <= 0
        # y >= 0  =>  -y <= 0
        A2 += [[-1, 0], [0, -1]]
        signs2 += ["<=", "<="]
        b2 += [0, 0]

    # Reescribimos todas como <= para chequear factibilidad
    A_std: List[List[float]] = []
    b_std: List[float] = []
    for i, sgn in enumerate(signs2):
        a1, a2 = A2[i]
        if sgn == "<=":
            A_std.append([a1, a2]); b_std.append(b2[i])
        elif sgn == "=":
            # Igualdad equivale a (<=) y (>=)
            A_std.append([a1, a2]); b_std.append(b2[i])
            A_std.append([-a1, -a2]); b_std.append(-b2[i])
        elif sgn == ">=":
            A_std.append([-a1, -a2]); b_std.append(-b2[i])

    # Candidatos: intersecciones de pares de rectas
    candidates: List[Tuple[float, float]] = []
    L = len(A_std)
    for i in range(L):
        for j in range(i + 1, L):
            a1, b1 = A_std[i]
            c1 = b_std[i]
            a2, b2_ = A_std[j]
            c2 = b_std[j]
            M = np.array([[a1, b1], [a2, b2_]], dtype=float)
            if abs(np.linalg.det(M)) < 1e-12:
                continue
            rhs = np.array([c1, c2], dtype=float)
            x, y = np.linalg.solve(M, rhs)
            candidates.append((x, y))

    # Agregamos origen
    candidates.append((0.0, 0.0))

    # Filtrar factibles
    feas: List[Tuple[float, float]] = []
    for (x, y) in candidates:
        if np.isnan(x) or np.isnan(y):
            continue
        ok = True
        for (a1, a2), c in zip(A_std, b_std):
            if a1 * x + a2 * y - c > 1e-9:
                ok = False
                break
        if ok:
            feas.append((max(0.0, x), max(0.0, y)))

    # Deduplicar
    uniqued: List[Tuple[float, float]] = []
    seen = set()
    for p in feas:
        key = (round(p[0], 8), round(p[1], 8))
        if key not in seen:
            seen.add(key)
            uniqued.append(p)
    return uniqued


def solve_graphical_2d(
    c: List[float], sense: str, A: List[List[float]], signs: List[str], b: List[float]
):
    """
    Resuelve por enumeración de vértices factibles y evalúa Z en cada uno.
    Retorna mejor punto, Z*, y lista de vértices factibles.
    """
    feas = halfplane_feasible_points_2d(A, signs, b, include_nonneg=True)
    if not feas:
        return {"feasible_vertices": [], "best": None, "Z_star": None}

    best_point: Optional[Tuple[float, float]] = None
    best_Z: Optional[float] = None

    for (x, y) in feas:
        Z = c[0] * x + c[1] * y
        if best_Z is None:
            best_Z = Z
            best_point = (x, y)
        else:
            if sense == "Maximizar" and Z > best_Z + 1e-9:
                best_Z = Z
                best_point = (x, y)
            if sense == "Minimizar" and Z < best_Z - 1e-9:
                best_Z = Z
                best_point = (x, y)

    return {"feasible_vertices": feas, "best": best_point, "Z_star": best_Z}


def plot_graphical_2d(
    c: List[float], sense: str, A: List[List[float]], signs: List[str], b: List[float], result: dict
):
    """
    Crea un gráfico 2D con:
      - Rectas de restricción
      - Región factible sombreada (aproximación por polígono)
      - Óptimo y recta objetivo por el óptimo
    """
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")

    # Rango de ejes
    intercept_x, intercept_y = [0], [0]
    for (a1, a2), sgn, rhs in zip(A, signs, b):
        if abs(a1) > 1e-12:
            intercept_x.append(rhs / a1)
        if abs(a2) > 1e-12:
            intercept_y.append(rhs / a2)

    for (x, y) in result.get("feasible_vertices", []):
        intercept_x.append(x)
        intercept_y.append(y)

    xmax = max(1.0, max(intercept_x) if intercept_x else 1.0)
    ymax = max(1.0, max(intercept_y) if intercept_y else 1.0)
    xmax *= 1.15
    ymax *= 1.15

    X = np.linspace(0, xmax, 400)
    # Dibujar rectas
    for (a1, a2), sgn, rhs in zip(A, signs, b):
        if abs(a2) > 1e-12:
            Y = (rhs - a1 * X) / a2
            ax.plot(X, Y, linewidth=1.2, label=f"{a1}x1 + {a2}x2 {sgn} {rhs}")
        else:
            if abs(a1) > 1e-12:
                xline = rhs / a1
                ax.axvline(x=xline, linewidth=1.2, label=f"{a1}x1 + {a2}x2 {sgn} {rhs}")

    # Región factible
    feas = result.get("feasible_vertices", [])
    if len(feas) >= 3:
        pts = np.array(feas)
        cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
        angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
        order = np.argsort(angles)
        poly = pts[order]
        ax.fill(poly[:, 0], poly[:, 1], alpha=0.15)

    # Punto óptimo
    best = result.get("best")
    if best:
        ax.scatter([best[0]], [best[1]], marker="x", s=120)
        ax.annotate(
            f"Óptimo ({best[0]:.2f}, {best[1]:.2f})\nZ*={result['Z_star']:.2f}",
            xy=(best[0], best[1]),
            xytext=(8, 10),
            textcoords="offset points",
        )
        # Recta objetivo
        c1, c2 = c
        Zs = result["Z_star"]
        if abs(c2) > 1e-12:
            YZ = (Zs - c1 * X) / c2
            ax.plot(X, YZ, linestyle="--", linewidth=1.1)
        else:
            if abs(c1) > 1e-12:
                ax.axvline(x=Zs / c1, linestyle="--", linewidth=1.1)

    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.grid(True, linestyle="--", linewidth=0.5)
    ax.legend(loc="best", fontsize=8)
    ax.set_title("Método gráfico (N ≤ 2)")
    return fig


# ----------------------------- Interfaz UI ------------------------------ #

st.set_page_config(page_title="PL Didáctica (IO)", layout="wide")
st.title("Calculadora de Programación Lineal (IO)")

with st.sidebar:
    st.header("Definición del Modelo")
    N = st.number_input("Número de variables (N)", min_value=1, max_value=13, value=2, step=1)
    M = st.number_input("Número de restricciones (M)", min_value=1, max_value=15, value=2, step=1)
    sense = st.selectbox("Tipo de función objetivo", ["Maximizar", "Minimizar"])
    nonneg = st.checkbox("Imponer x ≥ 0", value=True)
    solver_pref = st.selectbox("Preferencia de solver", ["auto", "glpk", "cbc"], index=0)

st.markdown("### 1) Función objetivo")
obj_df = pd.DataFrame({
    "variable": [f"x{i+1}" for i in range(N)],
    "coeficiente": [0.0] * N
})
obj_edit = st.data_editor(obj_df, num_rows="fixed", use_container_width=True)
c = [float(v) for v in obj_edit["coeficiente"].tolist()]

st.markdown("### 2) Restricciones")
if "cons_df" not in st.session_state or st.session_state.cons_df is None or st.session_state.cons_df.shape[0] != M:
    cons_df = pd.DataFrame(
        np.zeros((M, N)),
        columns=[f"a{i+1}" for i in range(N)]
    )
    cons_df["signo"] = "<="
    cons_df["rhs"] = 0.0
    st.session_state.cons_df = cons_df

cons_edit = st.data_editor(
    st.session_state.cons_df,
    use_container_width=True,
    column_config={
        "signo": st.column_config.SelectboxColumn(options=["<=", "=", ">="])
    }
)
st.session_state.cons_df = cons_edit

A = cons_edit[[f"a{i+1}" for i in range(N)]].astype(float).values.tolist()
signs = cons_edit["signo"].tolist()
b = cons_edit["rhs"].astype(float).tolist()

st.divider()

st.subheader("3) Selección automática del método")
if N <= 2:
    st.success("N ≤ 2 → Método gráfico habilitado.")
else:
    st.info("N > 2 → Método gráfico no aplica. Se usará método de las Dos Fases (Simplex) con PuLP.")

tab1, tab2 = st.tabs(["Resolver", "Visualización (si N ≤ 2)"])

with tab1:
    st.markdown("#### Resolver modelo")
    if st.button("Ejecutar"):
        # Método gráfico si N <= 2 (como apoyo didáctico)
        if N <= 2:
            if N == 1:
                c2 = c + [0.0] if len(c) == 1 else c[:2]
                A2, signs2, b2 = [], [], []
                for i in range(M):
                    row = A[i] + [0.0] if len(A[i]) == 1 else A[i][:2]
                    A2.append(row)
                    signs2.append(signs[i])
                    b2.append(b[i])
                res_g = solve_graphical_2d(c2[:2], sense, A2, signs2, b2)
            else:
                res_g = solve_graphical_2d(c[:2], sense, A, signs, b)

            if not res_g["feasible_vertices"]:
                st.error("No se encontró región factible (revisa signos y RHS).")
            else:
                st.success(f"Z* (gráfico) = {res_g['Z_star']:.4f}, punto óptimo = {res_g['best']}")
                st.write("Vértices factibles:", res_g["feasible_vertices"])

        # Método general (PuLP / Simplex)
        res = build_and_solve_lp(
            c=c, sense=sense, A=A, signs=signs, b=b,
            nonneg=nonneg,
            solver_preference=solver_pref
        )
        st.markdown("**Resultado (PuLP / Dos Fases-Simplex):**")
        st.write(f"Solver: {res['solver']}")
        st.write(f"Estado: {res['status']}")
        st.write(f"Z* (óptimo): {res['Z_star']}")
        if res["x_star"] is not None:
            st.write({f"x{i+1}": v for i, v in enumerate(res['x_star'])})

        if res["duals"] is not None and res["slacks"] is not None:
            st.markdown("**Precios Sombra (duales) y Holguras:**")
            duals_df = pd.DataFrame({
                "Restricción": [f"c{i+1}" for i in range(M)],
                "Precio Sombra": res["duals"][:M],
                "Holgura": res["slacks"][:M],
            })
            st.dataframe(duals_df, use_container_width=True)
        else:
            st.info("El solver actual no expone precios sombra. Instala GLPK y selecciona 'glpk' si quieres duales (modelos LP puros).")

with tab2:
    if N <= 2:
        st.markdown("#### Visualización 2D (método gráfico)")
        if st.button("Graficar región factible"):
            if N == 1:
                c2 = c + [0.0] if len(c) == 1 else c[:2]
                A2, signs2, b2 = [], [], []
                for i in range(M):
                    row = A[i] + [0.0] if len(A[i]) == 1 else A[i][:2]
                    A2.append(row)
                    signs2.append(signs[i])
                    b2.append(b[i])
                rg = solve_graphical_2d(c2[:2], sense, A2, signs2, b2)
                fig = plot_graphical_2d(c2[:2], sense, A2, signs2, b2, rg)
            else:
                rg = solve_graphical_2d(c[:2], sense, A, signs, b)
                fig = plot_graphical_2d(c[:2], sense, A, signs, b, rg)
            st.pyplot(fig)
    else:
        st.warning("Visualización gráfica solo disponible para N ≤ 2.")

st.divider()
with st.expander("Instrucciones rápidas"):
    st.markdown("""
1. Define N (variables) y M (restricciones) en el sidebar.
2. Llena la función objetivo (coeficientes).
3. Llena la matriz de restricciones: coeficientes, signo, RHS.
4. Pulsa **Ejecutar**:
   - Si N ≤ 2: se ejecuta método gráfico + PuLP.
   - Si N > 2: se ejecuta PuLP (equivalente a dos fases/simplex).
5. En la pestaña de Visualización puedes ver la región factible cuando N ≤ 2.
""")
