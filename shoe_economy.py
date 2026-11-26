"""
shoe_economy.py — Confronto economia di corsa tra scarpe (export Cosmed Q-NRG, epoche 30 s).

Flusso:
  1. Controllo prove: grafico dell'intero test + tabella delle prove rilevate,
     con correzione della scarpa ed esclusione di singole prove.
  2. Taglio iniziale: si scartano i primi N passi da 30 s di ogni prova.
  3. Valori di steady state per prova (media dei passi tenuti) + download CSV.

Uso standalone:   streamlit run shoe_economy.py
Uso nell'app:     from shoe_economy import render as render_shoe_economy
"""

import csv
import hashlib
import io
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

STEP_S = 30
TIME_RE = re.compile(r"^\d{1,2}:\d{2}:\d{2}$")
TEXT_COLS = {"Time", "Shoe", "Phase", "Marker", "Info"}
SHOE_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]

VAR_LABELS = {
    "VO2Kg": "VO2 (mL/kg/min)",
    "VO2": "VO2 (mL/min)",
    "VCO2": "VCO2 (mL/min)",
    "RQ": "RQ",
    "Ve": "VE (L/min)",
    "HR": "FC (bpm)",
    "Rf": "Frequenza respiratoria (1/min)",
    "Vt": "Volume corrente (mL)",
    "EEm": "Spesa energetica (kcal/min)",
}


# ---------------------------------------------------------------- parsing
def _decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def _to_seconds(t: str) -> int:
    h, m, s = (int(x) for x in t.split(":"))
    return h * 3600 + m * 60 + s


@st.cache_data(show_spinner=False)
def parse_cosmed(raw: bytes, filename: str) -> dict:
    rows = list(csv.reader(io.StringIO(_decode(raw)), delimiter=";"))
    head = [c.strip() for c in rows[0]]
    t_idx = head.index("Time")

    cols = head[t_idx:]
    while cols and cols[-1] == "":
        cols.pop()
    n = len(cols)
    units = [u.strip() for u in (rows[1][t_idx:t_idx + n] + [""] * n)[:n]]

    # Metadati: coppie chiave/valore nelle colonne 0-1, 3-4, 6-7 fino a "Summary"
    meta = {}
    for r in rows:
        if r and r[0].strip() == "Summary":
            break
        for k in (0, 3, 6):
            if len(r) > k + 1 and r[k].strip() and r[k + 1].strip():
                meta.setdefault(r[k].strip(), r[k + 1].strip())

    data = []
    for r in rows[2:]:
        if len(r) > t_idx and TIME_RE.match(r[t_idx].strip()):
            vals = [c.strip() for c in r[t_idx:t_idx + n]]  # taglia colonne spurie oltre "Info"
            data.append(vals + [""] * (n - len(vals)))

    df = pd.DataFrame(data, columns=cols)
    for c in df.columns:
        if c not in TEXT_COLS:
            df[c] = pd.to_numeric(df[c].replace({"-": np.nan, "": np.nan}), errors="coerce")
    df["t_s"] = df["Time"].map(_to_seconds)

    athlete = f"{meta.get('Last Name', '')} {meta.get('First Name', '')}".strip() or filename
    try:
        mass = float(meta.get("Weight (kg)", "nan").replace(",", "."))
    except ValueError:
        mass = np.nan

    return {
        "athlete": athlete,
        "date": meta.get("Test date (DDMMYYYY)", ""),
        "mass": mass,
        "df": df,
        "units": dict(zip(cols, units)),
        "token": hashlib.md5(raw).hexdigest()[:8],
    }


def detect_trials(df: pd.DataFrame) -> pd.DataFrame:
    """Prova = blocco contiguo di righe Exercise con stessa scarpa e stessa velocità."""
    ex = df[(df["Phase"] == "Exercise") & (df["Shoe"] != "") & df["Speed"].notna()].copy()
    if ex.empty:
        return pd.DataFrame()
    new_seg = (
        (ex["Shoe"] != ex["Shoe"].shift())
        | (ex["Speed"] != ex["Speed"].shift())
        | (pd.Series(ex.index, index=ex.index).diff() != 1)
    )
    ex["seg"] = new_seg.cumsum()
    out = (
        ex.groupby("seg")
        .agg(
            shoe=("Shoe", "first"),
            speed=("Speed", "first"),
            start=("Time", "first"),
            end=("Time", "last"),
            t0=("t_s", "first"),
            n_steps=("Time", "size"),
            first_row=("Time", lambda s: s.index[0]),
            last_row=("Time", lambda s: s.index[-1]),
        )
        .reset_index()
    )
    return out


def trial_rows(df: pd.DataFrame, trial: pd.Series) -> pd.DataFrame:
    sub = df.loc[trial["first_row"]:trial["last_row"]].copy()
    sub.insert(0, "passo", np.arange(1, len(sub) + 1))
    sub.insert(1, "t_prova_s", sub["passo"] * STEP_S)  # fine epoca da 30 s
    return sub


def _mmss(s: int) -> str:
    return f"{int(s) // 60}:{int(s) % 60:02d}"


def _shoe_color(shoe: str, all_shoes: list) -> str:
    return SHOE_COLORS[all_shoes.index(shoe) % len(SHOE_COLORS)] if shoe in all_shoes else "#7f7f7f"


# ---------------------------------------------------------------- UI
def render():
    st.header("Economia di corsa — confronto scarpe")
    files = st.file_uploader(
        "Carica gli export Cosmed (.csv)", type=["csv"], accept_multiple_files=True, key="se_files"
    )
    if not files:
        st.info("Carica uno o più file per iniziare.")
        return

    tests = []
    for f in files:
        try:
            t = parse_cosmed(f.getvalue(), f.name)
        except Exception as e:  # noqa: BLE001
            st.error(f"{f.name}: file non leggibile ({e})")
            continue
        t["trials"] = detect_trials(t["df"])
        if t["trials"].empty:
            st.warning(f"{t['athlete']}: nessuna prova trovata (righe Exercise con scarpa e velocità).")
            continue
        tests.append(t)
    if not tests:
        return

    all_shoes = sorted({s for t in tests for s in t["trials"]["shoe"].unique()})

    # ------------------------------------------------ 1. controllo prove
    st.subheader("1. Controllo prove")
    st.caption(
        "Verifica che ogni prova abbia la scarpa giusta. Puoi correggere la scarpa o escludere una prova."
    )
    tabs = st.tabs([t["athlete"] for t in tests])
    for t, tab in zip(tests, tabs):
        tok, df, tr = t["token"], t["df"], t["trials"]
        with tab:
            st.caption(f"Data test: {t['date']} · Massa: {t['mass']:.1f} kg · Prove trovate: {len(tr)}")

            var = st.selectbox(
                "Variabile nel grafico",
                [v for v in VAR_LABELS if v in df.columns],
                format_func=lambda v: VAR_LABELS[v],
                key=f"se_{tok}_var",
            )
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=df["t_s"] / 60, y=df[var], mode="lines+markers",
                    line=dict(color="#555", width=1), marker=dict(size=4),
                    name=VAR_LABELS[var], hovertext=df["Phase"],
                )
            )
            for _, r in tr.iterrows():
                shoe = st.session_state.get(f"se_{tok}_{r['seg']}_shoe", r["shoe"])
                inc = st.session_state.get(f"se_{tok}_{r['seg']}_inc", True)
                x0 = (r["t0"] - STEP_S) / 60
                x1 = (r["t0"] + (r["n_steps"] - 1) * STEP_S) / 60
                fig.add_vrect(
                    x0=x0, x1=x1, fillcolor=_shoe_color(shoe, all_shoes),
                    opacity=0.18 if inc else 0.04, line_width=0,
                    annotation_text=f"#{r['seg']} {shoe} {r['speed']:g}",
                    annotation_position="top left",
                )
            fig.update_layout(
                height=380, margin=dict(l=10, r=10, t=30, b=10), showlegend=False,
                xaxis_title="Tempo dal via (min)", yaxis_title=VAR_LABELS[var],
            )
            st.plotly_chart(fig, width="stretch", key=f"se_{tok}_fig_full")

            hdr = st.columns([1, 2, 1, 1, 2, 1])
            for c, h in zip(hdr, ["Prova", "Inizio – fine", "Passi", "Velocità", "Scarpa", "Includi"]):
                c.markdown(f"**{h}**")
            for _, r in tr.iterrows():
                c = st.columns([1, 2, 1, 1, 2, 1])
                c[0].write(f"#{r['seg']}")
                c[1].write(f"{r['start']} – {r['end']}")
                c[2].write(int(r["n_steps"]))
                c[3].write(f"{r['speed']:g} km/h")
                c[4].selectbox(
                    "Scarpa", all_shoes, index=all_shoes.index(r["shoe"]),
                    key=f"se_{tok}_{r['seg']}_shoe", label_visibility="collapsed",
                )
                c[5].checkbox("Includi", value=True, key=f"se_{tok}_{r['seg']}_inc",
                              label_visibility="collapsed")

            st.markdown("**Dati completi di ogni prova**")
            for _, r in tr.iterrows():
                sub = trial_rows(df, r).drop(columns=["t_s"])
                sub = sub.loc[:, sub.notna().any() & (sub.astype(str) != "").any()]
                shoe = st.session_state.get(f"se_{tok}_{r['seg']}_shoe", r["shoe"])
                with st.expander(f"Prova #{r['seg']} — scarpa {shoe}, {r['speed']:g} km/h, "
                                 f"{r['start']}–{r['end']}"):
                    st.dataframe(sub, width="stretch", hide_index=True)
            with st.expander("File completo (tutte le righe)"):
                st.dataframe(df.drop(columns=["t_s"]), width="stretch", hide_index=True)

    # assemblaggio prove confermate
    rows = []
    for t in tests:
        tok = t["token"]
        for _, r in t["trials"].iterrows():
            if not st.session_state.get(f"se_{tok}_{r['seg']}_inc", True):
                continue
            rows.append({
                "test": t, "trial": r, "athlete": t["athlete"],
                "shoe": st.session_state.get(f"se_{tok}_{r['seg']}_shoe", r["shoe"]),
                "speed": float(r["speed"]), "t0": r["t0"],
            })
    if not rows:
        st.warning("Nessuna prova inclusa.")
        return
    idx = pd.DataFrame([{k: v for k, v in x.items() if k not in ("test", "trial")} for x in rows])
    idx["rep"] = idx.sort_values("t0").groupby(["athlete", "shoe", "speed"]).cumcount() + 1
    for x, rep in zip(rows, idx["rep"]):
        x["rep"] = int(rep)

    # ------------------------------------------------ 2. taglio iniziale
    st.subheader("2. Taglio dei primi minuti")
    min_steps = int(min(x["trial"]["n_steps"] for x in rows))
    options = [i * STEP_S for i in range(0, min_steps)]  # lascia almeno 1 passo
    default = 180 if 180 in options else options[-1]
    trim_s = st.select_slider(
        "Scarta i primi (min:s) di ogni prova", options=options, value=default,
        format_func=_mmss, key="se_trim",
    )
    st.caption(
        f"Passi da {STEP_S} s: si tengono i passi che terminano dopo {_mmss(trim_s)}. "
        f"Prova più corta: {min_steps} passi ({_mmss(min_steps * STEP_S)})."
    )

    c1, c2 = st.columns(2)
    ath = c1.selectbox("Atleta", [t["athlete"] for t in tests], key="se_ov_ath")
    var2 = c2.selectbox(
        "Variabile", [v for v in VAR_LABELS if v in tests[0]["df"].columns],
        format_func=lambda v: VAR_LABELS[v], key="se_ov_var",
    )
    speeds = sorted({x["speed"] for x in rows if x["athlete"] == ath})
    cols = st.columns(len(speeds)) if speeds else []
    for sp, col in zip(speeds, cols):
        fig = go.Figure()
        for x in rows:
            if x["athlete"] != ath or x["speed"] != sp:
                continue
            sub = trial_rows(x["test"]["df"], x["trial"])
            kept = sub["t_prova_s"] > trim_s
            color = _shoe_color(x["shoe"], all_shoes)
            dash = "solid" if x["rep"] == 1 else "dash"
            fig.add_trace(go.Scatter(
                x=sub["t_prova_s"] / 60, y=sub[var2], mode="lines",
                line=dict(color=color, dash=dash, width=1), opacity=0.5, showlegend=False,
                hoverinfo="skip",
            ))
            fig.add_trace(go.Scatter(
                x=sub.loc[kept, "t_prova_s"] / 60, y=sub.loc[kept, var2], mode="lines+markers",
                line=dict(color=color, dash=dash, width=2.5), marker=dict(size=6),
                name=f"{x['shoe']} rip. {x['rep']}",
            ))
        fig.add_vline(x=trim_s / 60, line_dash="dot", line_color="#333")
        fig.update_layout(
            title=f"{sp:g} km/h", height=360, margin=dict(l=10, r=10, t=40, b=10),
            xaxis_title="Tempo nella prova (min)", yaxis_title=VAR_LABELS[var2],
        )
        col.plotly_chart(fig, width="stretch", key=f"se_ov_{sp}")

    # ------------------------------------------------ 3. steady state
    st.subheader("3. Valori di steady state (passi tenuti)")
    out = []
    for x in rows:
        sub = trial_rows(x["test"]["df"], x["trial"])
        k = sub[sub["t_prova_s"] > trim_s]
        mass = x["test"]["mass"]
        v_m_min = x["speed"] * 1000 / 60
        vo2_l = k["VO2"].mean() / 1000
        vco2_l = k["VCO2"].mean() / 1000
        e_kj_min = 16.89 * vo2_l + 4.84 * vco2_l  # Péronnet & Massicotte 1991
        if len(k) >= 2:
            slope = np.polyfit(k["t_prova_s"] / 60, k["VO2Kg"], 1)[0]
        else:
            slope = np.nan
        out.append({
            "Atleta": x["athlete"], "Scarpa": x["shoe"], "Velocità (km/h)": x["speed"],
            "Ripetizione": x["rep"], "Inizio": x["trial"]["start"], "Passi usati": len(k),
            "VO2 (mL/kg/min)": k["VO2Kg"].mean(),
            "CV VO2 (%)": 100 * k["VO2Kg"].std() / k["VO2Kg"].mean() if len(k) >= 2 else np.nan,
            "Pendenza VO2 (mL/kg/min per min)": slope,
            "VO2 (mL/min)": k["VO2"].mean(), "VCO2 (mL/min)": k["VCO2"].mean(),
            "RQ": k["RQ"].mean(), "VE (L/min)": k["Ve"].mean(), "FC (bpm)": k["HR"].mean(),
            "Costo O2 (mL/kg/km)": k["VO2Kg"].mean() / (x["speed"] / 60),
            "Costo energetico (J/kg/m)": e_kj_min * 1000 / (mass * v_m_min),
        })
    res = (
        pd.DataFrame(out)
        .sort_values(["Atleta", "Velocità (km/h)", "Scarpa", "Ripetizione"])
        .reset_index(drop=True)
    )
    if (res["RQ"] > 1.0).any():
        st.warning("Alcune prove hanno RQ medio > 1: il costo energetico lì è poco affidabile.")
    st.dataframe(res.round(3), width="stretch", hide_index=True)
    st.caption(
        "Costo energetico da VO2 e VCO2 (Péronnet & Massicotte, 1991). "
        "Pendenza VO2 vicina a zero = steady state raggiunto."
    )
    st.download_button(
        "Scarica CSV", res.to_csv(index=False, sep=";", decimal=",").encode("utf-8"),
        file_name=f"economia_scarpe_taglio_{trim_s}s.csv", mime="text/csv", key="se_dl",
    )


if __name__ == "__main__":
    st.set_page_config(page_title="Economia scarpe", layout="wide")
    render()