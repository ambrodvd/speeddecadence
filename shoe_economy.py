"""
shoe_economy.py — Confronto economia di corsa tra scarpe (export Cosmed Q-NRG, epoche 30 s).

Flusso:
  1. Controllo prove: grafico dell'intero test + tabella delle prove rilevate,
     con correzione della scarpa ed esclusione di singole prove.
  2. Taglio iniziale: si scartano i primi N passi da 30 s di ogni prova.
  3. Valori di steady state per prova (media dei passi tenuti) + download CSV.
  4. Confronto tra scarpe (economia mL/kg/km e costo kcal/kg/min),
     Ultra e Maratona SEMPRE separate: typical error dalle prove doppie (Hopkins),
     IC95% individuali e di gruppo, eterogeneità tra atleti.
     Andature per atleta: velocità più bassa = Ultra, più alta = Maratona.
     Distribuzioni t ed F calcolate a mano (niente scipy).

Uso standalone:   streamlit run shoe_economy.py
Uso nell'app:     from shoe_economy import render as render_shoe_economy
"""

import csv
import hashlib
import io
import math
from pathlib import Path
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


PACE_NAMES = {1: "Ultra", 2: "Maratona"}


def pace_name(level: int) -> str:
    """Livello di velocità dentro l'atleta: 1 = più lenta (Ultra), 2 = più veloce (Maratona)."""
    return PACE_NAMES.get(int(level), f"Velocità {int(level)}")


def pace_levels(speeds_by_athlete: dict) -> dict:
    """{atleta: {velocità: livello}}"""
    return {a: {v: i + 1 for i, v in enumerate(sorted(set(vs)))} for a, vs in speeds_by_athlete.items()}




# ---------------------------------------------------------------- distribuzioni
def _betacf(a: float, b: float, x: float) -> float:
    eps, fpmin = 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > fpmin else fpmin)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > fpmin else fpmin)
        c = 1.0 + aa / c
        c = c if abs(c) > fpmin else fpmin
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > fpmin else fpmin)
        c = 1.0 + aa / c
        c = c if abs(c) > fpmin else fpmin
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Funzione beta incompleta regolarizzata I_x(a, b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    bt = math.exp(lbt)
    if x < (a + 1) / (a + b + 2):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1 - x) / b


def t_cdf(t: float, df: float) -> float:
    x = df / (df + t * t)
    tail = 0.5 * betainc(df / 2, 0.5, x)
    return 1 - tail if t > 0 else tail


def t_ppf(q: float, df: float) -> float:
    lo, hi = -1e4, 1e4
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def t_p_two_sided(t: float, df: float) -> float:
    return 2 * (1 - t_cdf(abs(t), df))


def f_sf(f: float, d1: float, d2: float) -> float:
    if f <= 0:
        return 1.0
    return betainc(d2 / 2, d1 / 2, d2 / (d2 + d1 * f))


# ---------------------------------------------------------------- utilità
def _pct(log_diff: float) -> float:
    """Differenza in scala 100·ln → variazione % reale."""
    return 100 * (math.exp(log_diff / 100) - 1)


def _verdict(lo: float, hi: float, swc: float, name_a: str, name_b: str) -> str:
    if lo > -swc and hi < swc:
        return f"Equivalenti (entro ±{swc:g}%)"
    if hi < 0:
        return f"{name_b} più economica"
    if lo > 0:
        return f"{name_a} più economica"
    return "Non distinguibile dal rumore"


def _fmt_p(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "–"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# ---------------------------------------------------------------- calcoli
def prepare(res: pd.DataFrame, metric: str) -> pd.DataFrame:
    d = res[["Atleta", "Scarpa", "Velocità (km/h)", "Ripetizione", metric]].dropna().copy()
    d = d[d[metric] > 0]
    d["y"] = 100 * np.log(d[metric])
    d["Livello"] = d.groupby("Atleta")["Velocità (km/h)"].rank(method="dense").astype(int)
    return d


def typical_error(d: pd.DataFrame) -> dict:
    """Typical error (scala 100·ln) dentro una sola andatura e variabile.

    Condizione = atleta × scarpa: le prove 1 e 2 con una scarpa.
    Con esattamente due prove per condizione (metodo Hopkins):
        d_i = y(prova 2) − y(prova 1) per ogni condizione
        s   = DS(d_i) / √2, con la DS calcolata attorno alla media delle d_i,
              così l'effetto sistematico prova 2 vs prova 1 non finisce nel rumore
        gdl = condizioni − 1
    Altrimenti: errore attorno alla media di ogni condizione, gdl = prove − condizioni.
    """
    g = d.groupby(["Atleta", "Scarpa"])
    out = {"n_obs": int(len(d)), "n_cond": int(g.ngroups), "rep_mean": np.nan, "rep_p": np.nan}
    if g.ngroups >= 2 and g["Ripetizione"].apply(lambda r: sorted(r) == [1, 2]).all():
        w = d.pivot_table(index=["Atleta", "Scarpa"], columns="Ripetizione", values="y")
        dd = (w[2] - w[1]).to_numpy()
        n = len(dd)
        sd = float(dd.std(ddof=1))
        out.update(method="hopkins", s=sd / math.sqrt(2), df=n - 1, rep_mean=float(dd.mean()),
                   rep_p=t_p_two_sided(dd.mean() / (sd / math.sqrt(n)), n - 1) if sd > 0 else np.nan)
    else:
        ss = float(((d["y"] - g["y"].transform("mean")) ** 2).sum())
        df = int(len(d) - g.ngroups)
        out.update(method="puro", s=(math.sqrt(ss / df) if df > 0 else np.nan), df=df)
    return out


def individual(d: pd.DataFrame, metric: str, a: str, b: str, s: float, df_e: int, swc: float) -> pd.DataFrame:
    cells = d.groupby(["Atleta", "Livello", "Scarpa"]).agg(
        n=("y", "size"), y=("y", "mean"), raw=(metric, "mean"),
        v=("Velocità (km/h)", "first"),
    ).reset_index()
    tcrit = t_ppf(0.975, df_e) if df_e > 0 else np.nan
    out = []
    for (ath, lev), grp in cells.groupby(["Atleta", "Livello"]):
        ga, gb = grp[grp["Scarpa"] == a], grp[grp["Scarpa"] == b]
        if ga.empty or gb.empty:
            continue
        na, nb = int(ga["n"].iloc[0]), int(gb["n"].iloc[0])
        diff = float(gb["y"].iloc[0] - ga["y"].iloc[0])
        se = s * math.sqrt(1 / na + 1 / nb) if df_e > 0 else np.nan
        lo, hi = diff - tcrit * se, diff + tcrit * se
        out.append({
            "Atleta": ath, "Andatura": pace_name(lev), "Livello": lev,
            "Velocità (km/h)": float(ga["v"].iloc[0]),
            f"Media {a}": float(ga["raw"].iloc[0]), f"Media {b}": float(gb["raw"].iloc[0]),
            "n": f"{na}+{nb}", "_d": diff, "_lo": lo, "_hi": hi, "_se": se,
            "Differenza (%)": _pct(diff), "IC95% basso (%)": _pct(lo), "IC95% alto (%)": _pct(hi),
            "Diff. minima rilevabile (±%)": _pct(tcrit * se),
            "p": t_p_two_sided(diff / se, df_e) if df_e > 0 else np.nan,
            "Lettura": _verdict(_pct(lo), _pct(hi), swc, a, b),
        })
    return pd.DataFrame(out)


def group(ind: pd.DataFrame, df_e: int, swc: float, a: str, b: str) -> dict:
    """Media tra atleti delle differenze individuali (una sola andatura)."""
    k = len(ind)
    dvals = ind["_d"].to_numpy()
    row = {"Atleti": k, "_d": float(dvals.mean()) if k else np.nan, "_lo": np.nan, "_hi": np.nan}
    row["Differenza media (%)"] = _pct(row["_d"]) if k else np.nan
    if k >= 2:
        sd = float(dvals.std(ddof=1))
        se = sd / math.sqrt(k)
        tcrit = t_ppf(0.975, k - 1)
        lo, hi = row["_d"] - tcrit * se, row["_d"] + tcrit * se
        row.update({
            "_lo": lo, "_hi": hi,
            "IC95% basso (%)": _pct(lo), "IC95% alto (%)": _pct(hi),
            "DS tra atleti (%)": sd, "gdl": k - 1,
            "p": t_p_two_sided(row["_d"] / se, k - 1) if se > 0 else np.nan,
            "Lettura": _verdict(_pct(lo), _pct(hi), swc, a, b),
        })
        exp_var = float((ind["_se"] ** 2).mean())
        if df_e > 0 and exp_var > 0:
            row["F"] = sd ** 2 / exp_var
            row["F_var_oss"] = sd ** 2
            row["F_var_att"] = exp_var
            row["Risposte diverse tra atleti? p"] = f_sf(row["F"], k - 1, df_e)
    return row


def _diff_chart(ind, grp, swc, a, b, all_shoes, color_fn, title, key):
    """Punto = differenza media B vs A; baffo sottile = IC95%; gruppo: baffo spesso = ± DS tra atleti."""
    ca, cb, grey = color_fn(a, all_shoes), color_fn(b, all_shoes), "#9e9e9e"

    def col(lo, hi):
        return ca if lo > 0 else cb if hi < 0 else grey

    rows = []
    for _, r in ind.iterrows():
        rows.append(dict(
            label=f"{r['Atleta']} · {r['Velocità (km/h)']:g} km/h<br>"
                  f"{r['Differenza (%)']:+.1f}%  (IC95% {r['IC95% basso (%)']:+.1f}; {r['IC95% alto (%)']:+.1f})",
            x=r["Differenza (%)"], lo=r["IC95% basso (%)"], hi=r["IC95% alto (%)"], group=False))
    if pd.notna(grp.get("_lo")):
        sd = grp["DS tra atleti (%)"]
        rows.append(dict(
            label=f"<b>GRUPPO (media ± DS)</b><br>"
                  f"{grp['Differenza media (%)']:+.1f}% ± {sd:.1f}  (IC95% {grp['IC95% basso (%)']:+.1f}; "
                  f"{grp['IC95% alto (%)']:+.1f})",
            x=grp["Differenza media (%)"], lo=grp["IC95% basso (%)"], hi=grp["IC95% alto (%)"],
            sd_lo=_pct(grp["_d"] - sd), sd_hi=_pct(grp["_d"] + sd), group=True))

    lim = max(max(abs(r["lo"]), abs(r["hi"])) for r in rows)
    lim = max(lim, swc) * 1.25
    fig = go.Figure()
    # metà campo colorate: sinistra B più economica, destra A più economica
    fig.add_vrect(x0=-lim, x1=0, fillcolor=cb, opacity=0.08, line_width=0)
    fig.add_vrect(x0=0, x1=lim, fillcolor=ca, opacity=0.08, line_width=0)
    fig.add_vrect(x0=-swc, x1=swc, fillcolor=grey, opacity=0.18, line_width=0)
    fig.add_vline(x=0, line_color=grey, line_width=2)

    for r in rows:
        c = col(r["lo"], r["hi"])
        if r["group"]:
            fig.add_trace(go.Scatter(  # ± DS tra atleti
                x=[r["sd_lo"], r["sd_hi"]], y=[r["label"]] * 2, mode="lines",
                line=dict(color=c, width=10), opacity=0.55, hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(
            x=[r["x"]], y=[r["label"]], mode="markers",
            marker=dict(color=c, size=18 if r["group"] else 13,
                        symbol="diamond" if r["group"] else "circle",
                        line=dict(color="white", width=1)),
            error_x=dict(type="data", symmetric=False, array=[r["hi"] - r["x"]],
                         arrayminus=[r["x"] - r["lo"]], thickness=2.5, width=8, color=c),
            hoverinfo="skip", showlegend=False))

    for txt, xpos, anchor, c in ((f"◀ {b} più economica", -lim, "left", cb),
                                 (f"{a} più economica ▶", lim, "right", ca)):
        fig.add_annotation(x=xpos, y=1.0, xref="x", yref="paper", yanchor="bottom", xanchor=anchor,
                           text=f"<b>{txt}</b>", showarrow=False, font=dict(size=22, color=c))

    fig.update_layout(
        title=dict(text=title, font=dict(size=16), y=0.98),
        height=170 + 70 * len(rows), margin=dict(l=10, r=20, t=90, b=40), font=dict(size=13),
        xaxis=dict(title=f"Differenza {b} vs {a} (%)", range=[-lim, lim], zeroline=False),
        yaxis=dict(autorange="reversed", categoryorder="array", categoryarray=[r["label"] for r in rows]),
    )
    st.plotly_chart(fig, width="stretch", key=key)
    st.caption(f"Punto = differenza media; baffo sottile = IC95%; nel gruppo la barra spessa = ± DS tra atleti. "
               f"Grigio = non distinguibile dal rumore; colorato = quella scarpa è più economica oltre il rumore. "
               f"Fascia centrale = ±{swc:g}%.")


def noise_text(lab: str, r: dict) -> str:
    """Riquadro rumore di misura (markdown) per una variabile."""
    te = r["te"]
    out = [f"**{lab}**"]
    if te["method"] == "hopkins":
        sig = "significativo" if te["rep_p"] < 0.05 else "non significativo"
        out.append(
            f"- **Effetto sistematico (prova 2 − prova 1):** la seconda prova è in media "
            f"**{_pct(te['rep_mean']):+.1f}%** rispetto alla prima (p = {_fmt_p(te['rep_p'])}, {sig}). "
            "È uno spostamento comune a tutte le condizioni (adattamento o familiarizzazione "
            "con il test, riscaldamento, deriva dovuta alla fatica): "
            "viene tolto dal calcolo del rumore e non altera il confronto tra scarpe, perché ogni "
            "scarpa ha una prova 1 e una prova 2."
        )
    out.append(
        f"- **Typical error (rumore casuale, al netto dell'effetto sistematico):** "
        f"**{_pct(r['s']):.2f}%**, {r['df_e']} gdl → t(0,975; {r['df_e']}) = {t_ppf(0.975, r['df_e']):.2f}"
    )
    out.append(
        f"- → per un singolo atleta una differenza tra scarpe esce dal rumore se supera circa "
        f"**±{r['ind']['Diff. minima rilevabile (±%)'].median():.1f}%**"
    )
    return "\n".join(out)


# Domande e colonne dei due test
Q_T = "Una scarpa è più economica dell'altra?"
Q_F = "C'è differenza nella risposta tra gli atleti?"
P_T, L_T = "p (test t)", "Lettura (test t)"
P_F, L_F = "p (test F)", "Lettura (test F)"
BG_T = "rgba(31, 119, 180, 0.22)"   # blu: test t
BG_F = "rgba(255, 127, 14, 0.22)"   # arancio: test F


def _verdict_f(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "–"
    return "Sì: gli atleti rispondono in modo diverso" if p < 0.05 else "Nessuna evidenza di risposte diverse"


def style_tests(df: pd.DataFrame):
    """Colora le colonne p/lettura del test t (blu) e del test F (arancio)."""
    sty = df.style.format(precision=3)
    t_cols = [c for c in (P_T, L_T) if c in df.columns]
    f_cols = [c for c in (P_F, L_F) if c in df.columns]
    if t_cols:
        sty = sty.set_properties(subset=t_cols, **{"background-color": BG_T})
    if f_cols:
        sty = sty.set_properties(subset=f_cols, **{"background-color": BG_F})
    return sty


TESTS_LEGEND = (f":blue-background[**Test t** — {Q_T}]   "
                f":orange-background[**Test F** — {Q_F}]")


def individual_table(results: dict, a: str, b: str) -> pd.DataFrame:
    irows = []
    for lab, r in results.items():
        for _, t in r["ind"].iterrows():
            irows.append({
                "Atleta": t["Atleta"], "Velocità (km/h)": t["Velocità (km/h)"], "Variabile": lab,
                f"Media {a}": t[f"Media {a}"], f"Media {b}": t[f"Media {b}"],
                "Differenza (%)": t["Differenza (%)"],
                "IC95% (%)": f"{t['IC95% basso (%)']:+.1f} ; {t['IC95% alto (%)']:+.1f}",
                P_T: _fmt_p(t["p"]), L_T: t["Lettura"],
            })
    return pd.DataFrame(irows).sort_values("Atleta", kind="stable")


def group_table(results: dict) -> pd.DataFrame:
    grows = []
    for lab, r in results.items():
        g = r["grp"]
        grows.append({
            "Variabile": lab, "Atleti": g["Atleti"],
            "Differenza media (%)": g["Differenza media (%)"],
            "IC95% (%)": (f"{g['IC95% basso (%)']:+.1f} ; {g['IC95% alto (%)']:+.1f}"
                          if pd.notna(g.get("_lo")) else "–"),
            "DS tra atleti (%)": g.get("DS tra atleti (%)", np.nan), "gdl": g.get("gdl", np.nan),
            P_T: _fmt_p(g.get("p", np.nan)),
            L_T: g.get("Lettura", "–"),
            P_F: _fmt_p(g.get("Risposte diverse tra atleti? p", np.nan)),
            L_F: _verdict_f(g.get("Risposte diverse tra atleti? p", np.nan)),
        })
    return pd.DataFrame(grows)


def method_text(a: str, b: str) -> str:
    return f"""
**Concetti di base**

**Condizione.** Le prove 1 e 2 con una singola scarpa, per un atleta, a un'andatura, formano una
condizione; la media delle due prove è la media della condizione. Le scarpe si confrontano
confrontando le medie delle condizioni dello stesso atleta.

**Scala logaritmica.** I calcoli sono fatti su 100·ln(valore) e riportati alla fine in % reale.
Così le differenze sono simmetriche ({b} vs {a} e {a} vs {b} danno lo stesso numero con segno opposto) e il
rumore, che in fisiologia è proporzionale al valore, diventa un CV% confrontabile tra atleti diversi.

**Le domande e come rispondiamo**

**1. Quanto è grande il rumore di misura? → typical error (metodo Hopkins).**
Si ricava dalla differenza tra prova 2 e prova 1 di ogni condizione. Prima si toglie lo spostamento
medio tra le due prove (adattamento o familiarizzazione con il test, riscaldamento, deriva dovuta alla
fatica), che vale per tutte le condizioni: resta solo la parte casuale. Se questo spostamento è reale lo
dice un test t (p dell'effetto sistematico). Lo spostamento non altera il confronto tra scarpe, perché ogni
scarpa ha una prova 1 e una prova 2.

**2. Quale differenza consideriamo rilevante? → soglia di Hopkins.**
0,2 × la deviazione standard tra atleti dell'economia (mL/kg/km), separatamente per andatura, applicata
sia all'economia sia al costo. Il costo in kcal/kg/min non si usa per la soglia perché dipende dalla
velocità scelta per ogni atleta. Il valore proposto si può arrotondare o modificare.

**3. {Q_T} → test t di Student** (colonne blu).
- *Singolo atleta:* la differenza tra le medie delle due condizioni si confronta con il rumore di
  misura: osserviamo così se quel giorno l'atleta ha avuto un effetto reale nel cambiare le scarpe.
- *Gruppo:* le differenze individuali si confrontano con la variabilità tra atleti (t-test sulle
  differenze individuali), indicandoci così se l'effetto del cambiare le scarpe vale in generale.
- Si usa la t di Student invece della normale perché il rumore è stimato da pochi gradi di libertà:
  gli intervalli si allargano di conseguenza.
- Il risultato è un intervallo di confidenza al 95%: indica tra quali valori si trova, con buona
  sicurezza, la vera differenza tra le scarpe. Se sta tutto da una parte dello zero la differenza è
  significativa (p < 0,05); in più mostra quanto è grande l'effetto e quanto è precisa la stima.
- Lettura: intervallo tutto dentro la soglia → *Equivalenti*; tutto sotto zero → *{b} più economica*;
  tutto sopra zero → *{a} più economica*; altrimenti → *Non distinguibile dal rumore*.

**4. {Q_F} → test F di Fisher-Snedecor** (colonne arancio).
Confronta quanto le differenze tra le scarpe variano da un atleta all'altro con quanto varierebbero per
il solo rumore di misura.
- p < 0,05 → *Sì: gli atleti rispondono in modo diverso*: conta più la lettura del singolo atleta che
  la media di gruppo.
- p ≥ 0,05 → *Nessuna evidenza di risposte diverse*: la media di gruppo rappresenta bene gli atleti.
  Non dimostra che rispondano tutti allo stesso modo, perché con pochi atleti il test ha poca potenza.

**Limiti**

Le prove doppie sono nella stessa sessione: il rumore è entro giornata e tra giorni diversi sarebbe più
alto. Con pochi atleti il confronto di gruppo, il test F e la soglia di Hopkins sono stimati con poca
precisione.
"""


# ---------------------------------------------------------------- export PDF
# Stile Valchiusella Mountain Lab: intestazione blu notte, accento arancio, font Space Grotesk, logo.
ASSETS = Path(__file__).resolve().parent / "assets"
BRAND_DARK = "#203b4e"
BRAND_ORANGE = "#e0522c"
BRAND_GREY = "#6b7780"
PDF_SHOE_COLORS = [BRAND_DARK, BRAND_ORANGE, "#2a9d8f", "#8e6c8a"]
LAB_NAME = "Valchiusella Mountain Lab"
LAB_SIGN = "Valchiusella Mountain Lab · Davide aka Ultranerd"

_FONTS = {"regular": "Helvetica", "medium": "Helvetica-Bold", "bold": "Helvetica-Bold", "brand": False}
_PDF_CHARS_ALWAYS = {"◀": "<", "▶": ">", " ": " ", " ": " "}
_PDF_CHARS_FALLBACK = {"−": "-", "→": "»", "√": "radice di ", "≈": "~", "₁": "1"}


def _register_fonts() -> dict:
    """Space Grotesk dalla cartella assets/fonts; se manca, Helvetica."""
    if _FONTS["brand"]:
        return _FONTS
    from reportlab.lib.fonts import addMapping
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    files = {k: ASSETS / "fonts" / f"SpaceGrotesk-{k.capitalize()}.ttf" for k in ("regular", "medium", "bold")}
    if all(f.exists() for f in files.values()):
        for k, f in files.items():
            name = f"SpaceGrotesk-{k.capitalize()}"
            if name not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(name, str(f)))
            _FONTS[k] = name
        for bold, italic, key in ((0, 0, "regular"), (1, 0, "bold"), (0, 1, "regular"), (1, 1, "bold")):
            addMapping("SpaceGrotesk", bold, italic, _FONTS[key])
        _FONTS["brand"] = True
    return _FONTS


def _pdf_safe(text: str) -> str:
    table = dict(_PDF_CHARS_ALWAYS)
    if not _FONTS["brand"]:
        table.update(_PDF_CHARS_FALLBACK)
    for k, v in table.items():
        text = text.replace(k, v)
    return text


def _md_to_rl(text: str) -> str:
    """Markdown minimo (grassetto, corsivo) → markup di reportlab."""
    text = _pdf_safe(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)
    return text


def _tint(hex_color: str, amount: float):
    from reportlab.lib import colors
    c = colors.HexColor(hex_color)
    return colors.Color(1 - (1 - c.red) * amount, 1 - (1 - c.green) * amount, 1 - (1 - c.blue) * amount)


def _nice_step(span: float) -> float:
    raw = span / 6
    for m in (1, 2, 2.5, 5, 10, 20):
        if m >= raw:
            return m
    return 50


def _pdf_shoe_color(shoe: str, all_shoes: list) -> str:
    return PDF_SHOE_COLORS[all_shoes.index(shoe) % len(PDF_SHOE_COLORS)] if shoe in all_shoes else BRAND_GREY


def _pdf_chart(ind, grp, swc, a, b, all_shoes, title, width):
    """Lo stesso grafico dell'app (punto = differenza, baffo = IC95%, gruppo ± DS), stile del lab."""
    from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, Rect, String
    from reportlab.lib import colors

    f = _register_fonts()
    ca, cb, grey = _pdf_shoe_color(a, all_shoes), _pdf_shoe_color(b, all_shoes), "#9aa3a9"
    rows = [dict(name=f"{r['Atleta']}",
                 sub=f"{r['Velocità (km/h)']:g} km/h · {r['Differenza (%)']:+.1f}% "
                     f"(IC95% {r['IC95% basso (%)']:+.1f}; {r['IC95% alto (%)']:+.1f})",
                 x=r["Differenza (%)"], lo=r["IC95% basso (%)"], hi=r["IC95% alto (%)"], group=False)
            for _, r in ind.iterrows()]
    if pd.notna(grp.get("_lo")):
        sd = grp["DS tra atleti (%)"]
        rows.append(dict(name="Gruppo (media ± DS)",
                         sub=f"{grp['Differenza media (%)']:+.1f}% ± {sd:.1f} (IC95% "
                             f"{grp['IC95% basso (%)']:+.1f}; {grp['IC95% alto (%)']:+.1f})",
                         x=grp["Differenza media (%)"], lo=grp["IC95% basso (%)"], hi=grp["IC95% alto (%)"],
                         sd_lo=_pct(grp["_d"] - sd), sd_hi=_pct(grp["_d"] + sd), group=True))

    lim = max(max(abs(r["lo"]), abs(r["hi"])) for r in rows)
    lim = max(lim, swc) * 1.2
    row_h, top, bottom, label_w = 30, 44, 32, 170
    x0, x1 = label_w + 12, width - 4
    h = top + len(rows) * row_h + bottom
    y_plot0, y_plot1 = bottom, bottom + len(rows) * row_h

    def X(v):
        return x0 + (v + lim) / (2 * lim) * (x1 - x0)

    d = Drawing(width, h)
    d.add(String(0, h - 13, _pdf_safe(title), fontName=f["bold"], fontSize=11,
                 fillColor=colors.HexColor(BRAND_DARK)))
    # due metà con sfumatura leggera del colore della scarpa più economica da quel lato
    n_band = 24
    for i in range(n_band):
        t0, t1 = i / n_band, (i + 1) / n_band
        d.add(Rect(X(-lim + t0 * lim), y_plot0, X(-lim + t1 * lim) - X(-lim + t0 * lim) + 0.3,
                   y_plot1 - y_plot0, fillColor=_tint(cb, 0.22 * (1 - t0) + 0.04), strokeColor=None))
        d.add(Rect(X(t0 * lim), y_plot0, X(t1 * lim) - X(t0 * lim) + 0.3,
                   y_plot1 - y_plot0, fillColor=_tint(ca, 0.04 + 0.22 * t1), strokeColor=None))
    d.add(Rect(X(-swc), y_plot0, X(swc) - X(-swc), y_plot1 - y_plot0, fillColor=_tint(grey, 0.30),
               strokeColor=None))
    d.add(String(X(-lim) + 2, y_plot1 + 6, f"< {b} più economica", fontName=f["bold"],
                 fontSize=12, fillColor=colors.HexColor(cb)))
    d.add(String(X(lim) - 2, y_plot1 + 6, f"{a} più economica >", fontName=f["bold"],
                 fontSize=12, fillColor=colors.HexColor(ca), textAnchor="end"))

    step = _nice_step(2 * lim)
    t = -math.floor(lim / step) * step
    while t <= lim + 1e-9:
        d.add(Line(X(t), y_plot0, X(t), y_plot1, strokeColor=colors.white, strokeWidth=0.6))
        d.add(String(X(t), y_plot0 - 11, f"{t:g}", fontName=f["regular"], fontSize=7.5, textAnchor="middle",
                     fillColor=colors.HexColor(BRAND_GREY)))
        t += step
    d.add(Line(X(0), y_plot0, X(0), y_plot1, strokeColor=colors.HexColor(BRAND_DARK), strokeWidth=1))
    d.add(String((x0 + x1) / 2, 2, f"Differenza {b} vs {a} (%)", fontName=f["regular"], fontSize=8,
                 textAnchor="middle", fillColor=colors.HexColor(BRAND_GREY)))

    for i, r in enumerate(rows):
        yc = y_plot1 - (i + 0.5) * row_h
        c = colors.HexColor(ca if r["lo"] > 0 else cb if r["hi"] < 0 else grey)
        d.add(String(label_w, yc + 2, _pdf_safe(r["name"]), fontName=f["bold"], fontSize=8.5, textAnchor="end",
                     fillColor=colors.HexColor(BRAND_DARK)))
        d.add(String(label_w, yc - 8, _pdf_safe(r["sub"]), fontName=f["regular"], fontSize=7, textAnchor="end",
                     fillColor=colors.HexColor(BRAND_GREY)))
        if r["group"]:
            d.add(Line(X(r["sd_lo"]), yc, X(r["sd_hi"]), yc, strokeColor=c, strokeWidth=7, strokeOpacity=0.4))
        d.add(Line(X(r["lo"]), yc, X(r["hi"]), yc, strokeColor=c, strokeWidth=1.4))
        for xe in (r["lo"], r["hi"]):
            d.add(Line(X(xe), yc - 4, X(xe), yc + 4, strokeColor=c, strokeWidth=1.4))
        if r["group"]:
            xm, s_ = X(r["x"]), 6.5
            d.add(Polygon([xm, yc + s_, xm + s_, yc, xm, yc - s_, xm - s_, yc], fillColor=c,
                          strokeColor=colors.white, strokeWidth=1))
        else:
            d.add(Circle(X(r["x"]), yc, 4.5, fillColor=c, strokeColor=colors.white, strokeWidth=1))
    return d


def _pdf_table(df: pd.DataFrame, styles, font_size=7.5, col_widths=None, col_bg: dict | None = None):
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Paragraph, Table, TableStyle

    f = _register_fonts()
    cell = ParagraphStyle("cell", parent=styles["BodyText"], fontName=f["regular"], fontSize=font_size,
                          leading=font_size + 2, textColor=colors.HexColor("#1e2a32"))
    head = ParagraphStyle("head", parent=cell, fontName=f["bold"], textColor=colors.white)

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            if not np.isfinite(v):
                return "–"
            if float(v).is_integer():
                return f"{v:g}"
            return f"{v:.3f}" if abs(v) < 1 else f"{v:.2f}"
        return str(v)

    data = [[Paragraph(_md_to_rl(str(c)), head) for c in df.columns]]
    data += [[Paragraph(_md_to_rl(fmt(v)), cell) for v in row] for row in df.itertuples(index=False)]
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(BRAND_DARK)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f5f6")]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#d5dadd")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    for col_name, hex_color in (col_bg or {}).items():
        if col_name in df.columns:
            j = list(df.columns).index(col_name)
            t.setStyle(TableStyle([("BACKGROUND", (j, 1), (j, -1), _tint(hex_color, 0.16))]))
    return t


def build_pdf(report: list, res: pd.DataFrame, a: str, b: str, all_shoes: list, color_fn, meta: dict) -> bytes:
    from datetime import date

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer

    f = _register_fonts()
    page_w, page_h = A4
    margin = 15 * mm
    header_h = 112
    title = f"Confronto scarpe {b} vs {a}"
    logo = ASSETS / "logo_vmh.png"

    tests = meta.get("tests", [])
    dates = sorted({dt for _, dt, _ in tests})
    athletes = " · ".join(ath for ath, _, _ in tests)
    date_line = " · ".join(x for x in (" – ".join(dates), LAB_NAME) if x)

    def _header(canv, doc_):
        canv.saveState()
        canv.setFillColor(colors.HexColor(BRAND_DARK))
        canv.rect(0, page_h - header_h, page_w, header_h, stroke=0, fill=1)
        canv.setFillColor(colors.white)
        canv.setFont(f["bold"], 24)
        canv.drawString(margin, page_h - 44, _pdf_safe(title))
        canv.setFont(f["regular"], 10)
        canv.drawString(margin, page_h - 63, "Economia di corsa e costo energetico a velocità ultra e maratona")
        canv.setFont(f["bold"], 9.5)
        canv.drawString(margin, page_h - 82, _pdf_safe(athletes))
        canv.setFont(f["regular"], 9)
        canv.drawString(margin, page_h - 96, _pdf_safe(date_line))
        if logo.exists():
            size = 80
            canv.drawImage(str(logo), page_w - margin - size, page_h - header_h + (header_h - size) / 2,
                           width=size, height=size, mask="auto")
        canv.restoreState()
        _footer(canv, doc_)

    def _footer(canv, doc_):
        canv.saveState()
        canv.setFont(f["regular"], 7.5)
        canv.setFillColor(colors.HexColor(BRAND_GREY))
        canv.drawString(margin, 9 * mm, LAB_SIGN)
        canv.drawRightString(page_w - margin, 9 * mm, f"{title} · pag. {doc_.page}")
        canv.restoreState()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=margin, rightMargin=margin,
                            topMargin=margin, bottomMargin=16 * mm, title=title, author=LAB_SIGN)
    width = page_w - 2 * margin
    st_ = getSampleStyleSheet()
    dark = colors.HexColor(BRAND_DARK)
    body = ParagraphStyle("body", parent=st_["BodyText"], fontName=f["regular"], fontSize=9, leading=12.5,
                          textColor=colors.HexColor("#1e2a32"))
    small = ParagraphStyle("small", parent=body, fontSize=7.8, leading=10.5, textColor=colors.HexColor(BRAND_GREY))
    bullet = ParagraphStyle("bullet", parent=body, fontSize=8.3, leading=11.3, leftIndent=11, bulletIndent=2)
    h2 = ParagraphStyle("h2", parent=body, fontName=f["bold"], fontSize=16, leading=20, textColor=dark,
                        spaceBefore=10, spaceAfter=4)
    h3 = ParagraphStyle("h3", parent=body, fontName=f["bold"], fontSize=10.5, leading=14, textColor=dark,
                        spaceBefore=7, spaceAfter=2)

    el = [Spacer(1, header_h - margin + 6)]
    info = [f"Report del {date.today():%d/%m/%Y}."]
    if meta.get("trim_s") is not None:
        info.append(f"Taglio iniziale di ogni prova: **{_mmss(meta['trim_s'])}** (passi da {STEP_S} s).")
    info.append(f"Valori negativi = **{b} più economica** di {a}; valori positivi = **{a} più economica** di {b}.")
    for line in info:
        el.append(Paragraph(_md_to_rl(line), body))
    if tests:
        el.append(Paragraph(_md_to_rl("  ·  ".join(f"**{ath}** test del {dt}, {mass:.1f} kg"
                                                 for ath, dt, mass in tests)), small))

    bg = {P_T: BRAND_DARK, L_T: BRAND_DARK, P_F: BRAND_ORANGE, L_F: BRAND_ORANGE}
    for i_rep, rep in enumerate(report):
        if i_rep > 0:
            el.append(PageBreak())
        el.append(Paragraph(_md_to_rl(rep["name"]), h2))
        hop = rep["hop"]
        swc_txt = (f"Soglia di differenza rilevante: **{rep['swc']:g}%** (Hopkins: 0,2 × DS tra atleti "
                   f"dell'economia = 0,2 × {hop['sd']:.1f}% = {hop['swc']:.2f}%)."
                   if np.isfinite(hop["swc"]) else f"Soglia di differenza rilevante: **{rep['swc']:g}%**.")
        el.append(Paragraph(_md_to_rl(swc_txt), body))
        for lab, r in rep["results"].items():
            lines = noise_text(lab, r).split("\n")
            el.append(Paragraph(_md_to_rl(lines[0]), h3))
            for ln in lines[1:]:
                el.append(Paragraph(_md_to_rl(ln.lstrip("- ")), bullet, bulletText="•"))
        el.append(Paragraph("Per singolo atleta", h3))
        el.append(Paragraph(_md_to_rl(f"Colonne blu = **test t**: {Q_T}"), small))
        el.append(_pdf_table(individual_table(rep["results"], a, b), st_, col_bg=bg,
                             col_widths=[62, 42, 66, 44, 44, 52, 60, 42, 92]))
        el.append(Paragraph("Tutti gli atleti", h3))
        el.append(Paragraph(_md_to_rl(f"Colonne blu = **test t**: {Q_T}  ·  Colonne arancio = **test F**: {Q_F}"),
                            small))
        el.append(_pdf_table(group_table(rep["results"]), st_, col_bg=bg,
                             col_widths=[64, 34, 52, 56, 44, 24, 42, 62, 42, 90]))
        for lab, r in rep["results"].items():
            el.append(Spacer(1, 10))
            el.append(KeepTogether([_pdf_chart(r["ind"], r["grp"], rep["swc"], a, b, all_shoes,
                                               f"{rep['name']} · {lab}", width)]))
        el.append(Spacer(1, 4))
        el.append(Paragraph(_md_to_rl(
            "Punto = differenza media; baffo sottile = IC95%; nel gruppo la barra spessa = ± DS tra atleti. "
            "Grigio = non distinguibile dal rumore; colorato = quella scarpa è più economica oltre il rumore. "
            f"Fascia centrale = ±{rep['swc']:g}%."), small))

    el.append(PageBreak())
    el.append(Paragraph("Valori di steady state per prova", h2))
    spec = [  # colonna, intestazione PDF, decimali, larghezza (pt)
        ("Atleta", "Atleta", None, 74), ("Andatura", "Andatura", None, 46),
        ("Velocità (km/h)", "km/h", 0, 28), ("Scarpa", "Scarpa", None, 36), ("Ripetizione", "Prova", 0, 32),
        ("Inizio", "Inizio", None, 42), ("Passi usati", "Passi", 0, 30),
        ("Economia (mL/kg/km)", "Economia (mL/kg/km)", 1, 50), ("Costo (kcal/kg/min)", "Costo (kcal/kg/min)", 3, 46),
        ("VO2 (mL/kg/min)", "VO2 (mL/kg/min)", 1, 42), ("RQ", "RQ", 2, 28), ("FC (bpm)", "FC (bpm)", 0, 30),
        ("CV VO2 (%)", "CV VO2 (%)", 1, 30),
    ]
    spec = [x for x in spec if x[0] in res.columns]
    ss_tab = pd.DataFrame({
        head: (res[c].map(lambda v, n=nd: "–" if pd.isna(v) else f"{v:.{n}f}") if nd is not None else res[c].astype(str))
        for c, head, nd, _ in spec
    })
    el.append(_pdf_table(ss_tab, st_, font_size=7, col_widths=[w for *_, w in spec]))

    el.append(PageBreak())
    el.append(Paragraph("Come viene calcolata la statistica", h2))
    for par in [p_.strip() for p_ in method_text(a, b).split("\n\n") if p_.strip()]:
        # blocchi: testo normale + elenchi puntati ("- ..."; le righe rientrate continuano il punto)
        blocks = []
        for line in par.split("\n"):
            if line.startswith("- "):
                blocks.append(["bullet", line[2:].strip()])
            elif line.startswith("  ") and blocks and blocks[-1][0] == "bullet":
                blocks[-1][1] += " " + line.strip()
            elif blocks and blocks[-1][0] == "text":
                blocks[-1][1] += " " + line.strip()
            else:
                blocks.append(["text", line.strip()])
        for kind, txt in blocks:
            if kind == "bullet":
                el.append(Paragraph(_md_to_rl(txt), bullet, bulletText="•"))
            elif re.fullmatch(r"\*\*[^*]+\*\*", txt):
                el.append(Paragraph(_md_to_rl(txt), h3))
            else:
                el.append(Paragraph(_md_to_rl(txt), body))
        el.append(Spacer(1, 3))

    doc.build(el, onFirstPage=_header, onLaterPages=_footer)
    return buf.getvalue()


# ---------------------------------------------------------------- UI confronto
COMPARE_METRICS = {
    "Economia (mL/kg/km)": "Economia (mL/kg/km)",
    "Costo (kcal/kg/min)": "Costo (kcal/kg/min)",
}


def hopkins_swc(d_all: pd.DataFrame, lev: int) -> dict:
    """Soglia di differenza rilevante (Hopkins) = 0,2 × DS tra atleti, scala 100·ln.
    Media di ogni atleta su tutte le prove dell'andatura, poi DS tra le medie."""
    ath = d_all[d_all["Livello"] == lev].groupby("Atleta")["y"].mean()
    k = len(ath)
    if k < 2:
        return {"swc": np.nan, "sd": np.nan, "k": k}
    sd = float(ath.std(ddof=1))
    return {"swc": _pct(0.2 * sd), "sd": _pct(sd), "k": k}


def _analyse(d_all, lev, metric, a, b, swc):
    d = d_all[(d_all["Livello"] == lev)]
    te = typical_error(d)
    s, df_e = te["s"], te["df"]
    if df_e <= 0 or not np.isfinite(s):
        return None
    ind = individual(d, metric, a, b, s, df_e, swc)
    if ind.empty:
        return None
    return {"d": d, "s": s, "df_e": df_e, "te": te, "ind": ind, "grp": group(ind, df_e, swc, a, b)}


def render_comparison(res: pd.DataFrame, all_shoes: list, color_fn, meta: dict | None = None):
    if len(all_shoes) < 2:
        st.info("Serve almeno due scarpe per il confronto.")
        return

    c = st.columns(2)
    a = c[0].selectbox("Scarpa di riferimento (A)", all_shoes, index=0, key="ss_a")
    b = c[1].selectbox("Scarpa a confronto (B)", [x for x in all_shoes if x != a], key="ss_b")
    st.caption("Valori negativi = B più economica di A.")

    prepared = {lab: prepare(res, col) for lab, col in COMPARE_METRICS.items()}
    for lab in prepared:
        prepared[lab] = prepared[lab][prepared[lab]["Scarpa"].isin([a, b])]
    levels = sorted(next(iter(prepared.values()))["Livello"].unique())
    summary = []
    report = []

    for lev in levels:
        name = pace_name(lev)
        st.markdown(f"### {name}")

        # soglia di differenza rilevante (Hopkins) calcolata sull'economia, applicata a entrambe le variabili
        hop = hopkins_swc(prepared["Economia (mL/kg/km)"], lev)
        sc = st.columns([1, 3])
        swc = sc[0].number_input(
            f"Soglia rilevante {name} (%)", min_value=0.0, max_value=20.0,
            value=float(round(hop["swc"], 2)) if np.isfinite(hop["swc"]) else 1.0, step=0.1,
            key=f"ss_swc_{lev}_{hop['swc']:.4f}",
        )
        if np.isfinite(hop["swc"]):
            sc[1].caption(
                f"Hopkins: 0,2 × DS tra atleti dell'economia = 0,2 × {hop['sd']:.1f}% = "
                f"**{hop['swc']:.2f}%** ({hop['k']} atleti). Applicata a economia e costo; "
                "puoi arrotondarla o modificarla."
            )
        else:
            sc[1].caption("Servono almeno 2 atleti per calcolare la soglia di Hopkins: valore di default 1%.")
        results = {}
        for lab, col in COMPARE_METRICS.items():
            r = _analyse(prepared[lab], lev, col, a, b, swc)
            if r is None:
                st.warning(f"{name} · {lab}: servono prove doppie con entrambe le scarpe.")
                continue
            results[lab] = r
            summary.append(lab)

        if not results:
            continue
        report.append({"name": name, "swc": swc, "hop": hop, "results": results})

        # rumore di misura
        st.info("\n\n".join(noise_text(lab, r) for lab, r in results.items()))

        # per singolo atleta: una tabella con entrambe le variabili
        st.markdown("**Per singolo atleta**")
        st.caption(f":blue-background[**Test t** — {Q_T}]")
        itab = individual_table(results, a, b)
        st.dataframe(style_tests(itab), width="stretch", hide_index=True)

        # gruppo
        st.markdown("**Tutti gli atleti**")
        st.caption(TESTS_LEGEND)
        st.dataframe(style_tests(group_table(results)), width="stretch", hide_index=True)

        for lab, r in results.items():
            _diff_chart(r["ind"], r["grp"], swc, a, b, all_shoes, color_fn,
                        title=f"{name} · {lab}", key=f"ss_diff_{lev}_{lab}")

    if not summary:
        return

    with st.expander("Come viene calcolata la statistica", expanded=False):
        st.markdown(method_text(a, b))

    # ------------------------------------------------ export PDF
    st.markdown("#### Esporta")
    try:
        pdf = build_pdf(report, res, a, b, all_shoes, color_fn, meta or {})
    except ImportError:
        st.info("Per l'export PDF installa reportlab: `uv add reportlab`.")
        return
    st.download_button(
        "Scarica report PDF", pdf, file_name=f"confronto_scarpe_{b}_vs_{a}.pdf",
        mime="application/pdf", key="ss_pdf",
    )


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
        lev_map = pace_levels({0: tr["speed"].tolist()})[0]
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
                    annotation_text=f"#{r['seg']} {shoe} {pace_name(lev_map[r['speed']])}",
                    annotation_position="top left",
                )
            fig.update_layout(
                height=380, margin=dict(l=10, r=10, t=30, b=10), showlegend=False,
                xaxis_title="Tempo dal via (min)", yaxis_title=VAR_LABELS[var],
            )
            st.plotly_chart(fig, width="stretch", key=f"se_{tok}_fig_full")

            hdr = st.columns([1, 2, 1, 1, 2, 1])
            for c, h in zip(hdr, ["Prova", "Inizio – fine", "Passi", "Andatura", "Scarpa", "Includi"]):
                c.markdown(f"**{h}**")
            for _, r in tr.iterrows():
                c = st.columns([1, 2, 1, 1, 2, 1])
                c[0].write(f"#{r['seg']}")
                c[1].write(f"{r['start']} – {r['end']}")
                c[2].write(int(r["n_steps"]))
                c[3].write(f"{pace_name(lev_map[r['speed']])} · {r['speed']:g} km/h")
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
                with st.expander(f"Prova #{r['seg']} — scarpa {shoe}, {pace_name(lev_map[r['speed']])} "
                                 f"{r['speed']:g} km/h, "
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
    for i_sp, (sp, col) in enumerate(zip(speeds, cols)):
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
            title=f"{pace_name(i_sp + 1)} · {sp:g} km/h", height=360, margin=dict(l=10, r=10, t=40, b=10),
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
            "Economia (mL/kg/km)": k["VO2Kg"].mean() / (x["speed"] / 60),
            "Costo (kcal/kg/min)": (e_kj_min / 4.184) / mass,
        })
    res = (
        pd.DataFrame(out)
        .sort_values(["Atleta", "Velocità (km/h)", "Scarpa", "Ripetizione"])
        .reset_index(drop=True)
    )
    res.insert(3, "Andatura", res.groupby("Atleta")["Velocità (km/h)"]
               .rank(method="dense").astype(int).map(pace_name))
    if (res["RQ"] > 1.0).any():
        st.warning("Alcune prove hanno RQ medio > 1: il costo lì è poco affidabile.")
    st.dataframe(res.round(3), width="stretch", hide_index=True)
    st.caption(
        "Economia = VO2 / velocità (mL/kg/km). Costo = spesa energetica da VO2 e VCO2 (Péronnet & Massicotte, 1991) / massa (kcal/kg/min). "
        "Pendenza VO2 vicina a zero = steady state raggiunto."
    )
    st.download_button(
        "Scarica CSV", res.to_csv(index=False, sep=";", decimal=",").encode("utf-8"),
        file_name=f"economia_scarpe_taglio_{trim_s}s.csv", mime="text/csv", key="se_dl",
    )

    # ------------------------------------------------ 4. confronto tra scarpe
    st.subheader("4. Confronto tra scarpe")
    render_comparison(res, all_shoes, _shoe_color, meta={
        "trim_s": trim_s, "tests": [(t["athlete"], t["date"], t["mass"]) for t in tests],
    })


if __name__ == "__main__":
    st.set_page_config(page_title="Economia scarpe", layout="wide")
    render()
