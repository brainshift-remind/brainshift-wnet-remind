"""
Brain shift W-Net on ReMIND: results dashboard and live model demo.
Run locally:  streamlit run demo/streamlit_app.py
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import core

HERE = Path(__file__).parent
DATA = HERE / "data"
st.set_page_config(page_title="BrainShift W-Net on ReMIND", page_icon="🧠", layout="wide",
                   initial_sidebar_state="expanded")

ORDER = ["Base", "N1", "N2", "N3"]
NAMES = {"Base": "Baseline W-Net", "N1": "Resection aware", "N2": "Synthetic pretraining", "N3": "MC dropout"}
SHORT = {"Base": "Baseline", "N1": "Ext. 1", "N2": "Ext. 2", "N3": "Ext. 3"}
POS = {"TC": "Tumor center", "MSP": "Max shift point"}

BG, PANEL, BORDER, SUBTLE = "#0E1117", "#12161F", "#222938", "#1A2030"
TEXT, MUTED, BLUE, AMBER, TEAL = "#E8ECF4", "#8A93A6", "#4C8DFF", "#F0A030", "#3CC6B0"

plt.rcParams.update({"figure.facecolor": PANEL, "axes.facecolor": PANEL, "text.color": TEXT,
                     "axes.titlecolor": TEXT, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})

CSS = f"""
<style>
.stApp {{ background: {BG}; }}
section[data-testid="stSidebar"] {{ background: {PANEL}; border-right: 1px solid {BORDER}; }}
.block-container {{ padding-top: 4rem; max-width: 1400px; }}
.bs-crumb {{ color: {MUTED}; font-size: 13px; margin-bottom: 2px; }}
.bs-title {{ font-size: 28px; font-weight: 600; color: {TEXT}; margin: 0 0 6px; letter-spacing: -.01em; }}
.bs-card {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 12px; padding: 18px 20px; height: 100%; }}
.bs-card-label {{ color: {MUTED}; font-size: 13px; }}
.bs-card-value {{ font-size: 30px; font-weight: 600; color: {TEXT}; margin: 8px 0; font-variant-numeric: tabular-nums; }}
.bs-card-value span {{ font-size: 14px; color: {MUTED}; font-weight: 500; margin-left: 4px; }}
.bs-card-sub {{ color: {MUTED}; font-size: 12px; display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }}
.bs-badge {{ white-space: nowrap; padding: 2px 8px; border-radius: 6px; font-weight: 600; font-size: 12px; }}
.bs-good {{ background: rgba(60,198,176,.15); color: #5FE0C8; }}
.bs-warn {{ background: rgba(240,160,48,.15); color: #F5B95A; }}
.bs-flat {{ background: {SUBTLE}; color: #B7BFD0; }}
.bs-h2 {{ font-size: 16px; font-weight: 600; color: {TEXT}; margin: 0; }}
.bs-note {{ color: {MUTED}; font-size: 13px; margin: 2px 0 8px; }}
.bs-rank {{ margin-bottom: 14px; }}
.bs-rank-top {{ display: flex; justify-content: space-between; font-size: 13px; color: #B7BFD0; }}
.bs-rank-top b {{ color: {TEXT}; }}
.bs-track {{ height: 8px; background: {SUBTLE}; border-radius: 4px; margin: 6px 0 4px; }}
.bs-fill {{ height: 100%; border-radius: 4px; }}
.bs-small {{ color: {MUTED}; font-size: 12px; }}
.bs-table {{ width: 100%; border-collapse: collapse; font-size: 13px; color: {TEXT}; }}
.bs-table th {{ color: {MUTED}; font-weight: 500; text-align: left; padding: 10px 12px; border-bottom: 1px solid {BORDER}; }}
.bs-table td {{ padding: 10px 12px; border-bottom: 1px solid {SUBTLE}; }}
.bs-side-brand {{ display: flex; gap: 10px; align-items: center; margin-bottom: 8px; }}
.bs-logo {{ width: 34px; height: 34px; border-radius: 8px; background: {BLUE}; display: flex; align-items: center; justify-content: center; }}
.bs-side-info {{ background: {BG}; border: 1px solid {BORDER}; border-radius: 10px; padding: 14px; font-size: 12px; color: {MUTED}; line-height: 1.8; }}
.bs-side-nav a {{ display: block; color: #B7BFD0; text-decoration: none; padding: 8px 10px; border-radius: 8px; font-size: 14px; }}
.bs-side-nav a:hover {{ background: {SUBTLE}; color: {TEXT}; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ background: {PANEL}; border-color: {BORDER} !important; border-radius: 12px; }}
</style>
"""


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def chart_layout(fig, h):
    fig.update_layout(height=h, paper_bgcolor=PANEL, plot_bgcolor=PANEL, font=dict(color=MUTED, family="Inter, sans-serif", size=12),
                      margin=dict(l=50, r=20, t=10, b=40), showlegend=False,
                      hoverlabel=dict(bgcolor="#1A2030", bordercolor=BORDER, font_color=TEXT))
    fig.update_xaxes(gridcolor=SUBTLE, zerolinecolor=BORDER, linecolor=BORDER)
    fig.update_yaxes(gridcolor=SUBTLE, zerolinecolor=BORDER, linecolor=BORDER)
    return fig


# ================================================================ data
@st.cache_data
def load_tables():
    pts = pd.read_csv(DATA / "patient_results.csv")
    stats = pd.read_csv(DATA / "model_statistics.csv")
    orig = pd.read_csv(DATA / "original_study.csv")
    unc = pd.read_csv(DATA / "uncertainty_summary.csv")
    folds = pd.read_csv(DATA / "fold_map.csv").set_index("patient")["fold"]
    pts["fold"] = pts.patient.map(folds)
    return pts, stats, orig, unc


def summary(pts, stats, pos):
    rows = {}
    for m in ORDER:
        d = pts[pts.model == m]
        s = stats[(stats.model == m) & (stats.position == pos)]
        pre, post = d[f"pMR_TRE_{pos}"], d[f"uMR_TRE_{pos}"]
        rows[m] = dict(pre=pre.mean(), post=post.mean(), imp=int((post < pre).sum()), n=len(d),
                       poc=d[f"POC_{pos}"].median(), q1=d[f"POC_{pos}"].quantile(.25), q3=d[f"POC_{pos}"].quantile(.75),
                       pv=s.p_vs_baseline.iloc[0] if len(s) else np.nan, wil=s.wilcoxon_p.iloc[0] if len(s) else np.nan)
    return rows


def fmt_p(p):
    if pd.isna(p):
        return "n/a"
    return "<0.0001" if p < 1e-4 else f"{p:.2f}"


# ================================================================ dashboard sections
def kpi_cards(S, m):
    c, b = S[m], S["Base"]
    dB = c["post"] - b["post"]
    cards = [
        ("Mean residual error", f"{c['post']:.2f}", "mm", f"-{c['pre'] - c['post']:.2f} mm", "bs-good",
         f"from {c['pre']:.2f} mm"),
        ("Change vs baseline", f"{dB:+.2f}", "mm", "reference" if m == "Base" else f"p = {fmt_p(c['pv'])}",
         "bs-flat" if m == "Base" else ("bs-good" if dB < 0 else "bs-warn"), "baseline model" if m == "Base" else "paired Wilcoxon"),
        ("Patients improved", f"{c['imp']}", f"of {c['n']}", f"{round(100 * c['imp'] / c['n'])}%", "bs-good", "error went down"),
        ("Median correction", f"{c['poc']:.1f}", "%", f"IQR {c['q1']:.0f} to {c['q3']:.0f}", "bs-flat", "POC per patient"),
    ]
    cols = st.columns(4)
    for col, (label, val, unit, badge, cls, sub) in zip(cols, cards):
        col.markdown(f"""<div class="bs-card"><div class="bs-card-label">{label}</div>
<div class="bs-card-value">{val}<span>{unit}</span></div>
<div class="bs-card-sub"><span class="bs-badge {cls}">{badge}</span>{sub}</div></div>""", unsafe_allow_html=True)


def scatter(pts, m, pos):
    d = pts[pts.model == m]
    x, y = d[f"pMR_TRE_{pos}"], d[f"uMR_TRE_{pos}"]
    ok = y < x
    lim = float(max(x.max(), y.max()) * 1.05)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines", line=dict(color="#5A6478", dash="dash"), hoverinfo="skip", showlegend=False))
    for mask, col, name in [(ok, BLUE, "Corrected"), (~ok, AMBER, "Got worse")]:
        dd = d[mask]
        fig.add_trace(go.Scatter(
            x=dd[f"pMR_TRE_{pos}"], y=dd[f"uMR_TRE_{pos}"], mode="markers", name=name,
            marker=dict(color=col, size=9, opacity=.85, line=dict(width=0)),
            customdata=np.stack([dd.patient, dd[f"POC_{pos}"].round(1)], axis=1),
            hovertemplate="<b>%{customdata[0]}</b><br>Actual shift %{x:.2f} mm<br>Residual error %{y:.2f} mm<br>POC %{customdata[1]}%<extra></extra>"))
    chart_layout(fig, 380)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.08, x=1, xanchor="right", font=dict(color=MUTED)))
    fig.update_xaxes(title="Actual shift, pMR TRE (mm)", range=[0, lim])
    fig.update_yaxes(title="Residual error (mm)", range=[0, lim])
    return fig


def ranking(S, m, pos):
    out = f'<div class="bs-h2">Model ranking</div><div class="bs-note">Mean residual error at {POS[pos].lower()}</div>'
    for i, k in enumerate(sorted(ORDER, key=lambda k: S[k]["post"])):
        r = S[k]
        on = k == m
        name = f"<b>{i + 1}. {NAMES[k]}</b>" if on else f"{i + 1}. {NAMES[k]}"
        pv = "n/a" if k == "Base" else fmt_p(r["pv"])
        out += f"""<div class="bs-rank"><div class="bs-rank-top"><span>{name}</span><b>{r['post']:.2f} mm</b></div>
<div class="bs-track"><div class="bs-fill" style="width:{100 * r['post'] / r['pre']:.1f}%;background:{BLUE if on else '#3A4458'}"></div></div>
<div class="bs-small">{r['imp']} of {r['n']} improved · p vs baseline {pv}</div></div>"""
    out += f'<div class="bs-small" style="border-top:1px solid {BORDER};padding-top:10px">Shift before correction: {S["Base"]["pre"]:.2f} mm</div>'
    html(out)


def poc_box(pts, m, pos):
    fig = go.Figure()
    for k in ORDER[::-1]:
        d = pts[pts.model == k]
        col = BLUE if k == m else "#5A6478"
        fig.add_trace(go.Box(x=d[f"POC_{pos}"].clip(lower=-150), y=[SHORT[k]] * len(d), name=SHORT[k], orientation="h",
                             marker=dict(color=col, size=5, opacity=.6), line=dict(color=col), fillcolor="rgba(76,141,255,.25)" if k == m else "rgba(90,100,120,.2)",
                             boxpoints="all", jitter=.4, pointpos=0, customdata=d.patient,
                             hovertemplate="<b>%{customdata}</b><br>POC %{x:.1f}%<extra></extra>"))
    fig.add_vline(x=0, line=dict(color="#5A6478", dash="dash"))
    chart_layout(fig, 300)
    fig.update_xaxes(title="Percentage of correction (%)", range=[-155, 100], ticksuffix="%")
    return fig


def fold_heatmap(pts, m, pos):
    z = [[pts[(pts.model == k) & (pts.fold == f)][f"uMR_TRE_{pos}"].mean() for f in range(5)] for k in ORDER]
    fig = go.Figure(go.Heatmap(z=z, x=[f"Fold {f + 1}" for f in range(5)], y=[SHORT[k] for k in ORDER],
                               colorscale=[[0, BLUE], [1, "#1A2238"]], showscale=False,
                               text=[[f"{v:.2f}" for v in r] for r in z], texttemplate="%{text}",
                               textfont=dict(color=TEXT, size=13), xgap=4, ygap=4,
                               hovertemplate="%{y}, %{x}<br>%{z:.2f} mm<extra></extra>"))
    chart_layout(fig, 300)
    fig.update_yaxes(autorange="reversed", gridcolor=PANEL)
    fig.update_xaxes(gridcolor=PANEL, side="top")
    k = ORDER.index(m)
    fig.add_shape(type="rect", x0=-.5, x1=4.5, y0=k - .5, y1=k + .5, line=dict(color="#8AB4FF", width=1.5))
    return fig


def uncertainty_chart(pts, unc):
    d = pts[(pts.model == "N3") & pts.unc_TC.notna()]
    fig = go.Figure(go.Scatter(x=d.unc_TC, y=d.uMR_TRE_TC, mode="markers", marker=dict(color=TEAL, size=8, opacity=.8),
                               customdata=d.patient, hovertemplate="<b>%{customdata}</b><br>Uncertainty %{x:.2f} mm<br>Error %{y:.2f} mm<extra></extra>"))
    chart_layout(fig, 300)
    fig.update_xaxes(title="MC dropout uncertainty at tumor center (mm)")
    fig.update_yaxes(title="Residual error (mm)")
    return fig


def paper_table(pts, orig):
    o = orig.set_index("position")
    def mm(m, p):
        d = pts[pts.model == m]
        return f"{d[f'pMR_TRE_{p}'].mean():.2f} to {d[f'uMR_TRE_{p}'].mean():.2f} mm"
    def imp(m, p):
        d = pts[pts.model == m]
        return f"{int((d[f'uMR_TRE_{p}'] < d[f'pMR_TRE_{p}']).sum())} of {len(d)}"
    def poc(m, p):
        return f"{pts[pts.model == m][f'POC_{p}'].median():.1f} %"
    rows = [
        ("TC shift to error", f"{o.loc['TC', 'pmr_mean']} to {o.loc['TC', 'umr_mean']} mm", mm("Base", "TC"), mm("N2", "TC")),
        ("MSP shift to error", f"{o.loc['MSP', 'pmr_mean']} to {o.loc['MSP', 'umr_mean']} mm", mm("Base", "MSP"), mm("N2", "MSP")),
        ("Improved at MSP", f"{o.loc['MSP', 'improved']} of {o.loc['MSP', 'patients']}", imp("Base", "MSP"), imp("N2", "MSP")),
        ("Median POC at MSP", f"{o.loc['MSP', 'median_poc']} %", poc("Base", "MSP"), poc("N2", "MSP")),
    ]
    body = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td><td>{d}</td></tr>" for a, b, c, d in rows)
    html(f"""<div style="overflow-x:auto"><table class="bs-table"><thead><tr><th>Measure</th><th>Original ({o.loc['TC', 'patients']} patients)</th>
<th>Our baseline (99)</th><th>Our best, Ext. 2 (99)</th></tr></thead><tbody>{body}</tbody></table></div>""")


def dashboard():
    pts, stats, orig, unc = load_tables()
    c1, c2 = st.columns([3, 2])
    with c1:
        html('<div class="bs-crumb">Overview / Model performance</div><div class="bs-title">Brain shift prediction results</div>')
    with c2:
        pos = st.segmented_control("Evaluation point", list(POS), default="MSP", format_func=POS.get, key="pos") or "MSP"
        m = st.segmented_control("Model", ORDER, default="N2", format_func=SHORT.get, key="model") or "N2"
    S = summary(pts, stats, pos)
    kpi_cards(S, m)
    st.write("")

    html('<span id="patients"></span>')
    a, b = st.columns([2, 1])
    with a:
        with st.container(border=True):
            html(f'<div class="bs-h2">Actual shift vs residual error</div><div class="bs-note">{NAMES[m]} · {POS[pos].lower()} · each dot is one patient, dashed line = no correction</div>')
            st.plotly_chart(scatter(pts, m, pos), width="stretch", config={"displayModeBar": False})
    with b:
        with st.container(border=True):
            ranking(S, m, pos)

    html('<span id="folds"></span>')
    a, b = st.columns([3, 2])
    with a:
        with st.container(border=True):
            html('<div class="bs-h2">Percentage of correction (POC)</div><div class="bs-note">Box = middle 50% of patients, dots = every patient. Below 0 the model made it worse (clipped at -150%).</div>')
            st.plotly_chart(poc_box(pts, m, pos), width="stretch", config={"displayModeBar": False})
    with b:
        with st.container(border=True):
            html(f'<div class="bs-h2">Error per fold</div><div class="bs-note">Mean residual error (mm) at {POS[pos].lower()}, brighter = lower</div>')
            st.plotly_chart(fold_heatmap(pts, m, pos), width="stretch", config={"displayModeBar": False})

    a, b = st.columns([3, 2])
    with a:
        with st.container(border=True):
            html('<div class="bs-h2">Does Ext. 3 know when it is wrong?</div><div class="bs-note">MC dropout uncertainty against the error, at the tumor center</div>')
            st.plotly_chart(uncertainty_chart(pts, unc), width="stretch", config={"displayModeBar": False})
    with b:
        u = unc.set_index("analysis")
        with st.container(border=True):
            html(f"""<div class="bs-h2">Uncertainty correlation</div><div class="bs-note">Spearman rho, higher = uncertainty points to the error</div>
<div class="bs-card-label" style="margin-top:12px">Across patients, tumor center</div><div class="bs-card-value">{u.loc['TC', 'rho']:.3f}<span>p {u.loc['TC', 'p']:.4f}</span></div>
<div class="bs-card-label">Across patients, max shift point</div><div class="bs-card-value">{u.loc['MSP', 'rho']:.3f}<span>p {u.loc['MSP', 'p']:.3f}</span></div>
<div class="bs-card-label">Inside each brain, voxel level (median)</div><div class="bs-card-value">{u.loc['voxel', 'rho']:.3f}</div>""")

    html('<span id="paper"></span>')
    with st.container(border=True):
        html('<div class="bs-h2">Reproduction against the original study</div><div class="bs-note">Shimamoto et al. 2023 used MRI after dural opening. ReMIND has MRI after resection, so shifts are larger.</div>')
        paper_table(pts, orig)

    with st.expander("Per patient results (download)"):
        st.dataframe(pts, width="stretch", height=300)
        st.download_button("Download CSV", pts.to_csv(index=False), "patient_results.csv", "text/csv")


# ================================================================ model tab
def norm01(a, ref=None):
    ref = a if ref is None else ref
    return np.clip(a / (np.percentile(ref, 99.5) + 1e-6), 0, 1)


def take(vol, view, idx):
    if view == "Axial":
        return vol[idx]
    if view == "Coronal":
        return np.flipud(vol[:, idx, :])
    return np.flipud(vol[:, :, idx])


def image_figure(r, view, idx):
    p, u, i = r["p"], r["u"], r.get("i")
    P = norm01(take(p, view, idx)); U = norm01(take(u, view, idx), take(p, view, idx))
    zero = np.zeros_like(P)
    panels = [(P, "pMR (preop)", "gray")]
    if i is not None:
        I = norm01(take(i, view, idx))
        panels += [(I, "iMR (intraop, target)", "gray"), (U, "uMR (pMR moved by model)", "gray"),
                   (np.dstack([I, zero, P]), "Before: pMR blue, iMR red", None),
                   (np.dstack([I, zero, U]), "After: uMR blue, iMR red", None)]
    else:
        panels += [(U, "uMR (pMR moved by model)", "gray"),
                   (np.dstack([U, zero, P]), "pMR blue, uMR red", None)]
    idx64 = min(core.NET_SIZE - 1, int(round((idx + 0.5) / core.POOL_K - 0.5)))
    maps = [(r["pred_mag"], "Predicted shift (mm)")]
    if r.get("gt_mag") is not None:
        maps = [(r["gt_mag"], "Actual shift (mm)")] + maps + [(r["err"], "Error after correction (mm)")]
    if r.get("unc") is not None:
        maps.append((r["unc"], "Uncertainty (mm)"))
    n = max(len(panels), len(maps))
    fig, ax = plt.subplots(2, n, figsize=(3.2 * n, 6.6))
    ax = np.atleast_2d(ax)
    for a in ax.ravel():
        a.axis("off")
    for a, (im, t, cm) in zip(ax[0], panels):
        a.imshow(im, cmap=cm); a.set_title(t, fontsize=9)
    vmax = max(np.percentile(m, 99.5) for m, t in maps if "Uncertainty" not in t)
    for a, (m, t) in zip(ax[1], maps):
        hi = np.percentile(m, 99.5) if "Uncertainty" in t else vmax
        h = a.imshow(take(m, view, idx64), cmap="magma", vmin=0, vmax=max(hi, 1e-3))
        a.set_title(t, fontsize=9); fig.colorbar(h, ax=a, fraction=0.046, pad=0.02)
    fig.suptitle(f"{r['patient']} | {r['model']} | {view} slice {idx}", fontsize=11)
    fig.tight_layout()
    return fig


def run_model(d, model_name, mc):
    pred, unc, how = core.predict(d, model_name, mc)
    brain = core.preop_brain64(d["X"]).astype(np.float32)
    grid = core.load_grid(d)
    r = dict(patient=d["patient"], model=model_name, how=how, pred=pred,
             p=d["pT2"].astype(np.float32), u=core.warp_volume(d["pT2"], pred, grid),
             i=d["iT2"].astype(np.float32) if "iT2" in d else None,
             pred_mag=np.linalg.norm(pred, axis=0) * brain, unc=None if unc is None else unc * brain)
    if "Y" in d:
        Y = d["Y"].astype(np.float32)
        r["gt_mag"] = np.linalg.norm(Y, axis=0) * brain
        r["err"] = np.linalg.norm(pred - Y, axis=0) * brain
    return r


def save_upload(f, suffix):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(f.getbuffer()); tmp.close()
    return tmp.name


def get_case():
    src = st.radio("Input", ["Processed patient (.npz from Notebook 1)", "Raw MRI files (NIfTI)", "Example patient"],
                   horizontal=True)
    if src.startswith("Example"):
        ex = sorted((HERE / "examples").glob("*.npz")) if (HERE / "examples").exists() else []
        if not ex:
            st.info("No example patients yet. Put a few Notebook 1 `.npz` files in `demo/examples/` in the repo.")
            return None
        f = st.selectbox("Patient", ex, format_func=lambda x: x.stem)
        return ("npz", str(f))
    if src.startswith("Processed"):
        f = st.file_uploader("Patient .npz", type=["npz"])
        return ("npz", save_upload(f, ".npz")) if f else None
    st.caption("Give the preop T1 and T2, the tumor mask and, if you have it, the intraop T2 to compare with. "
               "Files: .nii or .nii.gz. Without a brain mask a rough one is made automatically (Notebook 1 used HD-BET).")
    c = st.columns(3)
    t1 = c[0].file_uploader("Preop T1", type=["nii", "gz"])
    t2 = c[1].file_uploader("Preop T2", type=["nii", "gz"])
    tum = c[2].file_uploader("Tumor mask", type=["nii", "gz"])
    c = st.columns(3)
    br = c[0].file_uploader("Brain mask (optional)", type=["nii", "gz"])
    imr = c[1].file_uploader("Intraop T2 (optional)", type=["nii", "gz"])
    with c[2]:
        tumor_on = st.radio("Masks drawn on", ["T1", "T2"], horizontal=True)
        reg = st.checkbox("Rigidly register preop to intraop", value=True,
                          help="Turn off if your files are already aligned to the intraop MRI.")
    if not (t1 and t2 and tum):
        return None
    sfx = lambda f: ".nii.gz" if f.name.endswith(".gz") else ".nii"
    return ("nifti", dict(t1_path=save_upload(t1, sfx(t1)), t2_path=save_upload(t2, sfx(t2)),
                          tumor_path=save_upload(tum, sfx(tum)),
                          brain_path=save_upload(br, sfx(br)) if br else None,
                          imr_path=save_upload(imr, sfx(imr)) if imr else None,
                          tumor_on=tumor_on, register=reg and imr is not None, name=t2.name.split(".")[0]))


def load_case(spec):
    kind, v = spec
    if kind == "npz":
        d = dict(np.load(v, allow_pickle=True))
        for k in ["X", "pT2", "origin", "tc"]:
            if k not in d:
                raise ValueError(f"This is not a Notebook 1 .npz file (missing {k}).")
        d["patient"] = str(d.get("patient", Path(v).stem))
        return d
    with st.status("Preparing the MRI", expanded=True) as s:
        args = {k: x for k, x in v.items() if k != "name"}
        d = core.case_from_nifti(**args, log=st.write)
        d["patient"] = v["name"]
        s.update(label="MRI ready", state="complete")
    return d


def model_tab():
    st.markdown("Give the model a patient and see how far it thinks the brain moved during surgery. "
                "For the 99 ReMIND patients the app uses the fold model that never saw that patient in training.")
    spec = get_case()
    c = st.columns([2, 1, 1])
    model_name = c[0].selectbox("Model", list(core.MODELS), index=2)
    mc = c[1].slider("MC samples (Ext. 3)", 5, 30, 10)
    go_btn = c[2].button("Run model", type="primary", disabled=spec is None, width="stretch")
    all_btn = c[2].button("Compare all 4 models", disabled=spec is None, width="stretch")

    if go_btn or all_btn:
        try:
            d = load_case(spec)
        except Exception as e:
            st.error(str(e)); return
        st.session_state["case"] = d
        with st.spinner("Running W-Net..."):
            if go_btn:
                st.session_state["result"] = run_model(d, model_name, mc)
                st.session_state.pop("all", None)
            else:
                st.session_state["all"] = {n: run_model(d, n, mc) for n in core.MODELS}
                st.session_state["result"] = st.session_state["all"][model_name]

    r, d = st.session_state.get("result"), st.session_state.get("case")
    if not r:
        return
    st.divider()
    pred = r["pred"]
    brain = core.preop_brain64(d["X"])
    mag = np.linalg.norm(pred, axis=0)
    tc_pred = float(np.linalg.norm(core.sample_field(pred, d["tc"])))
    st.markdown(f"**{r['patient']}** with **{r['model']}**, {r['how']}")
    c = st.columns(4)
    c[0].metric("Predicted shift at tumor center", f"{tc_pred:.2f} mm")
    c[1].metric("Largest predicted shift", f"{mag[brain].max():.2f} mm")
    c[2].metric("Mean predicted shift in brain", f"{mag[brain].mean():.2f} mm")
    c[3].metric("Folding", f"{core.folding_percent(pred, brain):.3f} %")
    if "Y" in d:
        st.dataframe(core.metrics(d, pred), hide_index=True, width="stretch")
    else:
        st.caption("No ground truth field in this input, so only the prediction is shown (no error).")

    c = st.columns([1, 3])
    view = c[0].radio("View", ["Axial", "Coronal", "Sagittal"], horizontal=False)
    axis = {"Axial": 0, "Coronal": 1, "Sagittal": 2}[view]
    idx = c[1].slider("Slice (starts at the tumor center)", 0, core.GRID_SIZE - 1,
                      int(round(float(d["tc"][axis]))), key=f"slice_{view}")
    st.pyplot(image_figure(r, view, idx), width="stretch")
    plt.close("all")

    if st.session_state.get("all"):
        st.subheader("All four models on this patient")
        rows = []
        for n, rr in st.session_state["all"].items():
            if "Y" in d:
                t = core.metrics(d, rr["pred"])
                for _, x in t.iterrows():
                    rows.append({"Model": n, "Position": x["Position"], "Actual shift (mm)": x["Actual shift pMR TRE (mm)"],
                                 "Residual error (mm)": x["Residual error uMR TRE (mm)"], "POC (%)": x["Correction POC (%)"]})
            else:
                rows.append({"Model": n, "Predicted shift at tumor center (mm)":
                             round(float(np.linalg.norm(core.sample_field(rr["pred"], d["tc"]))), 2)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        ref = d.get("iT2")
        p = d["pT2"].astype(np.float32)
        base = norm01(take(ref if ref is not None else p, view, idx))
        zero = np.zeros_like(base)
        fig, ax = plt.subplots(1, 5, figsize=(17, 3.8))
        ax[0].imshow(np.dstack([base, zero, norm01(take(p, view, idx))])); ax[0].set_title("No correction", fontsize=9)
        for a, (n, rr) in zip(ax[1:], st.session_state["all"].items()):
            a.imshow(np.dstack([base, zero, norm01(take(rr["u"], view, idx), take(p, view, idx))])); a.set_title(n, fontsize=9)
        for a in ax:
            a.axis("off")
        fig.suptitle("Blue = pMR or uMR, red = iMR. Purple means they overlap.", fontsize=10)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close("all")


# ================================================================ page
html(CSS)
with st.sidebar:
    html(f"""<div class="bs-side-brand"><div class="bs-logo"><svg width="18" height="18" viewBox="0 0 18 18"><path d="M2 9h3l2-5 4 10 2-5h3" fill="none" stroke="{BG}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg></div>
<div><div style="font-weight:600;color:{TEXT}">BrainShift</div><div style="color:{MUTED};font-size:12px">W-Net on ReMIND</div></div></div>""")
    page = st.radio("Section", ["📊 Overview", "🧠 Live model", "ℹ️ About"], label_visibility="collapsed")
    if page.endswith("Overview"):
        html('<div class="bs-side-nav"><a href="#patients">Per patient</a><a href="#folds">Cross validation</a><a href="#paper">Original study</a></div>')
    st.write("")
    html("""<div class="bs-side-info"><b style="color:#E8ECF4;font-size:13px">Dataset</b><br>ReMIND, TCIA (CC BY 4.0)<br>99 patients · 5 fold CV<br>192³ grid · 1 mm</div>""")
    st.write("")
    html(f'<div class="bs-small">Syeda Misbah, Urooj Fatima<br>FAST NUCES Karachi<br><a href="https://github.com/brainshift-remind/brainshift-wnet-remind" style="color:#8AB4FF">GitHub repository</a></div>')

if page.endswith("Overview"):
    dashboard()
elif page.endswith("Live model"):
    html('<div class="bs-crumb">Live model</div><div class="bs-title">Run W-Net on an MRI</div>')
    model_tab()
else:
    html('<div class="bs-crumb">About</div><div class="bs-title">How it works</div>')
    st.markdown("""
**The problem.** During brain surgery the brain moves once the skull is opened and the tumor is removed, so the
navigation system, which still shows the MRI from before surgery, points to the wrong place. This movement is the
*brain shift*.

**What the model does.** The W-Net looks only at the preop MRI (T1, T2, brain and tumor masks, 13 channels at 64³)
and predicts a 3D shift field: how far and in which direction each point of the brain will move. The preop MRI is
then moved with this field to give an updated MRI (uMR).

**How it is measured.** *Actual shift (pMR TRE)* is the navigation error if the old MRI is used. *Residual error
(uMR TRE)* is the error left with the updated MRI. *POC* is the share of the shift that was corrected. TC is the
tumor center, MSP the point that moved most.

**Extensions.** Ext. 1 adds the expected cavity and the ventricles as inputs and trains outside the cavity.
Ext. 2 pretrains on synthetic shift fields and mirrored patients. Ext. 3 uses Monte Carlo dropout to give an
uncertainty for each prediction.

**Data.** ReMIND (TCIA), CC BY 4.0. Based on Shimamoto et al. (2023).
""")
