"""
Brain shift W-Net on ReMIND: results dashboard and live model demo.
Run locally:  streamlit run demo/streamlit_app.py
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import json
import streamlit as st
import streamlit.components.v1 as components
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
DASH_HEIGHT = 1500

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


def dash_data(pts, stats, orig):
    pts = pts.sort_values(["model", "patient"])
    ids = list(pts[pts.model == "Base"].patient)
    models = {}
    for m in ORDER:
        d = pts[pts.model == m].set_index("patient").loc[ids]
        models[m] = {}
        for p in ["TC", "MSP"]:
            pre, post, poc = d[f"pMR_TRE_{p}"], d[f"uMR_TRE_{p}"], d[f"POC_{p}"]
            s = stats[(stats.model == m) & (stats.position == p)]
            pv = s.p_vs_baseline.iloc[0] if len(s) else np.nan
            models[m][p] = dict(
                pre=round(float(pre.mean()), 2), post=round(float(post.mean()), 2), imp=int((post < pre).sum()),
                poc=round(float(poc.median()), 1),
                q=[round(float(x), 1) for x in np.percentile(poc.clip(lower=-150), [5, 25, 50, 75, 95])],
                folds=[round(float(d[d.fold == k][f"uMR_TRE_{p}"].mean()), 2) for k in range(5)],
                pts=[[round(float(a), 1), round(float(u), 1)] for a, u in zip(pre, post)],
                pv="n/a" if pd.isna(pv) else f"{pv:.2f}")
    o = orig.set_index("position")
    B, N = models["Base"], models["N2"]
    rows = [
        ["TC shift to error", f"{o.loc['TC', 'pmr_mean']} to {o.loc['TC', 'umr_mean']} mm",
         f"{B['TC']['pre']:.2f} to {B['TC']['post']:.2f} mm", f"{N['TC']['pre']:.2f} to {N['TC']['post']:.2f} mm"],
        ["MSP shift to error", f"{o.loc['MSP', 'pmr_mean']} to {o.loc['MSP', 'umr_mean']} mm",
         f"{B['MSP']['pre']:.2f} to {B['MSP']['post']:.2f} mm", f"{N['MSP']['pre']:.2f} to {N['MSP']['post']:.2f} mm"],
        ["Improved at MSP", f"{o.loc['MSP', 'improved']} of {o.loc['MSP', 'patients']}", f"{B['MSP']['imp']} of 99", f"{N['MSP']['imp']} of 99"],
        ["Median POC at MSP", f"{o.loc['MSP', 'median_poc']} %", f"{B['MSP']['poc']} %", f"{N['MSP']['poc']} %"],
    ]
    return dict(models=models, patients=ids, paper=dict(n=int(o.loc["TC", "patients"]), rows=rows))


@st.cache_data
def dashboard_html():
    pts, stats, orig, unc = load_tables()
    data = json.dumps(dash_data(pts, stats, orig), separators=(",", ":"))
    return (HERE / "dashboard.html").read_text().replace("__DATA__", data)


def dashboard():
    if hasattr(st, "iframe"):
        st.iframe(dashboard_html(), height="content")
    else:
        components.html(dashboard_html(), height=DASH_HEIGHT, scrolling=True)
    pts, *_ = load_tables()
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
    st.caption("Give the model a patient and see how far it thinks the brain moved during surgery. "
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
NAV_ICON = {
    "overview": '<rect x="1.5" y="1.5" width="5" height="5" rx="1" fill="none" stroke="C" stroke-width="1.5"/><rect x="9.5" y="1.5" width="5" height="5" rx="1" fill="none" stroke="C" stroke-width="1.5"/><rect x="1.5" y="9.5" width="5" height="5" rx="1" fill="none" stroke="C" stroke-width="1.5"/><rect x="9.5" y="9.5" width="5" height="5" rx="1" fill="none" stroke="C" stroke-width="1.5"/>',
    "patients": '<circle cx="4" cy="11" r="1.5" fill="C"/><circle cx="8" cy="6" r="1.5" fill="C"/><circle cx="12" cy="9" r="1.5" fill="C"/><path d="M1.5 14.5h13" stroke="C" stroke-width="1.5"/>',
    "folds": '<path d="M2 2v12h12" fill="none" stroke="C" stroke-width="1.5"/><path d="M5 10V7M8 10V4M11 10V6" stroke="C" stroke-width="1.5"/>',
    "lab": '<circle cx="8" cy="8" r="6.25" fill="none" stroke="C" stroke-width="1.5"/><path d="M6.5 5.5l4 2.5-4 2.5z" fill="C"/>',
    "about": '<path d="M3.5 1.5h6l3 3v10h-9z" fill="none" stroke="C" stroke-width="1.5" stroke-linejoin="round"/><path d="M5.5 8h5M5.5 11h5" stroke="C" stroke-width="1.5"/>',
}
NAV = [("overview", "Overview"), ("patients", "Per patient"), ("folds", "Cross validation"), ("lab", "Live model"), ("about", "About")]

html(CSS + f"""<style>
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.6rem !important; }}
section[data-testid="stSidebar"] > div {{ padding-top: .6rem; }}
.bs-nav a {{ display: flex; gap: 10px; align-items: center; color: #B7BFD0; text-decoration: none; padding: 10px 12px; border-radius: 8px; font-size: 14px; margin-bottom: 4px; }}
.bs-nav a:hover {{ background: {SUBTLE}; color: {TEXT}; }}
.bs-nav a.on {{ background: {SUBTLE}; color: {TEXT}; }}
.bs-nav-title {{ color: {MUTED}; font-size: 11px; font-weight: 600; letter-spacing: .08em; padding: 0 10px 6px; }}
iframe {{ border: 0; }}
</style>""")

with st.sidebar:
    nav = ""
    for key, label in NAV:
        on = key == "overview"
        icon = NAV_ICON[key].replace("C", BLUE if on else MUTED)
        target = "#lab" if key == "lab" else "#about" if key == "about" else "#overview"
        nav += f'<a class="{"on" if on else ""}" href="{target}" target="_self"><svg width="16" height="16" viewBox="0 0 16 16">{icon}</svg>{label}</a>'
    html(f"""<div class="bs-side-brand" style="margin-bottom:24px"><div class="bs-logo"><svg width="18" height="18" viewBox="0 0 18 18"><path d="M2 9h3l2-5 4 10 2-5h3" fill="none" stroke="{BG}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg></div>
<div><div style="font-weight:600;color:{TEXT};font-size:15px">BrainShift</div><div style="color:{MUTED};font-size:12px">W-Net on ReMIND</div></div></div>
<div class="bs-nav-title">ANALYSIS</div><div class="bs-nav">{nav}</div>
<div class="bs-side-info" style="margin-top:28px"><b style="color:{TEXT};font-size:13px">Dataset</b><br>ReMIND, TCIA (CC BY 4.0)<br>99 patients · 5 fold CV<br>192³ grid · 1 mm</div>
<div class="bs-small" style="margin-top:20px">Syeda Misbah, Urooj Fatima · FAST NUCES Karachi<br><a href="https://github.com/brainshift-remind/brainshift-wnet-remind" style="color:#8AB4FF">GitHub repository</a></div>""")

html('<span id="overview"></span>')
dashboard()

html('<span id="lab"></span>')
with st.container(border=True):
    html('<div class="bs-h2">Live model</div><div class="bs-note">Run W-Net on a new MRI and see where the brain will move</div>')
    model_tab()

html('<span id="about"></span>')
with st.expander("About this project"):
    st.markdown("""
**The problem.** During brain surgery the brain moves once the skull is opened and the tumor is removed, so the
navigation system, which still shows the MRI from before surgery, points to the wrong place (the *brain shift*).

**What the model does.** The W-Net looks only at the preop MRI (13 channels at 64³) and predicts a 3D shift field:
how far and in which direction each point will move. The preop MRI is moved with this field to give an updated MRI (uMR).

**Measures.** *Actual shift (pMR TRE)* is the navigation error with the old MRI. *Residual error (uMR TRE)* is the error
left with the updated MRI. *POC* is the share of the shift corrected. TC is the tumor center, MSP the point that moved most.

**Extensions.** Ext. 1 adds the expected cavity and ventricles as inputs. Ext. 2 pretrains on synthetic shift fields and
mirrored patients. Ext. 3 uses Monte Carlo dropout to give an uncertainty.

**Data.** ReMIND (TCIA), CC BY 4.0. Based on Shimamoto et al. (2023).
""")
html(f'<div class="bs-small" style="display:flex;justify-content:space-between;flex-wrap:wrap;margin-top:12px"><span>Syeda Misbah, Urooj Fatima · FAST NUCES Karachi</span><a href="https://github.com/brainshift-remind/brainshift-wnet-remind" style="color:#8AB4FF">github.com/brainshift-remind/brainshift-wnet-remind</a></div>')
