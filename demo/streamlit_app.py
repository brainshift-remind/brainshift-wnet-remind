"""
Brain shift W-Net on ReMIND: results dashboard and live model demo.
Run locally:  streamlit run demo/streamlit_app.py
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import core

HERE = Path(__file__).parent
DATA = HERE / "data"
st.set_page_config(page_title="W-Net brain shift on ReMIND", page_icon="🧠", layout="wide")

ORDER = ["Base", "N1", "N2", "N3"]
NAMES = {"Base": "Baseline W-Net", "N1": "Ext. 1 Resection aware",
         "N2": "Ext. 2 Synthetic pretraining", "N3": "Ext. 3 MC dropout"}
SHORT = {"Base": "Baseline", "N1": "Ext. 1", "N2": "Ext. 2", "N3": "Ext. 3"}
COLORS = {"Base": "#5B6CC9", "N1": "#D9822B", "N2": "#2E9E6B", "N3": "#B5468B"}
POS = {"TC": "Tumor center", "MSP": "Max shift position", "MSPout": "Max shift outside tumor"}


# ================================================================ data
@st.cache_data
def load_tables():
    pts = pd.read_csv(DATA / "patient_results.csv")
    stats = pd.read_csv(DATA / "model_statistics.csv")
    orig = pd.read_csv(DATA / "original_study.csv")
    unc = pd.read_csv(DATA / "uncertainty_summary.csv")
    return pts, stats, orig, unc


@st.cache_data
def summary_table(pts, stats):
    base = pts[pts.model == "Base"].set_index("patient")
    rows = []
    for m in ORDER:
        d = pts[pts.model == m]
        row = {"key": m, "Model": NAMES[m], "n": len(d)}
        for p in ["TC", "MSP", "MSPout"]:
            row[f"{p} actual shift"] = d[f"pMR_TRE_{p}"].mean()
            row[f"{p} error"] = d[f"uMR_TRE_{p}"].mean()
            row[f"{p} improved"] = int((d[f"uMR_TRE_{p}"] < d[f"pMR_TRE_{p}"]).sum())
            row[f"{p} median POC"] = d[f"POC_{p}"].median()
            s = stats[(stats.model == m) & (stats.position == p)]
            row[f"{p} Wilcoxon p"] = s.wilcoxon_p.iloc[0] if len(s) else np.nan
            row[f"{p} p vs baseline"] = s.p_vs_baseline.iloc[0] if len(s) else np.nan
            if m != "Base":
                b = base.loc[d.patient, f"uMR_TRE_{p}"].values
                row[f"{p} better than baseline"] = int((d[f"uMR_TRE_{p}"].values < b).sum())
                row[f"{p} change vs baseline"] = float(np.mean(d[f"uMR_TRE_{p}"].values - b))
        row["Brain Dice"] = d.dice_brain_pred.mean() if d.dice_brain_pred.notna().any() else np.nan
        row["Folding %"] = d.folding_pred.mean() if d.folding_pred.notna().any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def fmt_p(p):
    if pd.isna(p):
        return "n/a"
    return "<0.0001" if p < 1e-4 else f"{p:.3f}"


# ================================================================ dashboard tab
def kpi_row(s, m):
    r = s[s.key == m].iloc[0]
    c = st.columns(4)
    c[0].metric("Error at tumor center", f"{r['TC error']:.2f} mm",
                f"{r['TC error'] - r['TC actual shift']:+.2f} mm vs actual shift", delta_color="inverse")
    c[1].metric("Error at max shift position", f"{r['MSP error']:.2f} mm",
                f"{r['MSP error'] - r['MSP actual shift']:+.2f} mm vs actual shift", delta_color="inverse")
    c[2].metric("Patients improved (MSP)", f"{r['MSP improved']} of {r['n']}", f"{r['TC improved']} at tumor center",
                delta_color="off")
    c[3].metric("Median correction (MSP)", f"{r['MSP median POC']:.1f} %", f"{r['TC median POC']:.1f} % at tumor center",
                delta_color="off")


def bar_chart(s):
    rows = []
    for _, r in s.iterrows():
        for p in ["TC", "MSP"]:
            rows.append({"Model": SHORT[r.key], "key": r.key, "Position": POS[p],
                         "Residual error (mm)": r[f"{p} error"], "Actual shift (mm)": r[f"{p} actual shift"]})
    df = pd.DataFrame(rows)
    fig = px.bar(df, x="Model", y="Residual error (mm)", color="key", facet_col="Position",
                 color_discrete_map=COLORS, text_auto=".2f", hover_data={"key": False, "Actual shift (mm)": ":.2f"})
    for i, p in enumerate(["TC", "MSP"]):
        fig.add_hline(y=s[f"{p} actual shift"].iloc[0], line_dash="dash", line_color="gray",
                      annotation_text="actual shift", col=i + 1, row=1)
    fig.update_layout(showlegend=False, height=380, margin=dict(t=40, b=10))
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    return fig


def scatter_chart(pts, m, p):
    d = pts[pts.model == m]
    lim = max(d[f"pMR_TRE_{p}"].max(), d[f"uMR_TRE_{p}"].max()) * 1.05
    fig = px.scatter(d, x=f"pMR_TRE_{p}", y=f"uMR_TRE_{p}", hover_name="patient",
                     hover_data={f"POC_{p}": ":.1f"}, color_discrete_sequence=[COLORS[m]],
                     labels={f"pMR_TRE_{p}": "Actual shift (mm)", f"uMR_TRE_{p}": "Residual error (mm)",
                             f"POC_{p}": "POC %"})
    fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines", line=dict(dash="dash", color="gray"),
                             name="no correction", hoverinfo="skip"))
    fig.update_layout(title=POS[p], height=380, showlegend=False, margin=dict(t=40, b=10))
    return fig


def poc_chart(pts, p, floor=-150):
    d = pts.copy()
    d["Model"] = d.model.map(SHORT)
    d["POC shown"] = d[f"POC_{p}"].clip(lower=floor)
    fig = px.strip(d, x="Model", y="POC shown", color="model", color_discrete_map=COLORS, hover_name="patient",
                   hover_data={f"POC_{p}": ":.1f", "model": False, "POC shown": False},
                   category_orders={"Model": [SHORT[m] for m in ORDER]},
                   labels={"POC shown": "Percentage of correction (%)", f"POC_{p}": "POC %"})
    med = d.groupby("model")[f"POC_{p}"].median()
    for m in ORDER:
        fig.add_trace(go.Scatter(x=[SHORT[m]], y=[med[m]], mode="markers+text", text=[f"median {med[m]:.1f}%"],
                                 textposition="middle right", marker=dict(symbol="line-ew-open", size=40,
                                 color="black", line=dict(width=3)), showlegend=False, hoverinfo="skip"))
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(showlegend=False, height=420, margin=dict(t=20, b=10),
                      yaxis=dict(range=[floor - 5, 102]))
    return fig


def vs_baseline_chart(pts, m, p):
    b = pts[pts.model == "Base"].set_index("patient")[f"uMR_TRE_{p}"]
    d = pts[pts.model == m].copy()
    d["change"] = d[f"uMR_TRE_{p}"].values - b.loc[d.patient].values
    d = d.sort_values("change")
    d["Result"] = np.where(d.change < 0, "better than baseline", "worse than baseline")
    fig = px.bar(d, x="patient", y="change", color="Result", hover_name="patient",
                 color_discrete_map={"better than baseline": "#2E9E6B", "worse than baseline": "#C8453B"},
                 labels={"change": "Error change vs baseline (mm)", "patient": ""})
    fig.update_layout(height=320, margin=dict(t=20, b=10), xaxis=dict(showticklabels=False),
                      legend=dict(orientation="h", y=1.1))
    return fig


def uncertainty_chart(pts, p):
    d = pts[(pts.model == "N3") & pts[f"unc_{p}"].notna()]
    fig = px.scatter(d, x=f"unc_{p}", y=f"uMR_TRE_{p}", hover_name="patient", trendline=None,
                     color_discrete_sequence=[COLORS["N3"]],
                     labels={f"unc_{p}": "MC dropout uncertainty (mm)", f"uMR_TRE_{p}": "Residual error (mm)"})
    fig.update_layout(title=POS[p], height=340, margin=dict(t=40, b=10))
    return fig


def dashboard_tab():
    pts, stats, orig, unc = load_tables()
    s = summary_table(pts, stats)
    best = s.loc[s["MSP error"].idxmin()]
    st.markdown(
        f"Across **{int(best.n)} ReMIND patients**, **{best.Model}** left the lowest error at the maximum shift "
        f"position: **{best['MSP error']:.2f} mm**, down from an actual shift of **{s['MSP actual shift'].iloc[0]:.2f} mm**. "
        "All four models use the same five cross validation folds. In ReMIND the intraoperative MRI was taken after "
        "resection, so the tumor center lies in a cavity.")

    m = st.radio("Model", ORDER, index=2, format_func=lambda k: NAMES[k], horizontal=True, key="dash_model")
    kpi_row(s, m)

    st.subheader("Mean residual error by model")
    st.caption("Bars: error left after correction. Dashed line: actual brain shift before correction. Lower is better.")
    st.plotly_chart(bar_chart(s), width="stretch")

    st.subheader(f"Actual shift against residual error, per patient ({NAMES[m]})")
    st.caption("Each dot is one patient. Below the dashed line the model corrected the shift, above it the error grew.")
    c1, c2 = st.columns(2)
    c1.plotly_chart(scatter_chart(pts, m, "TC"), width="stretch")
    c2.plotly_chart(scatter_chart(pts, m, "MSP"), width="stretch")

    p = st.radio("Position for the next charts", list(POS), index=1, format_func=POS.get, horizontal=True)
    st.subheader("Percentage of correction for every patient")
    st.caption("POC = (actual shift minus residual error) / actual shift. Values below -150% are drawn at -150%.")
    st.plotly_chart(poc_chart(pts, p), width="stretch")

    if m != "Base":
        r = s[s.key == m].iloc[0]
        st.subheader(f"{NAMES[m]} against the baseline, patient by patient")
        c = st.columns(3)
        c[0].metric("Patients better than baseline", f"{int(r[f'{p} better than baseline'])} of {int(r.n)}")
        c[1].metric("Mean change", f"{r[f'{p} change vs baseline']:+.2f} mm")
        c[2].metric("Paired Wilcoxon p", fmt_p(r[f"{p} p vs baseline"]))
        st.plotly_chart(vs_baseline_chart(pts, m, p), width="stretch")

    st.subheader("Does the Ext. 3 uncertainty point to the errors?")
    u = unc.set_index("analysis")
    c = st.columns(3)
    c[0].metric("Voxel level, median rho", f"{u.loc['voxel', 'rho']:.3f}")
    c[1].metric("Across patients at TC", f"rho {u.loc['TC', 'rho']:.3f}", f"p {u.loc['TC', 'p']:.4f}", delta_color="off")
    c[2].metric("Across patients at MSP", f"rho {u.loc['MSP', 'rho']:.3f}", f"p {u.loc['MSP', 'p']:.3f}", delta_color="off")
    c1, c2 = st.columns(2)
    c1.plotly_chart(uncertainty_chart(pts, "TC"), width="stretch")
    c2.plotly_chart(uncertainty_chart(pts, "MSP"), width="stretch")

    st.subheader("All models side by side")
    t = pd.DataFrame({
        "Model": s.Model,
        "TC error (mm)": s["TC error"].round(2), "TC improved": s["TC improved"],
        "TC median POC %": s["TC median POC"].round(1),
        "MSP error (mm)": s["MSP error"].round(2), "MSP improved": s["MSP improved"],
        "MSP median POC %": s["MSP median POC"].round(1),
        "MSP outside tumor POC %": s["MSPout median POC"].round(1),
        "p vs baseline TC": s["TC p vs baseline"].map(fmt_p), "p vs baseline MSP": s["MSP p vs baseline"].map(fmt_p),
        "Brain Dice": s["Brain Dice"].round(3), "Folding %": s["Folding %"].round(3)})
    st.dataframe(t, hide_index=True, width="stretch")

    st.subheader("Reproduction against the original study")
    st.caption("Shimamoto et al. (2023): 248 private patients, iMR after dural opening. "
               "This work: 99 ReMIND patients, iMR after resection.")
    b = s[s.key == "Base"].iloc[0]
    o = orig.set_index("position")
    rep = pd.DataFrame([
        ["Patients", int(o.loc["TC", "patients"]), int(b.n)],
        ["TC actual shift to error (mm)", f"{o.loc['TC', 'pmr_mean']} to {o.loc['TC', 'umr_mean']}",
         f"{b['TC actual shift']:.2f} to {b['TC error']:.2f}"],
        ["TC Wilcoxon p", o.loc["TC", "wilcoxon_p"], fmt_p(b["TC Wilcoxon p"])],
        ["TC improved", f"{o.loc['TC', 'improved']} of {o.loc['TC', 'patients']}", f"{b['TC improved']} of {b.n}"],
        ["MSP actual shift to error (mm)", f"{o.loc['MSP', 'pmr_mean']} to {o.loc['MSP', 'umr_mean']}",
         f"{b['MSP actual shift']:.2f} to {b['MSP error']:.2f}"],
        ["MSP Wilcoxon p", o.loc["MSP", "wilcoxon_p"], fmt_p(b["MSP Wilcoxon p"])],
        ["MSP improved", f"{o.loc['MSP', 'improved']} of {o.loc['MSP', 'patients']}", f"{b['MSP improved']} of {b.n}"],
        ["MSP median POC (%)", o.loc["MSP", "median_poc"], f"{b['MSP median POC']:.1f}"],
    ], columns=["Measure", "Original study", "This work (baseline)"]).astype(str)
    st.dataframe(rep, hide_index=True, width="stretch")

    figs = sorted(core.REPO.glob("figures/*.png"))
    if figs:
        with st.expander("Figures from the report"):
            cols = st.columns(2)
            for i, f in enumerate(figs):
                cols[i % 2].image(str(f), caption=f.stem, width="stretch")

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
st.title("W-Net brain shift prediction on ReMIND")
st.caption("Reproduction of Shimamoto et al. (2023) with three extensions. Syeda Misbah and Urooj Fatima, FAST NUCES Karachi. "
           "[GitHub](https://github.com/brainshift-remind/brainshift-wnet-remind)")
tab1, tab2, tab3 = st.tabs(["📊 Results dashboard", "🧠 Try the model", "ℹ️ About"])
with tab1:
    dashboard_tab()
with tab2:
    model_tab()
with tab3:
    st.markdown("""
**Pipeline.** Preop MRI (T1, T2) is rigidly aligned to the intraop MRI on a 192 mm cube (1 mm). Brain masks come from
HD-BET. The ground truth shift field is found with multiscale Demons. The W-Net (two 3 level U-Nets, 669,539
parameters) takes 13 channels at 64³ and predicts the 3D shift field. Evaluation uses 5 fold cross validation.

**Measures.** *Actual shift (pMR TRE)* is the ground truth movement at a point. *Residual error (uMR TRE)* is what is
left after the model's correction. *POC* is the percentage of the shift that was corrected. *TC* is the tumor center,
*MSP* the point of largest shift.

**Extensions.** Ext. 1 adds the expected cavity and the ventricles as inputs and trains only outside the cavity.
Ext. 2 pretrains on synthetic shift fields and mirrored patients. Ext. 3 uses Monte Carlo dropout to give an
uncertainty for each prediction.

**Data.** ReMIND (TCIA), CC BY 4.0.
""")
