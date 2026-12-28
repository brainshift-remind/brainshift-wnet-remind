"""Model, preprocessing and evaluation code for the Streamlit app (copied from the notebooks)."""
from pathlib import Path
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
import torch.nn as nn
from scipy import ndimage
from skimage.measure import block_reduce

torch.set_num_threads(max(1, torch.get_num_threads()))
HERE = Path(__file__).parent
REPO = HERE.parent
SEED = 42
LOWPASS_SIGMA, HIGHPASS_SIGMA = 4.0, 1.0
GRID_SIZE, NET_SIZE, POOL_K = 192, 64, 3
CAVITY_MARGIN_MM, VENT_EROSION_MM, VENT_PERCENTILE = 3, 10, 97
DROPOUT_P = 0.1

MODELS = {
    "Baseline W-Net": dict(key="Base", file="wnet_fold{k}.pt", in_ch=13, p=0.0),
    "Ext. 1 Resection aware": dict(key="N1", file="N1_fold{k}.pt", in_ch=15, p=0.0),
    "Ext. 2 Synthetic pretraining": dict(key="N2", file="N2_fold{k}.pt", in_ch=13, p=0.0),
    "Ext. 3 MC dropout": dict(key="N3", file="N3_fold{k}.pt", in_ch=13, p=DROPOUT_P),
}
FOLD_OF = dict(pd.read_csv(HERE / "data" / "fold_map.csv").values.tolist()) if (HERE / "data" / "fold_map.csv").exists() else {}


# ---------------------------------------------------------------- model
class ConvBlock(nn.Module):
    def __init__(self, in_ch, mid_ch, out_ch, dropout=0.0):
        super().__init__()
        layers = [nn.Conv3d(in_ch, mid_ch, 3, padding=1), nn.ReLU(inplace=True), nn.BatchNorm3d(mid_ch),
                  nn.Conv3d(mid_ch, out_ch, 3, padding=1), nn.ReLU(inplace=True), nn.BatchNorm3d(out_ch)]
        if dropout > 0:
            layers.append(nn.Dropout3d(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class WNet(nn.Module):
    def __init__(self, in_ch=13, out_ch=3, dropout=0.0):
        super().__init__()
        p = dropout
        self.avg, self.max = nn.AvgPool3d(2), nn.MaxPool3d(2)
        self.a_e1 = ConvBlock(in_ch, 8, 16, p)
        self.a_e2 = ConvBlock(16 + in_ch, 16, 32, p)
        self.a_e3 = ConvBlock(32 + in_ch, 32, 64, p)
        self.a_up3 = nn.ConvTranspose3d(64, 64, 2, stride=2)
        self.a_d2 = ConvBlock(64 + 32, 32, 32, p)
        self.a_up2 = nn.ConvTranspose3d(32, 32, 2, stride=2)
        self.a_d1 = ConvBlock(32 + 16, 16, 16, p)
        self.b_e1 = ConvBlock(16 + in_ch, 8, 16, p)
        self.b_e2 = ConvBlock(16 + 32, 16, 32, p)
        self.b_e3 = ConvBlock(32 + 64, 32, 64, p)
        self.b_up3 = nn.ConvTranspose3d(64, 64, 2, stride=2)
        self.b_d2 = ConvBlock(64 + 32, 32, 32, p)
        self.b_up2 = nn.ConvTranspose3d(32, 32, 2, stride=2)
        self.b_d1 = ConvBlock(32 + 16, 16, 16, p)
        self.head = nn.Conv3d(16, out_ch, 1)

    def forward(self, x):
        x2 = self.avg(x); x3 = self.avg(x2)
        a1 = self.a_e1(x)
        a2 = self.a_e2(torch.cat([self.max(a1), x2], 1))
        a3 = self.a_e3(torch.cat([self.max(a2), x3], 1))
        ad2 = self.a_d2(torch.cat([self.a_up3(a3), a2], 1))
        ad1 = self.a_d1(torch.cat([self.a_up2(ad2), a1], 1))
        b1 = self.b_e1(torch.cat([ad1, x], 1))
        b2 = self.b_e2(torch.cat([self.max(b1), ad2], 1))
        b3 = self.b_e3(torch.cat([self.max(b2), a3], 1))
        bd2 = self.b_d2(torch.cat([self.b_up3(b3), b2], 1))
        bd1 = self.b_d1(torch.cat([self.b_up2(bd2), b1], 1))
        return self.head(bd1)


_cache = {}


def find_weights(name):
    hits = sorted((HERE / "models").rglob(name)) if (HERE / "models").exists() else []
    hits = hits or sorted((REPO / "results").rglob(name)) or sorted(REPO.rglob(name))
    return hits[0] if hits else None


def load_model(model_name, fold):
    spec = MODELS[model_name]
    key = (spec["key"], fold)
    if key not in _cache:
        path = find_weights(spec["file"].format(k=fold))
        if path is None:
            raise ValueError(f"Model file {spec['file'].format(k=fold)} nahi mili. models folder check karein.")
        m = WNet(spec["in_ch"], 3, spec["p"])
        m.load_state_dict(torch.load(path, map_location="cpu"))
        m.eval()
        _cache[key] = m
    return _cache[key]


# ---------------------------------------------------------------- helpers from the notebooks
def rescale(arr, factor, order=3):
    return ndimage.zoom(arr, factor, order=order, grid_mode=True, mode="nearest").astype(np.float32)


def to64(m192):
    n = m192.shape[0] // POOL_K
    return m192.astype(np.float32).reshape(n, POOL_K, n, POOL_K, n, POOL_K).mean(axis=(1, 3, 5))


def to192(m64):
    return np.repeat(np.repeat(np.repeat(m64, POOL_K, 0), POOL_K, 1), POOL_K, 2)


def preop_brain64(X):
    return (X[2] != 0) | (X[4] != 0)


def ventricle_mask(t2_192, brain_192, exclude_192):
    t2 = t2_192.astype(np.float32)
    inner = ndimage.binary_erosion(brain_192, iterations=VENT_EROSION_MM)
    inner &= ~ndimage.binary_dilation(exclude_192, iterations=5)
    if inner.sum() < 1000:
        return np.zeros(brain_192.shape, bool)
    thr = np.percentile(t2[inner], VENT_PERCENTILE)
    m = ndimage.binary_opening((t2 > thr) & inner, iterations=1)
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    keep = np.argsort(sizes)[::-1][:2] + 1
    return np.isin(lab, keep)


def n1_extra_channels(d):
    X = d["X"]
    brain_pre192 = to192(preop_brain64(X))
    tumor192 = d["tumor"] > 0
    cav192 = ndimage.binary_dilation(tumor192, iterations=CAVITY_MARGIN_MM) if tumor192.any() else tumor192
    vent_pre192 = ventricle_mask(d["pT2"], brain_pre192, tumor192)
    return to64(cav192), to64(vent_pre192)


def sample_field(field, point_192):
    p = np.asarray(point_192, float)
    if field.shape[1] != GRID_SIZE:
        scale = field.shape[1] / GRID_SIZE
        p = (p + 0.5) * scale - 0.5
    return np.array([ndimage.map_coordinates(c, p.reshape(3, 1), order=1, mode="nearest")[0] for c in field])


def max_shift_position(field_192, brain_mask, exclude_mask=None):
    mag = np.linalg.norm(field_192, axis=0)
    valid = brain_mask > 0
    if exclude_mask is not None:
        valid &= ~(exclude_mask > 0)
    mag = np.where(valid, mag, -1)
    return np.array(np.unravel_index(np.argmax(mag), mag.shape), float)


def load_grid(d):
    grid = sitk.Image([GRID_SIZE] * 3, sitk.sitkFloat32)
    grid.SetSpacing([1.0] * 3)
    grid.SetDirection(np.eye(3).flatten().tolist())
    grid.SetOrigin([float(v) for v in d["origin"]])
    return grid


def array_to_field(arr, grid):
    f = sitk.GetImageFromArray(np.ascontiguousarray(arr.transpose(1, 2, 3, 0)).astype(np.float64), isVector=True)
    f.SetSpacing(grid.GetSpacing()); f.SetOrigin(grid.GetOrigin()); f.SetDirection(grid.GetDirection())
    return f


def warp_with_field(img, field):
    tx = sitk.DisplacementFieldTransform(sitk.Cast(field, sitk.sitkVectorFloat64))
    return sitk.Resample(img, field, tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32)


def warp_volume(vol192, field64, grid):
    img = sitk.GetImageFromArray(vol192.astype(np.float32)); img.CopyInformation(grid)
    f192 = np.stack([rescale(c.astype(np.float32), POOL_K, order=1) for c in field64])
    return sitk.GetArrayFromImage(warp_with_field(img, array_to_field(f192, grid)))


def folding_percent(field, mask):
    g = [[np.gradient(field[c], axis=ax) / POOL_K for ax in (2, 1, 0)] for c in range(3)]
    J = [[(1.0 if i == j else 0.0) + g[i][j] for j in range(3)] for i in range(3)]
    det = (J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1])
           - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0])
           + J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]))
    return 100.0 * float((det[mask > 0] <= 0).mean()) if mask.any() else np.nan


# ---------------------------------------------------------------- prediction
def read_case(path):
    d = dict(np.load(path, allow_pickle=True))
    need = ["X", "pT2", "iT2", "tumor", "origin", "tc"]
    miss = [k for k in need if k not in d]
    if miss:
        raise ValueError(f"Yeh file Notebook 1 wali .npz nahi lagti. Missing: {', '.join(miss)}")
    d["patient"] = str(d.get("patient", Path(path).stem))
    return d


@torch.no_grad()
def predict(d, model_name, mc_samples):
    spec = MODELS[model_name]
    X = d["X"].astype(np.float32)
    if spec["key"] == "N1":
        cav, vent = n1_extra_channels(d)
        X = np.concatenate([X, cav[None], vent[None]])
    x = torch.from_numpy(X)[None]
    pid = d["patient"]
    if pid in FOLD_OF:
        folds, how = [int(FOLD_OF[pid])], f"fold {int(FOLD_OF[pid])} model (yeh patient is fold mein test tha, training mein nahi)"
    else:
        folds, how = list(range(5)), "5 folds ka average (naya patient)"
    preds, uncs = [], []
    for k in folds:
        m = load_model(model_name, k)
        if spec["key"] != "N3":
            preds.append(m(x)[0].numpy())
            continue
        for mod in m.modules():
            if isinstance(mod, nn.Dropout3d):
                mod.train()
        outs = torch.stack([m(x)[0] for _ in range(int(mc_samples))])
        m.eval()
        preds.append(outs.mean(0).numpy()); uncs.append(outs.std(0).mean(0).numpy())
    pred = np.mean(preds, 0).astype(np.float32)
    unc = np.mean(uncs, 0).astype(np.float32) if uncs else None
    return pred, unc, how


def metrics(d, pred):
    rows = []
    has_gt = "Y" in d
    if not has_gt:
        return pd.DataFrame([{"Note": "Is file mein ground truth (Y) nahi, is liye TRE nahi nikal sakte."}])
    Y = d["Y"].astype(np.float32)
    Y192 = None
    pts = [("Tumor center (TC)", d["tc"], d.get("gt_tc"))]
    if "msp" in d:
        pts.append(("Max shift position (MSP)", d["msp"], d.get("gt_msp")))
    if "imask" in d:
        Y192 = np.stack([rescale(c, POOL_K, order=1) for c in Y])
        mspo = max_shift_position(Y192, d["imask"], d["tumor"])
        pts.append(("MSP outside tumor", mspo, sample_field(Y192, mspo)))
    for name, pt, gt in pts:
        gt = sample_field(Y, pt) if gt is None else np.asarray(gt, float)
        pr = sample_field(pred, pt)
        pre, post = float(np.linalg.norm(gt)), float(np.linalg.norm(gt - pr))
        rows.append({"Position": name,
                     "Actual shift pMR TRE (mm)": round(pre, 2),
                     "Predicted shift (mm)": round(float(np.linalg.norm(pr)), 2),
                     "Residual error uMR TRE (mm)": round(post, 2),
                     "Correction POC (%)": round(100 * (pre - post) / pre, 1) if pre > 0 else None,
                     "Result": "better" if post < pre else "worse"})
    return pd.DataFrame(rows)


def summary_text(d, pred, how, model_name):
    brain = preop_brain64(d["X"])
    mag = np.linalg.norm(pred, axis=0)
    fold = folding_percent(pred, brain)
    lines = [f"**Patient:** {d['patient']}  |  **Model:** {model_name}  |  {how}",
             f"Predicted shift inside brain: mean **{mag[brain].mean():.2f} mm**, max **{mag[brain].max():.2f} mm**. "
             f"Folding (negative Jacobian): **{fold:.3f}%** of brain voxels."]
    if "Y" in d:
        err = np.linalg.norm(pred - d["Y"].astype(np.float32), axis=0)
        gtm = np.linalg.norm(d["Y"].astype(np.float32), axis=0)
        lines.append(f"Whole brain: actual shift mean **{gtm[brain].mean():.2f} mm**, error after correction mean "
                     f"**{err[brain].mean():.2f} mm**.")
    return "\n\n".join(lines)




# ---------------------------------------------------------------- raw MRI (NIfTI) input, same steps as Notebook 1
def zscore_in_mask(arr, mask):
    m = mask > 0
    out = np.zeros_like(arr, dtype=np.float32)
    if m.any():
        v = arr[m]
        out[m] = (v - v.mean()) / (v.std() + 1e-6)
    return out


def pool3(arr, mode="max"):
    fn = np.max if mode == "max" else np.min
    return block_reduce(arr, (POOL_K,) * 3, fn).astype(np.float32)


def frequency_filters(arr, low_sigma=LOWPASS_SIGMA, high_sigma=HIGHPASS_SIGMA):
    g_low = ndimage.gaussian_filter(arr, low_sigma)
    g_high = ndimage.gaussian_filter(arr, high_sigma)
    return g_low.astype(np.float32), (g_high - g_low).astype(np.float32), (arr - g_high).astype(np.float32)


def build_input_channels(t1_192, t2_192, brain_mask_192, tumor_192):
    t1 = zscore_in_mask(t1_192, brain_mask_192)
    t2 = zscore_in_mask(t2_192, brain_mask_192)
    f = 1.0 / POOL_K
    ch = [rescale(t1, f), rescale(t2, f),
          pool3(t1, "max"), pool3(t2, "max"),
          pool3(t1, "min"), pool3(t2, "min")]
    for img in (t1, t2):
        ch += [rescale(x, f) for x in frequency_filters(img)]
    ch.append(np.clip(rescale(tumor_192.astype(np.float32), f), 0, 1))
    return np.stack(ch).astype(np.float32)


def make_reference_grid(img, size=GRID_SIZE):
    center_idx = [(s - 1) / 2.0 for s in img.GetSize()]
    center = np.array(img.TransformContinuousIndexToPhysicalPoint(center_idx))
    grid = sitk.Image([size] * 3, sitk.sitkFloat32)
    grid.SetSpacing([1.0] * 3)
    grid.SetDirection(np.eye(3).flatten().tolist())
    grid.SetOrigin((center - (size - 1) / 2.0).tolist())
    return grid


def rigid_register(fixed, moving, iterations=200):
    init = sitk.CenteredTransformInitializer(fixed, moving, sitk.Euler3DTransform(),
                                             sitk.CenteredTransformInitializerFilter.GEOMETRY)
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.05, SEED)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsGradientDescent(learningRate=1.0, numberOfIterations=iterations,
                                      convergenceMinimumValue=1e-6, convergenceWindowSize=10)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2, 1, 0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(init, inPlace=False)
    return reg.Execute(sitk.Cast(fixed, sitk.sitkFloat32), sitk.Cast(moving, sitk.sitkFloat32))


def resample_to_grid(img, grid, transform=None, is_mask=False):
    tx = transform if transform is not None else sitk.Transform(3, sitk.sitkIdentity)
    if is_mask:
        out = sitk.Resample(sitk.Cast(img, sitk.sitkFloat32), grid, tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        return sitk.Cast(out > 0.5, sitk.sitkUInt8)
    out = sitk.Resample(img, grid, tx, sitk.sitkBSpline, 0.0, sitk.sitkFloat32)
    return sitk.Clamp(out, lowerBound=0.0)


def rough_brain_mask(img):
    """Fallback when no brain mask is given (Notebook 1 used HD-BET, which is too heavy for a free server)."""
    sm = sitk.SmoothingRecursiveGaussian(sitk.Cast(img, sitk.sitkFloat32), 2.0)
    m = sitk.OtsuThreshold(sm, 0, 1)
    m = sitk.BinaryErode(m, [3] * 3)
    cc = sitk.RelabelComponent(sitk.ConnectedComponent(m), sortByObjectSize=True)
    m = sitk.Cast(cc == 1, sitk.sitkUInt8)
    m = sitk.BinaryDilate(m, [3] * 3)
    return sitk.BinaryFillhole(m)


def read_image(path):
    return sitk.Cast(sitk.ReadImage(str(path)), sitk.sitkFloat32)


def case_from_nifti(t1_path, t2_path, tumor_path, brain_path=None, imr_path=None,
                    tumor_on="T1", register=True, log=print):
    """Builds the same dictionary as a Notebook 1 .npz, without a ground truth field."""
    pT1, pT2, tumor = read_image(t1_path), read_image(t2_path), read_image(tumor_path)
    iT2 = read_image(imr_path) if imr_path else None
    ref = iT2 if iT2 is not None else pT2
    T1_tx = T2_tx = None
    if register:
        log("Rigid registration: preop T2 to the reference image")
        T2_tx = rigid_register(ref, pT2) if iT2 is not None else None
        log("Rigid registration: preop T1 to the reference image")
        T1_tx = rigid_register(ref, pT1)
    grid = make_reference_grid(ref)
    log("Resampling to the 192 x 192 x 192 grid (1 mm)")
    pT1_G = resample_to_grid(pT1, grid, T1_tx)
    pT2_G = resample_to_grid(pT2, grid, T2_tx)
    tum_G = resample_to_grid(tumor, grid, T1_tx if tumor_on == "T1" else T2_tx, is_mask=True)
    if brain_path:
        pmask = resample_to_grid(read_image(brain_path), grid, T1_tx if tumor_on == "T1" else T2_tx, is_mask=True)
    else:
        log("No brain mask given: making a rough one with Otsu threshold")
        pmask = rough_brain_mask(pT1_G)
    a = sitk.GetArrayFromImage
    t1, t2, pm, tum = a(pT1_G), a(pT2_G), a(pmask), a(tum_G)
    log("Building the 13 input channels")
    X = build_input_channels(t1 * (pm > 0), t2 * (pm > 0), pm, tum)
    idx = np.argwhere(tum > 0)
    tc = idx.mean(axis=0) if len(idx) else np.array([GRID_SIZE / 2] * 3)
    d = dict(X=X, pT2=(t2 * (pm > 0)).astype(np.float32), tumor=tum.astype(np.uint8), tc=tc,
             origin=np.array(grid.GetOrigin()), patient=Path(str(t2_path)).name.split(".")[0])
    if iT2 is not None:
        d["iT2"] = a(resample_to_grid(iT2, grid)).astype(np.float32)
    return d
