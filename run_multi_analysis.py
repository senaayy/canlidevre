"""
Coklu denek/run ROI analizi — kosul bazli (pooled degil).

sub-01: AVScenesshort run-01..04
sub-02: AVSceneslong  run-01..04
"""

from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import signal, stats

TR = 2.0
HRF_DELAY_TR = 2
WARMUP_TRS = 2
SOUND_CONDS = ["traffic", "forest", "people"]
ALPHA = 0.05
BOX_SIZE = 2

PROJECT = Path(__file__).resolve().parent
OUT_DIR = PROJECT / "derivatives" / "group"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Yaklasik oksipital ROI — BOLD boyutuna gore oranlanir
# sub-01 referans: (32, 10, 18) @ 64x64x35
REF_SHAPE = (64, 64, 35)
REF_COORDS = (32, 10, 18)

RUNS = [
    ("sub-01", "AVScenesshort", "01"),
    ("sub-01", "AVScenesshort", "02"),
    ("sub-01", "AVScenesshort", "03"),
    ("sub-01", "AVScenesshort", "04"),
    ("sub-02", "AVSceneslong", "01"),
    ("sub-02", "AVSceneslong", "02"),
    ("sub-02", "AVSceneslong", "03"),
    ("sub-02", "AVSceneslong", "04"),
]


def scale_coords(shape_xyz):
    x = int(REF_COORDS[0] * shape_xyz[0] / REF_SHAPE[0])
    y = int(REF_COORDS[1] * shape_xyz[1] / REF_SHAPE[1])
    z = int(REF_COORDS[2] * shape_xyz[2] / REF_SHAPE[2])
    return (x, y, z)


def get_safe_roi_timeseries(bold_data, center, box_size=BOX_SIZE):
    x, y, z = center
    roi = bold_data[
        x - box_size : x + box_size + 1,
        y - box_size : y + box_size + 1,
        z - box_size : z + box_size + 1,
        :,
    ]
    mean_v = roi.mean(axis=3)
    valid = mean_v > (bold_data.mean() * 0.2)
    n_safe = int(valid.sum())
    if n_safe == 0:
        raise ValueError("ROI disinda")
    return roi[valid, :].mean(axis=0), n_safe, int(np.prod(roi.shape[:3]))


def label_trs(events, total_trs):
    labels = ["baseline"] * total_trs
    for _, row in events.iterrows():
        start = int(row["onset"] / TR) + HRF_DELAY_TR
        end = start + int(row["duration"] / TR)
        s = max(0, start - WARMUP_TRS)
        e = min(total_trs, end - WARMUP_TRS)
        lab = str(row["trial_type"]).strip().lower()
        for i in range(s, e):
            labels[i] = lab
    return labels


def analyze_run(subject, task, run):
    func = PROJECT / subject / "ses-mri" / "func"
    bold_path = func / f"{subject}_ses-mri_task-{task}_run-{run}_bold.nii.gz"
    events_path = func / f"{subject}_ses-mri_task-{task}_run-{run}_events.tsv"
    if not bold_path.exists() or not events_path.exists():
        return None, f"eksik dosya: {bold_path.name if not bold_path.exists() else events_path.name}"

    bold = nib.load(bold_path).get_fdata()
    coords = scale_coords(bold.shape[:3])
    ts, n_safe, n_tot = get_safe_roi_timeseries(bold, coords)
    ts = stats.zscore(signal.detrend(ts[WARMUP_TRS:]))

    events = pd.read_csv(events_path, sep="\t")
    labels = label_trs(events, len(ts))
    df = pd.DataFrame({"z": ts, "c": labels})
    baseline = df.loc[df["c"] == "baseline", "z"]

    rows = []
    any_act = False
    any_deact = False
    for cond in SOUND_CONDS:
        a = df.loc[df["c"] == cond, "z"]
        if len(a) < 2 or len(baseline) < 2:
            continue
        t, p = stats.ttest_ind(a, baseline, equal_var=False)
        sig = p < ALPHA
        if sig and t > 0:
            any_act = True
        if sig and t < 0:
            any_deact = True
        rows.append(
            {
                "subject": subject,
                "task": task,
                "run": run,
                "coords": str(coords),
                "safe_vox": n_safe,
                "n_tr": len(ts),
                "condition": cond,
                "mean_z": float(a.mean()),
                "baseline_mean": float(baseline.mean()),
                "t": float(t),
                "p": float(p),
                "sig": sig,
                "direction": ("up" if t > 0 else "down") if sig else "ns",
            }
        )

    groups = [df.loc[df["c"] == c, "z"].values for c in ["baseline"] + SOUND_CONDS]
    f, fp = stats.f_oneway(*groups)
    omnibus_sig = fp < ALPHA

    # pooled kontrol
    sound = df.loc[df["c"].isin(SOUND_CONDS), "z"]
    tp, pp = stats.ttest_ind(sound, baseline, equal_var=False)

    # NOT: 3 ayrı koşul testi + aynı ALPHA -> çoklu-karşılaştırma riski. "YES" sadece
    # en az bir koşul anlamlıysa DEĞİL, omnibus ANOVA da anlamlıysa veriliyor;
    # aksi halde tek başına şüpheli sayılıp "UNCERTAIN" olarak işaretleniyor.
    if any_act and omnibus_sig:
        hypothesis = "YES"
    elif any_act and not omnibus_sig:
        hypothesis = "UNCERTAIN"
    elif any_deact and omnibus_sig:
        hypothesis = "MIXED"
    elif any_deact and not omnibus_sig:
        hypothesis = "UNCERTAIN"
    else:
        hypothesis = "NO"

    meta = {
        "subject": subject,
        "task": task,
        "run": run,
        "coords": coords,
        "safe_vox": n_safe,
        "total_vox": n_tot,
        "anova_F": float(f),
        "anova_p": float(fp),
        "omnibus_sig": bool(omnibus_sig),
        "pooled_t": float(tp),
        "pooled_p": float(pp),
        "hypothesis": hypothesis,
        "activations": [r["condition"] for r in rows if r["sig"] and r["t"] > 0],
        "deactivations": [r["condition"] for r in rows if r["sig"] and r["t"] < 0],
    }
    return pd.DataFrame(rows), meta


def main():
    all_rows = []
    metas = []
    print("=" * 70)
    print("CANLI DEVRE — coklu run analizi (kosul bazli)")
    print("=" * 70)

    for subject, task, run in RUNS:
        print(f"\n>>> {subject} | {task} | run-{run}")
        try:
            detail, meta = analyze_run(subject, task, run)
        except Exception as e:
            print(f"  HATA: {e}")
            continue
        if detail is None:
            print(f"  ATLANDI: {meta}")
            continue

        metas.append(meta)
        all_rows.append(detail)
        print(f"  ROI={meta['coords']} guvenli={meta['safe_vox']}/{meta['total_vox']}")
        for _, r in detail.iterrows():
            flag = "*" if r["sig"] else ""
            print(
                f"  {r['condition']:8s} mean={r['mean_z']:+.3f}  t={r['t']:+.3f}  p={r['p']:.5f}{flag}"
            )
        print(f"  ANOVA p={meta['anova_p']:.5f} | pooled p={meta['pooled_p']:.5f} (kontrol)")
        print(
            f"  HIPOTEZ: {meta['hypothesis']}  "
            f"artis={meta['activations']}  dusus={meta['deactivations']}"
        )

    if not all_rows:
        print("Hicbir run analiz edilemedi.")
        return

    detail_df = pd.concat(all_rows, ignore_index=True)
    meta_df = pd.DataFrame(metas)
    detail_df.to_csv(OUT_DIR / "condition_tests.csv", index=False)
    meta_df.to_csv(OUT_DIR / "run_summary.csv", index=False)

    print("\n" + "=" * 70)
    print("OZET — hipotez (en az bir ses kosulunda anlamli ARTIS)")
    print("=" * 70)
    for _, m in meta_df.iterrows():
        print(
            f"{m['subject']} run-{m['run']}: {m['hypothesis']:3s}  "
            f"up={m['activations']}  down={m['deactivations']}"
        )

    yes_n = (meta_df["hypothesis"] == "YES").sum()
    print(f"\n{yes_n}/{len(meta_df)} run'da canli-devre sinyali (kosula bagli artis)")

    # Koşul x subject ortalama p / mean
    print("\n--- Kosul bazinda (tum run'lar) ---")
    pivot = (
        detail_df.groupby(["subject", "condition"])
        .agg(mean_z=("mean_z", "mean"), mean_p=("p", "mean"), n_sig=("sig", "sum"), n=("sig", "count"))
        .reset_index()
    )
    print(pivot.to_string(index=False))
    pivot.to_csv(OUT_DIR / "condition_by_subject.csv", index=False)

    # Basit ozet grafik
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, sub in zip(axes, ["sub-01", "sub-02"]):
        sub_df = detail_df[detail_df["subject"] == sub]
        if sub_df.empty:
            continue
        means = [sub_df.loc[sub_df["condition"] == c, "mean_z"].mean() for c in SOUND_CONDS]
        ax.bar(SOUND_CONDS, means, color=["#f0a0a0", "#c0c0c0", "#8fd19e"])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"{sub} — run ortalamasi mean Z")
        ax.set_ylabel("mean BOLD Z (vs baseline referansli degil, ham mean)")
    plt.tight_layout()
    fig_path = OUT_DIR / "group_condition_means.png"
    plt.savefig(fig_path, dpi=140)
    print(f"\nKaydedildi: {OUT_DIR}")
    print(f"Şekil: {fig_path}")


if __name__ == "__main__":
    main()