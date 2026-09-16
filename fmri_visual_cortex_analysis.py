"""
Görsel korteks ROI analizi — canlı devre hipotezi.

Ana mantık:
1) BOLD'ta görsel korteks civarında güvenli ROI al
2) Drift temizle, z-score yap
3) Her ses koşulunu baseline ile AYRI AYRI karşılaştır
   (tüm sesleri tek torbaya koymak people↑ + traffic↓ nötrleyebilir)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import signal, stats

TR = 2.0
HRF_DELAY_SEC = 4.0
HRF_DELAY_TR = int(HRF_DELAY_SEC / TR)
WARMUP_TRS = 2
SOUND_CONDS = ["traffic", "forest", "people"]
ALPHA = 0.05

PROJECT_ROOT = Path(__file__).resolve().parent
BOLD_FILE = (
    PROJECT_ROOT
    / "sub-01"
    / "ses-mri"
    / "func"
    / "sub-01_ses-mri_task-AVScenesshort_run-01_bold.nii.gz"
)
EVENTS_FILE = (
    PROJECT_ROOT
    / "sub-01"
    / "ses-mri"
    / "func"
    / "sub-01_ses-mri_task-AVScenesshort_run-01_events.tsv"
)

VISUAL_CORTEX_COORDS = (32, 10, 18)


def get_safe_roi_timeseries(bold_data, center_coords, box_size=2):
    x, y, z = center_coords
    roi_data = bold_data[
        x - box_size : x + box_size + 1,
        y - box_size : y + box_size + 1,
        z - box_size : z + box_size + 1,
        :,
    ]
    mean_signal_per_voxel = np.mean(roi_data, axis=3)
    valid_voxels_mask = mean_signal_per_voxel > (np.mean(bold_data) * 0.2)

    print(f"Toplam voksel: {np.prod(roi_data.shape[:3])}")
    print(f"Güvenli (beyin içi) voksel: {np.sum(valid_voxels_mask)}")
    if np.sum(valid_voxels_mask) == 0:
        raise ValueError("ROI'de güvenli voksel yok. Koordinatları kaydırın.")
    return np.mean(roi_data[valid_voxels_mask, :], axis=0)


def label_trs(events, total_trs):
    tr_labels = ["baseline"] * total_trs
    for _, row in events.iterrows():
        start_tr = int(row["onset"] / TR) + HRF_DELAY_TR
        end_tr = start_tr + int(row["duration"] / TR)
        start_idx = max(0, start_tr - WARMUP_TRS)
        end_idx = min(total_trs, end_tr - WARMUP_TRS)
        label = str(row["trial_type"]).strip().lower()
        for i in range(start_idx, end_idx):
            tr_labels[i] = label
    return tr_labels


def main():
    print("fMRI BOLD verisi yükleniyor...")
    if not BOLD_FILE.exists():
        print(f"HATA: {BOLD_FILE} bulunamadı.")
        return

    bold_data = nib.load(BOLD_FILE).get_fdata()
    print(f"BOLD şekli: {bold_data.shape}")

    print("ROI zaman serisi çıkarılıyor...")
    raw_timeseries = get_safe_roi_timeseries(bold_data, VISUAL_CORTEX_COORDS)[WARMUP_TRS:]
    z_timeseries = stats.zscore(signal.detrend(raw_timeseries))

    if not EVENTS_FILE.exists():
        print(f"HATA: {EVENTS_FILE} bulunamadı.")
        return

    events = pd.read_csv(EVENTS_FILE, sep="\t")
    tr_labels = label_trs(events, len(z_timeseries))
    df = pd.DataFrame(
        {"TR": np.arange(len(z_timeseries)), "BOLD_Z_Score": z_timeseries, "Condition": tr_labels}
    )

    baseline = df.loc[df["Condition"] == "baseline", "BOLD_Z_Score"]

    print("\n=== ANA TEST: her ses vs baseline ===")
    rows = []
    any_activation = False
    any_deactivation = False
    for cond in SOUND_CONDS:
        a = df.loc[df["Condition"] == cond, "BOLD_Z_Score"]
        tt, pp = stats.ttest_ind(a, baseline, equal_var=False)
        sig = pp < ALPHA
        if sig and tt > 0:
            any_activation = True
        if sig and tt < 0:
            any_deactivation = True
        rows.append({"condition": cond, "mean_z": a.mean(), "t": tt, "p": pp, "sig": sig})
        print(f"{cond:8s} mean={a.mean():+.3f}  t={tt:+.3f}  p={pp:.5f}{'*' if sig else ''}")

    results = pd.DataFrame(rows)
    groups = [df.loc[df["Condition"] == c, "BOLD_Z_Score"].values for c in ["baseline"] + SOUND_CONDS]
    f_stat, f_p = stats.f_oneway(*groups)
    omnibus_sig = f_p < ALPHA
    print(f"\nOmnibus ANOVA: F={f_stat:.3f}, p={f_p:.5f} ({'anlamlı' if omnibus_sig else 'anlamlı değil'})")

    # NOT: 3 ayrı koşul testi aynı ALPHA ile yapılıyor -> çoklu-karşılaştırma riski
    # (tek testte %5 iken, 3 bağımsız testte "en az biri şans eseri anlamlı" ihtimali ~%14'e çıkar).
    # Bu yüzden karar sadece tek tek koşul testlerine değil, omnibus ANOVA'nın da anlamlı
    # olmasına bağlı bırakıldı; çelişirse BELİRSİZ.
    print("\n=== HIPOTEZ CEVABI ===")
    if any_activation and omnibus_sig:
        act = results.loc[(results["sig"]) & (results["t"] > 0), "condition"].tolist()
        print(f"EVET (koşula bağlı): anlamlı artış → {act}")
    elif any_activation and not omnibus_sig:
        act = results.loc[(results["sig"]) & (results["t"] > 0), "condition"].tolist()
        print(f"BELİRSİZ: {act} kosulunda p<{ALPHA} çıktı ama omnibus ANOVA bunu desteklemiyor (p={f_p:.5f}).")
    elif any_deactivation and omnibus_sig:
        dea = results.loc[(results["sig"]) & (results["t"] < 0), "condition"].tolist()
        print(f"KARIŞIK: artış yok; anlamlı düşüş var → {dea}")
    elif any_deactivation and not omnibus_sig:
        dea = results.loc[(results["sig"]) & (results["t"] < 0), "condition"].tolist()
        print(f"BELİRSİZ: {dea} kosulunda anlamlı düşüş var ama omnibus ANOVA bunu desteklemiyor (p={f_p:.5f}).")
    else:
        print("HAYIR (bu ROI/run için): hiçbir ses koşulunda anlamlı fark yok.")

    sound_all = df.loc[df["Condition"].isin(SOUND_CONDS), "BOLD_Z_Score"]
    t_all, p_all = stats.ttest_ind(sound_all, baseline, equal_var=False)
    print("\n--- Kontrol (ANA SONUÇ DEĞİL): pooled tüm sesler ---")
    print(f"t={t_all:.3f}, p={p_all:.5f}  ← nötrleme riski; karar için kullanılmaz")

    out_dir = PROJECT_ROOT / "derivatives" / "sub-01"
    out_dir.mkdir(parents=True, exist_ok=True)

    colors = {"traffic": "red", "forest": "green", "people": "blue"}
    plt.figure(figsize=(15, 8))
    plt.subplot(2, 1, 1)
    plt.plot(df["TR"], df["BOLD_Z_Score"], color="black")
    for i, label in enumerate(tr_labels):
        if label in colors:
            plt.axvspan(i - 0.5, i + 0.5, color=colors[label], alpha=0.3)
    plt.title("Görsel korteks BOLD (drift düzeltilmiş, +4s HRF)")
    plt.xlabel("TR")
    plt.ylabel("BOLD (Z)")

    order = ["baseline"] + SOUND_CONDS
    plt.subplot(2, 1, 2)
    data_by_cond = [df.loc[df["Condition"] == c, "BOLD_Z_Score"].values for c in order]
    bp = plt.boxplot(
        data_by_cond, labels=order, patch_artist=True, boxprops=dict(facecolor="lightgray")
    )
    for i, cond in enumerate(SOUND_CONDS, start=1):
        row = results.loc[results["condition"] == cond].iloc[0]
        if row["sig"] and row["t"] > 0:
            bp["boxes"][i].set_facecolor("#8fd19e")
        elif row["sig"] and row["t"] < 0:
            bp["boxes"][i].set_facecolor("#f0a0a0")
    plt.axhline(0, color="black", linewidth=0.8, alpha=0.5)
    plt.title("Ana test: koşul bazlı (yeşil=anlamlı artış, kırmızı=anlamlı düşüş)")
    plt.tight_layout()
    fig_path = out_dir / "visual_cortex_roi_analysis.png"
    plt.savefig(fig_path, dpi=150)
    print(f"Şekil kaydedildi: {fig_path}")
    plt.show()


if __name__ == "__main__":
    main()