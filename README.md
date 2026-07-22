# Canlı Devre — Görsel Korteks fMRI

Doğuştan görme engelli bireylerde, ses dinlerken (trafik / orman / insan) görsel korteksin de aktif olup olmadığını araştıran BIDS düzeninde fMRI analizi.

Repo: [senaayy/canlidevre](https://github.com/senaayy/canlidevre)

## Soru

Boş kalan görsel korteks, ses işleme için mi devreye giriyor? (“Canlı devre” / çapraz-modal plastisite)

## Veri (BIDS)

```
sub-01/ses-mri/   # AVScenesshort — 4 run (events + json; BOLD yerelde)
sub-02/ses-mri/   # AVSceneslong  — 4 run (events + json; BOLD yerelde)
```

**Not:** `*.nii.gz` dosyaları boyuttan dolayı `.gitignore` ile dışarıda. Analizi yerelde çalıştırmak için BOLD/T1 NIfTI dosyalarını ilgili `anat/` ve `func/` klasörlerine koyun.

## Hızlı başlangıç (Docker + Jupyter)

```bash
docker compose up --build
```

Tarayıcı: http://localhost:8888/?token=fmri

- Adım adım notebook: `canli_devre_analiz.ipynb`
- Tek run script: `fmri_visual_cortex_analysis.py`
- Çoklu denek/run: `python run_multi_analysis.py`

## Analiz mantığı

Ana test **koşul bazlıdır** (traffic / forest / people → her biri vs baseline).  
Tüm sesleri tek torbaya koymak (ör. people↑ + traffic↓) etkileri nötrleyebilir; pooled test yalnızca kontrol içindir.

## Örnek bulgu (yerel çalıştırma)

8 run üzerinden koşul bazlı testte 6/8 run’da en az bir seste anlamlı artış; en tekrarlayan koşul çoğu zaman `people` (insan sesi). Bu bir ön bulgudur, kesin kanıt değildir.

Sonuçlar: `derivatives/group/`

## Gereksinimler

Docker (önerilen) veya Python 3 + `requirements.txt` paketleri (`nibabel`, `nilearn`, `scipy`, …).
