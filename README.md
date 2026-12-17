# GenoRare

**Platform Prediksi Patogenisitas Varian Genetik Berbasis Machine Learning untuk Alat Bantu Diagnosis Penyakit Langka**  
*Dilengkapi Lapisan Privasi Kriptografi PRISM-Lite (OpenFHE BFV-RNS `ADD-IN`) untuk Kolaborasi Lintas-Rumah Sakit Patuh UU PDP*

---

## Latar Belakang & Konteks Nyata (Baseline Jawa Timur & Indonesia)

Diagnosis penyakit langka (*rare genetic diseases*) di pusat rujukan seperti **RSUD Dr. Soetomo Surabaya (FK Universitas Airlangga)** dan **RSUD Dr. Saiful Anwar Malang (FK Universitas Brawijaya)** menghadapi dua tantangan utama:

1. **Keterlambatan Diagnosis (*Diagnostic Odyssey*) & Banjir Varian *VUS***:
   * Kasus neurodegenerasi anak resesif langka `PLA2G6` di RSUD Dr. Soetomo membutuhkan >1 tahun pemeriksaan berulang hingga terkonfirmasi secara genetik ([Widianti dkk., PMC9842998](https://pmc.ncbi.nlm.nih.gov/articles/PMC9842998/)).
   * Kasus kritis neonatus *Congenital Hyperinsulinism* di RSUD Dr. Soetomo terkendala akses interpretasi genetik cepat dalam menentukan terapi presisi vs bedah (*Fiasry, Faizi, Rochmah dkk., Romanian J Pediatr 2026*).
   * Kurang terwakilinya populasi Indonesia/Asia Tenggara pada database Barat memicu tingginya temuan **VUS (*Variant of Uncertain Significance*)** pada pemeriksaan *Whole Exome Sequencing* ([Triono dkk., Hub Penyakit Langka BGSi RSUP Dr. Sardjito, PMC12302292](https://pmc.ncbi.nlm.nih.gov/articles/PMC12302292/)).
2. **Batas Yurisdiksi Bagi-Pakai Data Genetik Lintas-RS (UU PDP No. 27 Tahun 2022 Pasal 4)**:
   * **Data genetika** merupakan *Data Pribadi Spesifik*. Pertukaran VCF mentah antara RS milik **Pemprov Jawa Timur** (RSUD Dr. Soetomo, RSSA Malang) dan **Hub Nasional Kemenkes RI** (RSUP Dr. Sardjito, RSCM) memerlukan mekanisme komputasi terjaga privasinya.

---

## Arsitektur Dual-Mode GenoRare

Detail desain teknis lengkap tersedia di [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

* **Mode 1 — Diagnosis Klinis Lokal (*Singleton WES / Targeted Gene Panel*)**:
  * Ekstraksi fitur biologis & frekuensi populasi global + Asia Timur/Tenggara (`AF_EAS`) untuk menekan *false-positive VUS* lokal.
  * Klasifikasi patogenisitas berbasis **LightGBM Calibrated Ensemble** + pencocokan gejala klinis **HPO (*Human Phenotype Ontology*)**.
  * Penjelasan fitur transparan dengan **TreeSHAP** serta pemetaan indikator bantu kriteria **ACMG/AMP** (`PVS1`, `PM2`, `PM1`, `PP3`, `PP4`, `BA1`/`BS1`).
* **Mode 2 — Analisis Trio & Pencocokan Kohort Lintas-RS Terenkripsi (*PRISM-Lite FHE*)**:
  * Diadaptasi dari kerangka **PRISM** ([Akkaya dkk., *Bioinformatics* 2025, PMC12512125](https://pmc.ncbi.nlm.nih.gov/articles/PMC12512125/) & [`mdppml/PRISM`](https://github.com/mdppml/PRISM)).
  * Menggunakan **OpenFHE `BFVRNS`** (`PlaintextModulus = 7340033`, `RingDim = 65536`, `multDepth = 2`, bit-sliced SIMD `00/01/10` pada *Canonical Variant Grid* `≤ 25.000` lokus) dengan algoritma **`ADD-IN`** (*Autosomal Recessive*, *Autosomal Dominant*, *De Novo*, & *Cross-Hospital Match*) + pembutaan acak $E(r)$.
  * Hanya indeks kandidat yang lolos filter (`slot == 0`) yang didekripsi untuk dinilai oleh mesin ML GenoRare.

---

## Struktur Repositori

```text
GenoRare/
├── docs/
│   └── ARCHITECTURE.md          # Spesifikasi arsitektur teknis, model matematika FHE & ML, referensi Jatim
├── genorare/
│   ├── data/
│   │   ├── canonical_grid.py    # Canonical Variant Grid (<=25.000 slot), parser VCF & pre-filter MAF
│   │   ├── clinvar_builder.py   # Generator/kurator dataset pelatihan varian penyakit langka + AF_EAS
│   │   └── synthetic_cases.py   # Studi kasus uji klinis Jatim (PLA2G6 Soetomo, ABCC8 CHI, Lintas-RS)
│   ├── ml/
│   │   ├── features.py          # Rekayasa fitur varian genomik
│   │   ├── hpo_matcher.py       # Pencocokan kemiripan gejala HPO pasien terhadap gen OMIM/Orphanet
│   │   ├── model.py             # Pelatihan, kalibrasi, evaluasi & inferensi LightGBM Pathogenicity Engine
│   │   └── explain_acmg.py      # Atribusi TreeSHAP & pemetaan indikator bukti ACMG/AMP
│   ├── fhe/
│   │   ├── context.py           # Konteks OpenFHE BFV-RNS (Single-Key & Multiparty 2-Node/3-Node)
│   │   ├── encoder.py           # Enkripsi bit-sliced SIMD 00/01/10 -> (ct_bit0, ct_bit1)
│   │   └── prism_addin.py       # Sirkuit homomorfik ADD-IN (Recessive, Dominant, De Novo, Cross-RS)
│   └── app/
│       └── streamlit_app.py     # Antarmuka Web Alat Bantu Diagnosis Klinis Dual-Mode
└── tests/
    ├── test_prism_addin.py      # Verifikasi eksak sirkuit OpenFHE BFV-RNS ADD-IN vs plaintext
    ├── test_ml_pipeline.py      # Verifikasi metrik ROC-AUC/PR-AUC model ML, SHAP, & aturan ACMG
    └── test_east_java_cases.py  # Uji end-to-end skenario klinis RSUD Dr. Soetomo & lintas-RS Jatim
```

---

## Cara Menjalankan

```bash
# 1. Buat virtual environment & instal dependensi
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Jalankan seluruh pengujian otomatis
pytest -v

# 3. Jalankan dashboard web GenoRare
streamlit run genorare/app/streamlit_app.py
```

> **Catatan Klinis**: GenoRare merupakan prototipe *Clinical Decision Support & Privacy-Preserving Research Platform* untuk membantu dokter spesialis dan analis bioinformatika klinis, bukan pengganti diagnosis medis definitif maupun uji fungsional laboratorium.
