# Arsitektur Teknis GenoRare

**GenoRare** (*Platform Prediksi Patogenisitas Varian Genetik Berbasis Machine Learning untuk Alat Bantu Diagnosis Penyakit Langka*) mengintegrasikan **Mesin Prediksi Patogenisitas Tabular Ensemble + Fenotipe Klinis (HPO) + Explainable AI (SHAP & Indikator ACMG/AMP)** dengan **Lapisan Privasi Kriptografi PRISM-Lite (OpenFHE `BFVRNS` `ADD-IN`)**.

---

## 1. Baseline Masalah Klinis & Regulasi (Fokus Jawa Timur & Jejaring Nasional)

### 1.1 Bukti Klinis Lapangan di Jawa Timur (Terindeks PubMed & Resmi)
1. **Keterlambatan Diagnosis (*Diagnostic Odyssey*) Penyakit Resesif Langka di Surabaya (`PMC9842998` / `PMID: 36694760`)**
   * *Widianti N, Hanindita MH, Widjaja NA, Irawan R* (Departemen Ilmu Kesehatan Anak FK Universitas Airlangga / **RSUD Dr. Soetomo Surabaya**) mendokumentasikan kasus pertama *Neurodegeneration with Brain Iron Accumulation (NBIA) tipe PLAN* di Indonesia pada anak perempuan 34 bulan dengan regresi perkembangan & kejang berulang (kakak kandung meninggal usia 5 tahun dengan gejala serupa). Pasien menjalani pemeriksaan berulang selama **> 1 tahun** sebelum tes genetik mengonfirmasi varian homozigot *possible pathogenic* pada gen `PLA2G6`.
2. **Keterbatasan Tes & Klasifikasi Genetik Cepat pada Kasus Kritis Neonatus (*Romanian Journal of Pediatrics* 2026; 75(3):167–174)**
   * *Fiasry D, Kurnia R, Hisbiyah Y, Faizi M, Rochmah N* (FK Universitas Airlangga / **RSUD Dr. Soetomo Surabaya**) melaporkan 4 kasus *Congenital Hyperinsulinism (CHI)* dengan hipoglikemia persisten dan kejang, di mana ketiadaan akses tes & interpretasi genetik cepat (*resource-limited setting*, seperti pembedaan mutasi kanal kalium-ATP `ABCC8`/`KCNJ11` fokal vs difus) mempersulit keputusan terapi obat lini pertama vs tindakan bedah pankreatektomi.
3. **Kemunculan Varian *Rare Missense* Lokal yang Membutuhkan Validasi Patogenisitas & Replikasi Kohort (*BJBMS* 2026)**
   * *Noviandi R, Alwi ZB, Setiawati Y, dkk.* (Divisi Neurologi Anak & Psikiatri FK Unair / **RSUD Dr. Soetomo Surabaya**) mengidentifikasi varian *rare missense* `rs1338135647 (p.Gly375Asp)` pada anak di Surabaya, menyoroti kebutuhan alat bantu prediksi fungsional *in-silico* dan pencocokan lintas-kohort independen.
4. **Banjir *VUS* (*Variants of Uncertain Significance*) Akibat Bias Populasi Barat (`PMC12302292`, 2025 & `F1000Research` 15-599)**
   * Studi *Whole Exome Sequencing (WES)* di Hub Nasional Penyakit Langka BGSi **RSUP Dr. Sardjito** (*Triono A, Iskandar K, Gunadi, dkk.*, 2025) menemukan **15,7% kasus berstatus VUS** menurut pedoman ACMG, sementara riset **RSCM / IMERI FKUI** menemukan mutasi baru pasien Indonesia (seperti `GBE1 R198T`) yang belum pernah tercatat di gnomAD maupun ClinVar global.

### 1.2 Pemetaan Pemangku Kepentingan & Batas Yurisdiksi Data (UU PDP Pasal 4)
* **RS Rujukan Provinsi Jawa Timur**: **RSUD Dr. Soetomo (Surabaya)** dan **RSUD Dr. Saiful Anwar / RSSA (Malang)** adalah RS milik **Pemerintah Provinsi Jawa Timur**, didukung laboratorium molekuler **Institute of Tropical Disease (ITD / LPT) Universitas Airlangga**, **RS Universitas Airlangga (RSUA)**, serta grup riset AI-Genomik **FK Universitas Brawijaya**.
* **Hub Nasional Penyakit Langka**: **RSUP Dr. Sardjito (Yogyakarta)** dan **RSCM (Jakarta)** adalah **RS Vertikal Kemenkes RI** dalam ekosistem *Biomedical & Genome Science Initiative (BGSi)*.
* **Implikasi Hukum UU Nomor 27 Tahun 2022 (UU PDP) Pasal 4 ayat (2) huruf c**: **Data genetika** berstatus **Data Pribadi Spesifik**. Karena RS Pemprov Jatim dan RS Vertikal Kemenkes merupakan *Pengendali Data Pribadi* yang berbeda instansi induk, pertukaran file VCF mentah pasien lintas-institusi dibatasi secara ketat. Modul **PRISM-Lite FHE** memungkinkan pencocokan varian penyakit langka lintas-RS dalam keadaan **terenkripsi penuh** tanpa membuka profil genom pasien non-kandidat.

---

## 2. Arsitektur Hybrid Dual-Mode (Opsi A: PRISM-Lite `ADD-IN` + Local Clinical ML)

```mermaid
flowchart TD
    subgraph JatimHospital["Node RS Rujukan Jatim (RSUD Dr. Soetomo / RSSA Malang / Lab ITD Unair)"]
        InputVCF["Input VCF Pasien (Singleton / Trio) + Gejala Klinis HPO"]
        GridMap["Canonical Locus Grid Mapper (blockSize = 25.000 Lokus Penyakit Langka)"]
        InputVCF --> GridMap
    end

    subgraph PartnerHospital["Node Mitra Lintas-RS (RSSA Malang / Hub Nasional BGSi Sardjito)"]
        PartnerCohort["Vektor Genotipe Kohort / Keluarga Mitra"]
        BFVEncPartner["Bit-Sliced BFV Encoder (00 / 01 / 10 -> ct_0, ct_1)"]
        PartnerCohort --> BFVEncPartner
    end

    subgraph FHELayer["PRISM-Lite Encrypted Filtering Engine (OpenFHE BFV-RNS)"]
        AddInCircuit["Sirkuit ADD-IN (Recessive / Dominant / De Novo / Cohort Carrier Match)"]
        RandomBlind["Perkalian Faktor Acak Non-Nol E(r) mod 7.340.033"]
        AddInCircuit --> RandomBlind
    end

    subgraph ClinicalAI["GenoRare Clinical ML & Explainability Engine (Python)"]
        FeatExt["Feature Engineering (Consequence, Conservation, Domain, Global & EAS AF)"]
        LGBM["LightGBM Calibrated Pathogenicity Classifier"]
        HPOEngine["HPO Phenotype-Gene Relevance Scorer"]
        SHAPACMG["TreeSHAP Attribution + Semi-Automated ACMG Evidence Mapper"]
        FeatExt --> LGBM --> SHAPACMG
        HPOEngine --> SHAPACMG
    end

    GridMap -->|"Mode 1: Singleton / On-Premise Fast-Track"| FeatExt
    GridMap -->|"Mode 1 & 2: Istilah Gejala HPO"| HPOEngine
    GridMap -->|"Mode 2: Enkripsi BFV (ct_0, ct_1)"| AddInCircuit
    BFVEncPartner -->|"Ciphertext BFV Lintas-RS (UU PDP Compliant)"| AddInCircuit
    RandomBlind -->|"Dekripsi Otorisasi (Hanya Indeks Slot == 0)"| FeatExt
```

---

## 3. Spesifikasi Kriptografi PRISM-Lite (`genorare/fhe/`)

Mengacu pada jurnal **PRISM** (*Akkaya, Erdoğmuş, & Akgün*, *Bioinformatics* 2025, `PMC12512125`) dan repositori `mdppml/PRISM`:

1. **Parameter Skema OpenFHE `BFVRNS`**:
   * `PlaintextModulus`: $p = 7\,340\,033$ (bilangan prima NTT-friendly: $7\,340\,033 = 7 \times 2^{20} + 1$)
   * `MultiplicativeDepth`: `2` (khusus algoritma `ADD-IN`, hemat komputasi hingga 17×–22× dibanding `MUL-IN` `multDepth = 12`)
   * `RingDim`: `65536` (mendukung packing SIMD `blockSize = 25000` lokus varian dalam 1 ciphertext tunggal)
   * Mode Kunci: Mendukung **Single-Key BFV** (klinik/RS ke agregator cloud) maupun **Multiparty Threshold BFV** (`MultipartyKeyGen` & `MultipartyDecryptLead`/`Main`/`Fusion` lintas-node RS).

2. **Bit-Sliced Genotype Encoding**:
   Setiap lokus pada *Canonical Variant Grid* dikodekan menjadi 2 bit terpisah (`ct_0` untuk MSB, `ct_1` untuk LSB):
   * `0/0` atau `./.` (Homozygous Reference / Absen) $\rightarrow$ `00` (`(0, 0)`)
   * `0/1` atau `1/0` (Heterozygous Carrier/Affected) $\rightarrow$ `01` (`(0, 1)`)
   * `1/1` (Homozygous Alternate) $\rightarrow$ `10` (`(1, 0)`)

3. **Sirkuit Homomorfik `ADD-IN` & Adaptasi Klinis GenoRare**:
   * **Persamaan Kesamaan Bit (XNOR Aritmetika)**: Untuk bit sampel $V_{i,b} \in \{0,1\}$ dan target kueri $Q_{i,b} \in \{0,1\}$:
     $$e_{i,b} = (V_{i,b} - Q_{i,b})(Q_{i,b} - V_{i,b}) + 1 \in \{0, 1\}$$
     Operasi ini hanya memakai **1 kedalaman perkalian** (`multDepth` level 1).
   * **Model Recessive & Dominant (`ADD-IN`)**:
     * *Autosomal Recessive Trio*: Proband `10` (`hom-alt`), Ayah `01` (`het`), Ibu `01` (`het`).
     * *Autosomal Dominant Trio*: Proband `01` (`het`), Orang Tua Terdampak `01` (`het`), Orang Tua Sehat `00` (`hom-ref`).
     * *Cross-Hospital Recessive/Carrier Match*: Proband RS A (`10` atau `01`) dicocokkan terhadap kehadiran varian pada kasus serupa RS B (`10` atau `01`).
     * Akumulasi aditif: $S = \sum_{i=1}^{s}\sum_{b=0}^{1} e_{i,b} - 2s$. Slot ke-$k$ bernilai `0` **jika dan hanya jika** ke-$2s$ bit cocok seluruhnya.
   * **Model De Novo (`ADD-IN`)**:
     * Tanpa kueri eksplisit: Proband terdampak harus memiliki mutasi (`01` atau `10` $\Rightarrow b_0 + b_1 = 1$, karena tidak ada encoding `11`), sedangkan seluruh anggota keluarga sehat (`u` orang tua/saudara tak terdampak) wajib bernilai `00` ($\sum (1 - V_{u,b}) = 2u$).
     * Akumulasi total: $A = \sum_{i=1}^{a} (V_{i,0} + V_{i,1}) + \sum_{j=1}^{u} ((1 - V_{j,0}) + (1 - V_{j,1})) - (a + 2u)$. Slot bernilai `0` **jika dan hanya jika** mutasi hadir pada seluruh $a$ individu terdampak dan absen (`00`) pada seluruh $u$ anggota keluarga sehat!
   * **Pembutaan Acak Non-Nol (*Zero-Preserving Blinding*) Tanpa Kehilangan Koordinat Klinis**:
     Hasil akumulasi dikalikan secara homomorfik (`multDepth` level 2) dengan vektor acak $E(r)$ di mana $r_k \in [1, 1000]$. Karena $p = 7\,340\,033$ prima, $0 \cdot r_k \equiv 0 \pmod p$ dan $\text{non-zero} \cdot r_k \not\equiv 0 \pmod p$. Berbeda dari `std::shuffle` buta pada PRISM riset statistik, GenoRare mempertahankan pemetaan **Canonical Grid Index** bagi pemegang otorisasi dekripsi sehingga indeks `slot == 0` langsung menunjuk kandidat varian untuk dinilai oleh mesin ML.

---

## 4. Spesifikasi Mesin ML, HPO, SHAP & Indikator ACMG (`genorare/ml/`)

1. **Fitur Prediksi Patogenisitas Varian**:
   * Skor konservasi evolusioner (`phylop_score`, `gerp_rs`)
   * Skor prediktor dampak fungsional in-silico komposit (`in_silico_damage_score`, perubahan sifat kimia asam amino `granthan_norm`, `is_critical_domain`)
   * Kelas konsekuensi molekuler (`is_lof_truncating` [nonsense/frameshift/canonical splice], `is_missense`, `is_splice_region`, `is_synonymous`)
   * Frekuensi populasi global & regional Asia (`gnomad_af_global`, `gnomad_af_eas` Asia Timur/Tenggara, serta rasio pengayaan lokal `eas_enrichment_ratio`) untuk **mencegah polimorfisme lokal Asia/Indonesia salah diklasifikasikan sebagai patogenik**
   * Metrik kualitas & konteks gen (`gene_pli` *loss-of-function intolerance*, `cadd_phred_proxy`).

2. **Integrasi Gejala Klinis HPO (*Human Phenotype Ontology*)**:
   * Menghitung skor kecocokan fenotipe $S_{\text{HPO}}(g_v, \mathcal{H}_{\text{pasien}}) \in [0, 1]$ menggunakan kemiripan berbasis *Information Content (IC)* antara daftar gejala HPO pasien dan profil fenotipe gen penyakit langka OMIM/Orphanet.
   * Skor prioritas klinis gabungan:
     $$\text{PriorityScore}(v) = \alpha \cdot P_{\text{ML}}(v) + (1 - \alpha) \cdot S_{\text{HPO}}(g_v, \mathcal{H}_{\text{pasien}})$$

3. **Explainable AI (`TreeSHAP`) & Pemetaan Bukti Bantu ACMG/AMP**:
   * Setiap prediksi disertai nilai kontribusi fitur **SHAP** eksak sehingga dokter dapat memverifikasi alasan biologis prediksi.
   * Indikator bukti pembantu ACMG/AMP yang disarankan secara otomatis untuk ditinjau konselor/dokter:
     * `PVS1_candidate`: Varian *Loss-of-Function* (nonsense/frameshift/canonical splice) pada gen intoleran LoF (`pLI >= 0.9`).
     * `PM2_supporting`: Absen atau sangat langka di populasi kontrol global **dan** populasi Asia (`AF_global < 0.0001` & `AF_EAS < 0.0005`).
     * `PM1_supporting`: Berada di domain fungsional/katalitik kritis protein tanpa varian jinak.
     * `PP3_supporting`: Probabilitas patogenisitas ML tinggi (`P_ML >= 0.80`).
     * `PP4_supporting`: Fenotipe klinis pasien (HPO) sangat spesifik cocok dengan gen kandidat (`S_HPO >= 0.70`).
     * `BA1_stand_alone` / `BS1_strong`: Frekuensi alel tinggi pada populasi Asia (`AF_EAS >= 0.05` atau `AF_EAS >= 0.01`), menandai polimorfisme jinak populasi regional meskipun tampak langka di kohort Eropa!
