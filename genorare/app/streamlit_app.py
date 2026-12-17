"""GenoRare Dual-Mode Clinical Decision Support & PRISM-Lite FHE Dashboard (Streamlit)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure repository root is importable when launched via `streamlit run genorare/app/streamlit_app.py`
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from genorare.data.canonical_grid import CanonicalVariantGrid, parse_vcf_text
from genorare.data.synthetic_cases import get_all_benchmark_cases
from genorare.fhe.context import PRISMContextManager
from genorare.fhe.encoder import encrypt_sample_bits
from genorare.fhe.prism_addin import (
    run_cross_hospital_shared_variant_addin,
    run_denovo_addin,
    run_recessive_trio_addin,
)
from genorare.ml.explain_acmg import explain_single_variant
from genorare.ml.hpo_matcher import HPO_CATALOG, format_hpo_label
from genorare.ml.model import GenoRarePathogenicityModel


st.set_page_config(
    page_title="GenoRare — AI & PRISM-Lite FHE Rare Disease CDSS",
    page_icon="🧬",
    layout="wide",
)


@st.cache_resource
def load_trained_ml_engine() -> GenoRarePathogenicityModel:
    model = GenoRarePathogenicityModel(random_state=42)
    model.fit_and_evaluate()
    return model


def render_shap_chart(contribs: list[dict]) -> go.Figure:
    top_items = list(reversed(contribs[:10]))
    names = [str(item["display_name"]) for item in top_items]
    vals = [float(item["shap_log_odds"]) for item in top_items]
    colors = ["#dc2626" if v >= 0 else "#2563eb" for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in vals],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Kontribusi Fitur TreeSHAP (Log-Odds Patogenisitas: Merah = Patogenik, Biru = Jinak)",
        xaxis_title="Kontribusi SHAP (Log-Odds)",
        yaxis_title="",
        height=390,
        margin=dict(l=20, r=40, t=45, b=30),
    )
    return fig


def render_candidate_inspector(
    model: GenoRarePathogenicityModel,
    scored_df: pd.DataFrame,
    key_prefix: str,
) -> None:
    if scored_df.empty:
        st.warning("Tidak ada kandidat varian yang memenuhi kriteria filter.")
        return

    display_cols = [
        "priority_rank",
        "gene",
        "hgvs",
        "locus_key",
        "consequence",
        "proband_gt",
        "ml_pathogenicity_prob",
        "hpo_match_score",
        "clinical_priority_score",
        "clinical_tier",
        "gnomad_af_global",
        "gnomad_af_eas",
        "disease_association",
    ]
    available_cols = [c for c in display_cols if c in scored_df.columns]
    st.dataframe(scored_df[available_cols].head(25), use_container_width=True, hide_index=True)

    options = [
        f"#{int(row.priority_rank)} | {row.gene} {row.hgvs} ({row.locus_key}) — Skor Prioritas: {row.clinical_priority_score:.3f}"
        for _, row in scored_df.head(15).iterrows()
    ]
    selected_label = st.selectbox(
        "Pilih Kandidat Varian untuk Penjelasan Klinis (TreeSHAP & Kriteria Bantu ACMG/AMP):",
        options=options,
        index=0,
        key=f"{key_prefix}_variant_select",
    )
    selected_idx = options.index(selected_label)
    explanation = explain_single_variant(model, scored_df, row_index=selected_idx)

    col_left, col_right = st.columns([1.35, 1.0])
    with col_left:
        st.plotly_chart(
            render_shap_chart(explanation.feature_contributions),
            use_container_width=True,
            key=f"{key_prefix}_shap_plot",
        )
    with col_right:
        st.markdown("#### Ringkasan Interpretasi Klinis")
        st.info(explanation.clinical_summary_id)
        st.markdown("#### Indikator Bukti Bantu ACMG/AMP")
        for tag in explanation.acmg_tags:
            if tag.startswith(("PVS1", "PM1", "PM2", "PP3", "PP4")):
                st.error(f"• {tag}")
            elif tag.startswith(("BA1", "BS1", "BP4")):
                st.success(f"• {tag}")
            else:
                st.warning(f"• {tag}")
        st.caption(
            f"Verifikasi Aditivitas SHAP: Base Log-Odds `{explanation.base_value_log_odds:+.3f}` "
            f"→ Total Prediksi Log-Odds `{explanation.predicted_log_odds:+.3f}`"
        )


def main() -> None:
    model = load_trained_ml_engine()
    metrics = model.metrics
    cases = get_all_benchmark_cases()

    st.title("🧬 GenoRare — Platform AI & Privasi FHE Alat Bantu Diagnosis Penyakit Langka")
    st.markdown(
        "**Baseline Klinis Jawa Timur & Jejaring Nasional**: *RSUD Dr. Soetomo Surabaya (FK Unair)* • "
        "*RSUD Dr. Saiful Anwar Malang (FKUB)* • *Lab ITD Unair* ↔ *Hub Nasional BGSi RSUP Dr. Sardjito*"
    )

    if metrics is not None:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("LightGBM ROC-AUC (Held-out)", f"{metrics.roc_auc:.4f}")
        m2.metric("PR-AUC", f"{metrics.pr_auc:.4f}")
        m3.metric("F1-Score", f"{metrics.f1_score:.4f}")
        m4.metric(
            "Spesifisitas Polimorfisme Asia (AF_EAS)",
            f"{metrics.asian_polymorphism_specificity:.1%}",
            help="Kemampuan menolak varian jinak lokal Asia/Indonesia yang tampak langka di database Eropa.",
        )

    tab_mode1, tab_mode2, tab_refs = st.tabs(
        [
            "🏥 Mode 1: Diagnosis Klinis Lokal (Singleton WES / Panel Gen)",
            "🔐 Mode 2: Analisis Trio & Lintas-RS Terenkripsi (PRISM-Lite BFV-RNS)",
            "📚 Referensi Valid Jawa Timur & Regulasi UU PDP",
        ]
    )

    # -------------------------------------------------------------------------
    # TAB 1: MODE 1 — ON-PREMISE CLINICAL SINGLETON / PANEL ML
    # -------------------------------------------------------------------------
    with tab_mode1:
        st.subheader("Mode 1 — Prioritisasi Varian Pasien Lokal (On-Premise RS Rujukan)")
        st.caption(
            "Dirancang untuk alur harian RS di Indonesia yang didominasi sampel pasien tunggal "
            "(Singleton WES / Targeted Gene Panel) tanpa perlu overhead enkripsi lintas-institusi."
        )

        c_src, c_alpha = st.columns([2.2, 1.0])
        with c_src:
            preset_choice = st.selectbox(
                "Pilih Skenario Pasien atau Unggah VCF Sendiri:",
                options=[
                    "unair_chi_singleton",
                    "soetomo_pla2g6_trio",
                    "jatim_sardjito_denovo",
                    "custom_upload",
                ],
                format_func=lambda k: (
                    cases[k].title if k in cases else "Unggah File VCF Kustom (.vcf)"
                ),
            )
        with c_alpha:
            alpha_w = st.slider(
                "Bobot Skor ML vs Gejala HPO (α)",
                min_value=0.50,
                max_value=1.00,
                value=0.75,
                step=0.05,
            )

        vcf_content = ""
        default_hpo: list[str] = []
        if preset_choice == "custom_upload":
            uploaded = st.file_uploader("Unggah file VCF pasien (.vcf)", type=["vcf", "txt"])
            if uploaded is not None:
                vcf_content = uploaded.getvalue().decode("utf-8", errors="replace")
        else:
            active_case = cases[preset_choice]
            vcf_content = active_case.vcf_text
            default_hpo = active_case.patient_hpo_terms
            st.caption(
                f"**Institusi Konteks**: {active_case.institution_context} | "
                f"**Referensi**: *{active_case.reference_citation}*"
            )

        selected_hpo = st.multiselect(
            "Gejala Klinis Pasien (Human Phenotype Ontology / HPO):",
            options=list(HPO_CATALOG.keys()),
            default=default_hpo,
            format_func=format_hpo_label,
        )

        if vcf_content:
            variants_df, sample_names, _ = parse_vcf_text(vcf_content)
            # Keep variants carried by proband (not 0/0)
            proband_variants = variants_df[~variants_df["proband_gt"].isin(["0/0", "./."])].copy()
            scored_mode1 = model.predict_variants(
                proband_variants,
                patient_hpo_terms=selected_hpo,
                alpha=alpha_w,
            )
            st.success(
                f"Berhasil menganalisis **{len(proband_variants)}** varian pembawa pada sampel "
                f"`{sample_names[0]}` dan memprioritaskan kandidat kausal."
            )
            render_candidate_inspector(model, scored_mode1, key_prefix="mode1")

    # -------------------------------------------------------------------------
    # TAB 2: MODE 2 — PRISM-LITE OPENFHE BFV-RNS ADD-IN + ML
    # -------------------------------------------------------------------------
    with tab_mode2:
        st.subheader("Mode 2 — Penyaringan Pewarisan & Pencocokan Lintas-RS Terenkripsi (PRISM-Lite FHE)")
        st.caption(
            "Menggunakan OpenFHE skema BFV-RNS (PlaintextModulus = 7.340.033, RingDim = 65.536, multDepth = 2, "
            "algoritma ADD-IN) agar RS Pemprov Jatim dan Hub Nasional Kemenkes dapat mencocokkan varian "
            "penyakit langka tanpa membuka VCF mentah (patuh UU PDP Pasal 4 ayat 2c)."
        )

        col_sc, col_key = st.columns(2)
        with col_sc:
            fhe_scenario = st.selectbox(
                "Pilih Skenario Kolaborasi / Pewarisan Terenkripsi:",
                options=[
                    "trio_recessive_pla2g6",
                    "denovo_scn1a_cross_rs",
                    "cross_hospital_pla2g6_match",
                ],
                format_func=lambda x: {
                    "trio_recessive_pla2g6": "1) Autosomal Recessive Trio PLA2G6 (RSUD Dr. Soetomo — PMC9842998)",
                    "denovo_scn1a_cross_rs": "2) De Novo Trio + Kontrol Lintas-RS SCN1A (Jatim ↔ BGSi Sardjito — PMC12302292)",
                    "cross_hospital_pla2g6_match": "3) Cross-Hospital Rare Variant Matchmaker: Soetomo ↔ RSSA Malang ↔ BGSi Sardjito",
                }[x],
            )
        with col_key:
            key_mode = st.radio(
                "Tata Kelola Kunci Kriptografi FHE:",
                options=["multiparty_3p", "single_key"],
                format_func=lambda x: (
                    "Threshold Multiparty BFV (Kuorum 3-RS: Soetomo + RSSA Malang + BGSi Sardjito)"
                    if x == "multiparty_3p"
                    else "Single-Key BFV (RSUD Dr. Soetomo → Cloud FHE Worker)"
                ),
            )

        if st.button("🔐 Jalankan Enkripsi BFV + Filter Homomorfik ADD-IN + Prediksi ML", type="primary"):
            with st.spinner("Menjalankan seremoni kunci OpenFHE BFV-RNS dan sirkuit homomorfik ADD-IN..."):
                ctx = PRISMContextManager()
                if key_mode == "multiparty_3p":
                    ceremony = ctx.setup_multiparty(
                        ["RSUD_Dr_Soetomo_Surabaya", "RSSA_Malang", "RSUP_Dr_Sardjito_BGSi"]
                    )
                else:
                    ceremony = ctx.setup_single_key("RSUD_Dr_Soetomo_Surabaya")

                grid = CanonicalVariantGrid()
                if fhe_scenario == "trio_recessive_pla2g6":
                    bench = cases["soetomo_pla2g6_trio"]
                    v_df, s_names, s_gts = parse_vcf_text(bench.vcf_text)
                    grid.register_variants(v_df)

                    b0_p, b1_p = grid.encode_sample_genotypes(s_gts[s_names[0]])
                    b0_f, b1_f = grid.encode_sample_genotypes(s_gts[s_names[1]])
                    b0_m, b1_m = grid.encode_sample_genotypes(s_gts[s_names[2]])

                    enc_p = encrypt_sample_bits(ctx, s_names[0], "RSUD_Dr_Soetomo", b0_p, b1_p)
                    enc_f = encrypt_sample_bits(ctx, s_names[1], "RSUD_Dr_Soetomo", b0_f, b1_f)
                    enc_m = encrypt_sample_bits(ctx, s_names[2], "RSUD_Dr_Soetomo", b0_m, b1_m)

                    fhe_out = run_recessive_trio_addin(ctx, enc_p, enc_f, enc_m)
                    hpo_terms = bench.patient_hpo_terms

                elif fhe_scenario == "denovo_scn1a_cross_rs":
                    bench = cases["jatim_sardjito_denovo"]
                    v_df, s_names, s_gts = parse_vcf_text(bench.vcf_text)
                    grid.register_variants(v_df)

                    b0_p, b1_p = grid.encode_sample_genotypes(s_gts[s_names[0]])
                    b0_f, b1_f = grid.encode_sample_genotypes(s_gts[s_names[1]])
                    b0_m, b1_m = grid.encode_sample_genotypes(s_gts[s_names[2]])
                    b0_ctrl, b1_ctrl = grid.encode_sample_genotypes(
                        bench.partner_hospital_genotypes["RSSA_MALANG_UNAFFECTED_CTRL"]
                    )

                    enc_p = encrypt_sample_bits(ctx, s_names[0], "RSUD_Dr_Soetomo", b0_p, b1_p)
                    enc_f = encrypt_sample_bits(ctx, s_names[1], "RSUD_Dr_Soetomo", b0_f, b1_f)
                    enc_m = encrypt_sample_bits(ctx, s_names[2], "RSUD_Dr_Soetomo", b0_m, b1_m)
                    enc_ctrl = encrypt_sample_bits(ctx, "CTRL_RSSA", "RSSA_Malang", b0_ctrl, b1_ctrl)

                    fhe_out = run_denovo_addin(
                        ctx,
                        affected_samples=[enc_p],
                        unaffected_samples=[enc_f, enc_m, enc_ctrl],
                    )
                    hpo_terms = bench.patient_hpo_terms

                else:  # cross_hospital_pla2g6_match
                    bench = cases["soetomo_pla2g6_trio"]
                    v_df, s_names, s_gts = parse_vcf_text(bench.vcf_text)
                    grid.register_variants(v_df)

                    b0_s1, b1_s1 = grid.encode_sample_genotypes(s_gts[s_names[0]])
                    b0_s2, b1_s2 = grid.encode_sample_genotypes(
                        bench.partner_hospital_genotypes["RSSA_MALANG_CASE"]
                    )
                    b0_s3, b1_s3 = grid.encode_sample_genotypes(
                        bench.partner_hospital_genotypes["SARDJITO_BGSI_HUB"]
                    )

                    enc_s1 = encrypt_sample_bits(ctx, "CASE_SOETOMO", "RSUD_Dr_Soetomo", b0_s1, b1_s1)
                    enc_s2 = encrypt_sample_bits(ctx, "CASE_RSSA", "RSSA_Malang", b0_s2, b1_s2)
                    enc_s3 = encrypt_sample_bits(ctx, "CASE_SARDJITO", "RSUP_Dr_Sardjito", b0_s3, b1_s3)

                    fhe_out = run_cross_hospital_shared_variant_addin(
                        ctx,
                        hospital_affected_samples=[enc_s1, enc_s2, enc_s3],
                    )
                    hpo_terms = bench.patient_hpo_terms

                candidates_df = grid.decode_candidate_slots(fhe_out.matching_slots)
                scored_fhe = model.predict_variants(candidates_df, patient_hpo_terms=hpo_terms)

                st.session_state["fhe_telemetry"] = (ceremony, fhe_out, scored_fhe)

        if "fhe_telemetry" in st.session_state:
            ceremony, fhe_out, scored_fhe = st.session_state["fhe_telemetry"]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Waktu Key Ceremony", f"{ceremony.keygen_time_ms:.1f} ms")
            k2.metric("Runtime Filter FHE ADD-IN", f"{fhe_out.filter_runtime_ms:.1f} ms")
            k3.metric("Runtime Dekripsi Kuorum", f"{fhe_out.decrypt_runtime_ms:.1f} ms")
            k4.metric(
                "Penyusutan Varian (Privasi Terjaga)",
                f"{fhe_out.active_slots} → {len(fhe_out.matching_slots)} kandidat",
            )

            st.info(
                f"**Telemetri Kriptografi OpenFHE BFV-RNS**\n"
                f"- **Mode Kunci**: `{ceremony.mode}`\n"
                f"- **Anggota Kuorum**: `{', '.join(ceremony.party_names)}`\n"
                f"- **Parameter BFVRNS**: `RingDim={ceremony.ring_dimension}`, "
                f"`PlaintextModulus={ceremony.plaintext_modulus}`, `multDepth={ceremony.multiplicative_depth}`\n"
                f"- **Indeks Kandidat Lolos (`slot == 0`)**: `{fhe_out.matching_slots}`\n"
                f"- **Sampel 15 Slot Pertama Pasca-Blinding E(r)**: `{fhe_out.decrypted_preview[:15]}` *(nilai non-nol acak = genotipe pasien terlindungi)*"
            )
            st.markdown("#### Hasil Prioritisasi ML GenoRare pada Kandidat yang Lolos Filter FHE")
            render_candidate_inspector(model, scored_fhe, key_prefix="mode2")

    # -------------------------------------------------------------------------
    # TAB 3: VALIDATED REFERENCES
    # -------------------------------------------------------------------------
    with tab_refs:
        st.subheader("Landasan Literatur Ilmiah (Jawa Timur & Nasional) serta Regulasi")
        st.markdown(
            """
1. **RSUD Dr. Soetomo Surabaya / FK Universitas Airlangga — Neurodegenerasi Genetik Langka `PLA2G6` (`PMC9842998`)**  
   *Widianti N, Hanindita MH, Widjaja NA, Irawan R.* "PLA2G6-Associated Neurodegeneration: A Rare Case Report of Neurodegeneration with Brain Iron Accumulation in Children." [https://pmc.ncbi.nlm.nih.gov/articles/PMC9842998/](https://pmc.ncbi.nlm.nih.gov/articles/PMC9842998/)
2. **RSUD Dr. Soetomo Surabaya / FK Universitas Airlangga — Tantangan Diagnostik Genetik *Congenital Hyperinsulinism* (2026)**  
   *Fiasry D, Kurnia R, Hisbiyah Y, Faizi M, Rochmah N.* "Case series of congenital hyperinsulinism: clinical presentation, diagnostic challenges, and management in a resource-limited setting." *Romanian Journal of Pediatrics*, 75(3), 167–174 (2026).
3. **RSUD Dr. Soetomo Surabaya / FK Universitas Airlangga — Varian *Rare Missense* Anak di Surabaya (2026)**  
   *Noviandi R, Alwi ZB, Setiawati Y, dkk.* "Rare VDR variant rs1338135647 and lower vitamin D levels in autism spectrum disorder: An exploratory case-control study in Indonesian children." *Biomolecules and Biomedicine (BJBMS)* (2026).
4. **Hub Penyakit Langka Nasional BGSi RSUP Dr. Sardjito — WES & Tantangan VUS di Indonesia (`PMC12302292`)**  
   *Triono A, Iskandar K, Gunadi, Herini ES, dkk.* "Exome sequencing facilitates personalized treatment in developmental and epileptic encephalopathy patients: transforming current clinical practice in Indonesia." (2025). [https://pmc.ncbi.nlm.nih.gov/articles/PMC12302292/](https://pmc.ncbi.nlm.nih.gov/articles/PMC12302292/)
5. **Fondasi Kriptografi PRISM — Threshold FHE `BFV-RNS` `ADD-IN` (`PMC12512125`)**  
   *Akkaya G, Erdoğmuş N, Akgün M.* "PRISM: privacy-preserving rare disease analysis using fully homomorphic encryption." *Bioinformatics* 41(10):btaf468 (2025). [https://pmc.ncbi.nlm.nih.gov/articles/PMC12512125/](https://pmc.ncbi.nlm.nih.gov/articles/PMC12512125/) & [https://github.com/mdppml/PRISM](https://github.com/mdppml/PRISM)
6. **Regulasi Nasional — UU Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi (UU PDP) Pasal 4 ayat (2) huruf c**  
   Menetapkan **data genetika** sebagai *Data Pribadi Spesifik* yang wajib dilindungi secara ketat dalam pemrosesan lintas-*Pengendali Data Pribadi* (mis. RSUD Pemprov Jawa Timur ↔ RS Vertikal Kemenkes RI).
"""
        )


if __name__ == "__main__":
    main()
