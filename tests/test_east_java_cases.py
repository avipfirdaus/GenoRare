"""End-to-end clinical scenario tests grounded in RSUD Dr. Soetomo Surabaya & BGSi Rare Disease Hub literature."""

from __future__ import annotations

import pytest

from genorare.data.canonical_grid import CanonicalVariantGrid, parse_vcf_text
from genorare.data.synthetic_cases import (
    build_jatim_sardjito_denovo_case,
    build_soetomo_pla2g6_trio_case,
    build_unair_chi_singleton_case,
)
from genorare.fhe.context import PRISMContextManager
from genorare.fhe.encoder import encrypt_sample_bits
from genorare.fhe.prism_addin import (
    run_cross_hospital_shared_variant_addin,
    run_denovo_addin,
    run_recessive_trio_addin,
)
from genorare.ml.model import GenoRarePathogenicityModel


@pytest.fixture(scope="module")
def ml_engine() -> GenoRarePathogenicityModel:
    engine = GenoRarePathogenicityModel(random_state=42)
    engine.fit_and_evaluate()
    return engine


@pytest.fixture(scope="module")
def jatim_consortium_fhe() -> PRISMContextManager:
    ctx = PRISMContextManager()
    ctx.setup_multiparty(["RSUD_Dr_Soetomo_Surabaya", "RSSA_Malang", "RSUP_Dr_Sardjito_BGSi"])
    return ctx


def test_case1_soetomo_pla2g6_autosomal_recessive_trio_and_cross_hospital(
    ml_engine: GenoRarePathogenicityModel,
    jatim_consortium_fhe: PRISMContextManager,
) -> None:
    """Verify RSUD Dr. Soetomo PLA2G6 NBIA-PLAN case (PMC9842998) across encrypted Trio + ML ranking."""
    case = build_soetomo_pla2g6_trio_case()
    v_df, s_names, s_gts = parse_vcf_text(case.vcf_text)

    grid = CanonicalVariantGrid()
    grid.register_variants(v_df)
    assert grid.active_slots > 150

    b0_p, b1_p = grid.encode_sample_genotypes(s_gts[s_names[0]])
    b0_f, b1_f = grid.encode_sample_genotypes(s_gts[s_names[1]])
    b0_m, b1_m = grid.encode_sample_genotypes(s_gts[s_names[2]])

    enc_p = encrypt_sample_bits(jatim_consortium_fhe, s_names[0], "RSUD_Dr_Soetomo", b0_p, b1_p)
    enc_f = encrypt_sample_bits(jatim_consortium_fhe, s_names[1], "RSUD_Dr_Soetomo", b0_f, b1_f)
    enc_m = encrypt_sample_bits(jatim_consortium_fhe, s_names[2], "RSUD_Dr_Soetomo", b0_m, b1_m)

    fhe_res = run_recessive_trio_addin(jatim_consortium_fhe, enc_p, enc_f, enc_m)
    candidates = grid.decode_candidate_slots(fhe_res.matching_slots)

    # Only the 4 recessive variants (PLA2G6 + MUC12 + 2 planted recessive Asian polymorphism decoys) pass FHE!
    assert len(candidates) == 4
    assert case.causal_locus_key in set(candidates["locus_key"])

    # ML + HPO must rank PLA2G6 #1 and demote MUC12 & Asian polymorphism decoys!
    scored = ml_engine.predict_variants(candidates, patient_hpo_terms=case.patient_hpo_terms)
    top_hit = scored.iloc[0]
    assert top_hit["gene"] == "PLA2G6"
    assert top_hit["locus_key"] == case.causal_locus_key
    assert top_hit["priority_rank"] == 1
    assert top_hit["ml_pathogenicity_prob"] >= 0.85

    # Cross-hospital encrypted match across Soetomo, RSSA Malang, and Sardjito BGSi Hub
    b0_rssa, b1_rssa = grid.encode_sample_genotypes(case.partner_hospital_genotypes["RSSA_MALANG_CASE"])
    b0_sard, b1_sard = grid.encode_sample_genotypes(case.partner_hospital_genotypes["SARDJITO_BGSI_HUB"])
    enc_rssa = encrypt_sample_bits(jatim_consortium_fhe, "RSSA", "RSSA_Malang", b0_rssa, b1_rssa)
    enc_sard = encrypt_sample_bits(jatim_consortium_fhe, "SARDJITO", "RSUP_Dr_Sardjito", b0_sard, b1_sard)

    cross_res = run_cross_hospital_shared_variant_addin(
        jatim_consortium_fhe,
        hospital_affected_samples=[enc_p, enc_rssa, enc_sard],
    )
    cross_candidates = grid.decode_candidate_slots(cross_res.matching_slots)
    assert list(cross_candidates["locus_key"]) == [case.causal_locus_key]


def test_case2_unair_congenital_hyperinsulinism_singleton_mode1(
    ml_engine: GenoRarePathogenicityModel,
) -> None:
    """Verify FK Unair / RSUD Dr. Soetomo CHI singleton neonate case (Romanian J Pediatr 2026) in Mode 1."""
    case = build_unair_chi_singleton_case()
    v_df, _s_names, _s_gts = parse_vcf_text(case.vcf_text)
    proband_df = v_df[~v_df["proband_gt"].isin(["0/0", "./."])].copy()

    scored = ml_engine.predict_variants(proband_df, patient_hpo_terms=case.patient_hpo_terms)
    top_hit = scored.iloc[0]
    assert top_hit["gene"] == "ABCC8"
    assert top_hit["locus_key"] == case.causal_locus_key
    assert top_hit["ml_pathogenicity_prob"] >= 0.85


def test_case3_jatim_sardjito_denovo_scn1a_encephalopathy(
    ml_engine: GenoRarePathogenicityModel,
    jatim_consortium_fhe: PRISMContextManager,
) -> None:
    """Verify De Novo SCN1A DEE case (PMC12302292) across Trio + Cross-Hospital unaffected control."""
    case = build_jatim_sardjito_denovo_case()
    v_df, s_names, s_gts = parse_vcf_text(case.vcf_text)

    grid = CanonicalVariantGrid()
    grid.register_variants(v_df)

    b0_p, b1_p = grid.encode_sample_genotypes(s_gts[s_names[0]])
    b0_f, b1_f = grid.encode_sample_genotypes(s_gts[s_names[1]])
    b0_m, b1_m = grid.encode_sample_genotypes(s_gts[s_names[2]])
    b0_c, b1_c = grid.encode_sample_genotypes(
        case.partner_hospital_genotypes["RSSA_MALANG_UNAFFECTED_CTRL"]
    )

    enc_p = encrypt_sample_bits(jatim_consortium_fhe, s_names[0], "Soetomo", b0_p, b1_p)
    enc_f = encrypt_sample_bits(jatim_consortium_fhe, s_names[1], "Soetomo", b0_f, b1_f)
    enc_m = encrypt_sample_bits(jatim_consortium_fhe, s_names[2], "Soetomo", b0_m, b1_m)
    enc_c = encrypt_sample_bits(jatim_consortium_fhe, "CTRL_RSSA", "RSSA_Malang", b0_c, b1_c)

    fhe_res = run_denovo_addin(
        jatim_consortium_fhe,
        affected_samples=[enc_p],
        unaffected_samples=[enc_f, enc_m, enc_c],
    )
    candidates = grid.decode_candidate_slots(fhe_res.matching_slots)
    assert case.causal_locus_key in set(candidates["locus_key"])

    scored = ml_engine.predict_variants(candidates, patient_hpo_terms=case.patient_hpo_terms)
    assert scored.iloc[0]["gene"] == "SCN1A"
    assert scored.iloc[0]["locus_key"] == case.causal_locus_key
