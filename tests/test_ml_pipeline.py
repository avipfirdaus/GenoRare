"""Unit tests for GenoRare LightGBM Pathogenicity Model, TreeSHAP additivity, and ACMG tags."""

from __future__ import annotations

import pandas as pd
import pytest

from genorare.ml.explain_acmg import explain_single_variant
from genorare.ml.model import GenoRarePathogenicityModel


@pytest.fixture(scope="module")
def trained_model() -> GenoRarePathogenicityModel:
    model = GenoRarePathogenicityModel(random_state=42)
    model.fit_and_evaluate()
    return model


def test_ml_evaluation_metrics_and_asian_vus_specificity(
    trained_model: GenoRarePathogenicityModel,
) -> None:
    metrics = trained_model.metrics
    assert metrics is not None
    assert metrics.roc_auc >= 0.90
    assert metrics.pr_auc >= 0.90
    assert metrics.f1_score >= 0.85
    # Verify high specificity against Indonesian/East Asian enriched benign polymorphisms
    assert metrics.asian_polymorphism_specificity >= 0.90


def test_treeshap_additivity_and_acmg_mapping(
    trained_model: GenoRarePathogenicityModel,
) -> None:
    test_variants = pd.DataFrame(
        [
            {
                "locus_key": "2:166045210:C:T",
                "gene": "SCN1A",
                "hgvs": "c.1837C>T(p.Arg613Ter)",
                "consequence": "stop_gained",
                "phylop_score": 8.7,
                "gerp_rs": 5.6,
                "in_silico_damage": 0.98,
                "grantham_norm": 0.95,
                "is_critical_domain": 1,
                "gnomad_af_global": 0.0,
                "gnomad_af_eas": 0.0,
                "gene_pli": 1.0,
                "cadd_phred": 41.0,
                "proband_gt": "0/1",
            },
            {
                "locus_key": "12:48239000:G:A",
                "gene": "VDR",
                "hgvs": "c.900G>A(p.LocalAsianBenign)",
                "consequence": "missense_variant",
                "phylop_score": 4.9,
                "gerp_rs": 3.5,
                "in_silico_damage": 0.58,
                "grantham_norm": 0.45,
                "is_critical_domain": 0,
                "gnomad_af_global": 0.0005,
                "gnomad_af_eas": 0.062,  # >5% in East/Southeast Asia -> BA1!
                "gene_pli": 0.55,
                "cadd_phred": 20.5,
                "proband_gt": "0/1",
            },
        ]
    )

    scored = trained_model.predict_variants(
        test_variants,
        patient_hpo_terms=["HP:0001250", "HP:0001263"],
    )
    assert scored.iloc[0]["gene"] == "SCN1A"
    assert scored.iloc[0]["ml_pathogenicity_prob"] >= 0.85
    assert "BA1" in scored.iloc[1]["clinical_tier"]

    exp_top = explain_single_variant(trained_model, scored, row_index=0)
    shap_sum = sum(float(c["shap_log_odds"]) for c in exp_top.feature_contributions)
    assert abs((exp_top.base_value_log_odds + shap_sum) - exp_top.predicted_log_odds) < 1e-2
    assert any(t.startswith("PVS1_candidate") for t in exp_top.acmg_tags)
    assert any(t.startswith("PM2_supporting") for t in exp_top.acmg_tags)
    assert any(t.startswith("PP3_supporting") for t in exp_top.acmg_tags)
    assert any(t.startswith("PP4_supporting") for t in exp_top.acmg_tags)

    exp_benign = explain_single_variant(trained_model, scored, row_index=1)
    assert any(t.startswith("BA1") for t in exp_benign.acmg_tags)
