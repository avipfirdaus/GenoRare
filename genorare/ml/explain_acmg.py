"""TreeSHAP Variant Feature Attribution & Semi-Automated ACMG/AMP Evidence Helper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import numpy as np
import pandas as pd
import shap

from genorare.ml.features import (
    FEATURE_COLUMNS,
    FEATURE_DISPLAY_NAMES,
    LOF_CONSEQUENCES,
    extract_feature_matrix,
)
from genorare.ml.model import GenoRarePathogenicityModel


@dataclass
class VariantExplanation:
    locus_key: str
    gene: str
    ml_probability: float
    base_value_log_odds: float
    predicted_log_odds: float
    feature_contributions: List[Dict[str, object]]
    acmg_tags: List[str]
    clinical_summary_id: str


def suggest_acmg_evidence_tags(variant_row: pd.Series) -> List[str]:
    """Derive semi-automated ACMG/AMP helper tags for clinical geneticist review."""
    tags: List[str] = []
    consequence = str(variant_row.get("consequence", "")).lower()
    af_global = float(variant_row.get("gnomad_af_global", 0.0))
    af_eas = float(variant_row.get("gnomad_af_eas", 0.0))
    pli = float(variant_row.get("gene_pli", 0.0))
    domain = int(variant_row.get("is_critical_domain", 0))
    ml_prob = float(variant_row.get("ml_pathogenicity_prob", 0.0))
    hpo_score = float(variant_row.get("hpo_match_score", 0.0))

    # Benign population frequency criteria (including regional Asian allele frequency!)
    if af_global >= 0.05 or af_eas >= 0.05:
        tags.append("BA1 (AF >= 5% Global/Asia — Polimorfisme Jinak)")
        return tags
    if af_global >= 0.01 or af_eas >= 0.01:
        tags.append("BS1 (AF >= 1% Global/Asia — Bukti Kuat Jinak Regional)")

    # Pathogenic criteria helpers
    if consequence in LOF_CONSEQUENCES and pli >= 0.85:
        tags.append("PVS1_candidate (Null/Truncating pada Gen Intoleran LoF)")
    if af_global < 0.0001 and af_eas < 0.0005:
        tags.append("PM2_supporting (Sangat Langka di gnomAD Global & Asia)")
    if domain == 1 and af_eas < 0.005:
        tags.append("PM1_supporting (Domain Katalitik/Fungsional Kritis)")
    if ml_prob >= 0.80:
        tags.append("PP3_supporting (Konsensus Komputasional ML Patogenik Tinggi)")
    elif ml_prob <= 0.15:
        tags.append("BP4_supporting (Konsensus Komputasional ML Jinak)")
    if hpo_score >= 0.65:
        tags.append("PP4_supporting (Kesesuaian Spesifik Fenotipe Klinis HPO)")

    return tags if tags else ["Uncertain / Memerlukan Evaluasi Bukti Tambahan"]


def explain_single_variant(
    model: GenoRarePathogenicityModel,
    scored_variants_df: pd.DataFrame,
    row_index: int = 0,
) -> VariantExplanation:
    """Compute exact TreeSHAP feature attributions and ACMG clinical rationale for a candidate variant."""
    model.ensure_fitted()
    row = scored_variants_df.iloc[row_index]
    single_df = scored_variants_df.iloc[[row_index]]
    X_single = extract_feature_matrix(single_df)

    explainer = shap.TreeExplainer(model.estimator.booster_)
    shap_vals = explainer.shap_values(X_single)
    # In newer SHAP / LightGBM binary classification, shap_values can be (1, n_features) or list of 2 arrays
    if isinstance(shap_vals, list):
        sv = np.asarray(shap_vals[1])[0]
        base_val = float(np.asarray(explainer.expected_value)[1])
    else:
        arr = np.asarray(shap_vals)
        if arr.ndim == 3:
            sv = arr[0, :, 1]
            base_val = float(np.asarray(explainer.expected_value)[1])
        else:
            sv = arr[0]
            ev = explainer.expected_value
            base_val = float(ev[0] if isinstance(ev, (list, np.ndarray)) else ev)

    contribs: List[Dict[str, object]] = []
    for feat_idx, col in enumerate(FEATURE_COLUMNS):
        contribs.append(
            {
                "feature": col,
                "display_name": FEATURE_DISPLAY_NAMES.get(col, col),
                "feature_value": round(float(X_single.iloc[0, feat_idx]), 4),
                "shap_log_odds": round(float(sv[feat_idx]), 4),
                "direction": "Mendorong Patogenik (+)" if sv[feat_idx] >= 0 else "Mendorong Jinak (-)",
            }
        )

    contribs.sort(key=lambda d: abs(float(d["shap_log_odds"])), reverse=True)
    acmg_tags = suggest_acmg_evidence_tags(row)

    top_pos = [c["display_name"] for c in contribs if float(c["shap_log_odds"]) > 0.08][:3]
    top_neg = [c["display_name"] for c in contribs if float(c["shap_log_odds"]) < -0.08][:2]

    gene = str(row.get("gene", "UNKNOWN"))
    hgvs = str(row.get("hgvs", ""))
    ml_prob = float(row.get("ml_pathogenicity_prob", 0.0))

    summary_parts = [
        f"Varian {gene} {hgvs} memiliki probabilitas patogenisitas ML sebesar {ml_prob:.1%} ({row.get('clinical_tier', '')})."
    ]
    if top_pos:
        summary_parts.append("Faktor pendorong risiko utama: " + ", ".join(top_pos) + ".")
    if top_neg:
        summary_parts.append("Faktor penahan/jinak utama: " + ", ".join(top_neg) + ".")
    if row.get("matched_hpo_terms") and row.get("matched_hpo_terms") != "-":
        summary_parts.append(f"Cocok dengan gejala HPO pasien ({row.get('matched_hpo_terms')}).")

    return VariantExplanation(
        locus_key=str(row.get("locus_key", "")),
        gene=gene,
        ml_probability=ml_prob,
        base_value_log_odds=round(base_val, 4),
        predicted_log_odds=round(float(base_val + np.sum(sv)), 4),
        feature_contributions=contribs,
        acmg_tags=acmg_tags,
        clinical_summary_id=" ".join(summary_parts),
    )
