"""Genomic Variant Feature Engineering with Southeast/East Asian Allele Frequency Calibration."""

from __future__ import annotations

from typing import Dict, List
import numpy as np
import pandas as pd


LOF_CONSEQUENCES = {
    "stop_gained",
    "frameshift_variant",
    "splice_acceptor_variant",
    "splice_donor_variant",
    "start_lost",
}

FEATURE_COLUMNS: List[str] = [
    "is_lof_truncating",
    "is_missense",
    "is_splice_region",
    "is_synonymous",
    "phylop_score",
    "gerp_rs",
    "in_silico_damage",
    "grantham_norm",
    "is_critical_domain",
    "log10_af_global",
    "log10_af_eas",
    "eas_enrichment_ratio",
    "gene_pli",
    "cadd_phred",
]

FEATURE_DISPLAY_NAMES: Dict[str, str] = {
    "is_lof_truncating": "Mutasi Truncating / LoF (Nonsense/Frameshift/Splice)",
    "is_missense": "Mutasi Missense (Perubahan Asam Amino)",
    "is_splice_region": "Varian Area Splicing",
    "is_synonymous": "Varian Sinonim (Silent)",
    "phylop_score": "Konservasi Evolusioner (PhyloP)",
    "gerp_rs": "Kendala Seleksi Evolusi (GERP++)",
    "in_silico_damage": "Skor Dampak Fungsional Protein",
    "grantham_norm": "Jarak Fisikokimia Asam Amino (Grantham)",
    "is_critical_domain": "Domain Fungsional / Katalitik Kritis",
    "log10_af_global": "Log10 Frekuensi Alel Global (gnomAD)",
    "log10_af_eas": "Log10 Frekuensi Alel Asia Timur/Tenggara (AF_EAS)",
    "eas_enrichment_ratio": "Rasio Pengayaan Populasi Asia vs Global",
    "gene_pli": "Intoleransi Loss-of-Function Gen (pLI)",
    "cadd_phred": "Skor Deleteriousness Komposit (CADD Phred)",
}


def extract_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Transform raw variant metadata DataFrame into numerical ML feature matrix."""
    if df.empty:
        return pd.DataFrame(columns=FEATURE_COLUMNS)

    cons = df["consequence"].astype(str).str.lower()
    af_global = df["gnomad_af_global"].astype(float).clip(lower=0.0)
    af_eas = df["gnomad_af_eas"].astype(float).clip(lower=0.0)

    X = pd.DataFrame(index=df.index)
    X["is_lof_truncating"] = cons.isin(LOF_CONSEQUENCES).astype(float)
    X["is_missense"] = (cons == "missense_variant").astype(float)
    X["is_splice_region"] = (cons == "splice_region_variant").astype(float)
    X["is_synonymous"] = (cons == "synonymous_variant").astype(float)
    X["phylop_score"] = df["phylop_score"].astype(float)
    X["gerp_rs"] = df["gerp_rs"].astype(float)
    X["in_silico_damage"] = df["in_silico_damage"].astype(float)
    X["grantham_norm"] = df["grantham_norm"].astype(float)
    X["is_critical_domain"] = df["is_critical_domain"].astype(float)
    X["log10_af_global"] = np.log10(af_global + 1e-7)
    X["log10_af_eas"] = np.log10(af_eas + 1e-7)
    X["eas_enrichment_ratio"] = np.log10((af_eas + 1e-6) / (af_global + 1e-6))
    X["gene_pli"] = df["gene_pli"].astype(float)
    X["cadd_phred"] = df["cadd_phred"].astype(float)

    return X[FEATURE_COLUMNS]
