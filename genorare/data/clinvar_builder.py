"""Curated ClinVar-like Rare Disease Variant Training Dataset Builder with Southeast/East Asian AF Calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd


CONSEQUENCE_TYPES = (
    "stop_gained",
    "frameshift_variant",
    "splice_acceptor_variant",
    "missense_variant",
    "splice_region_variant",
    "synonymous_variant",
)


def build_clinvar_training_dataset(n_samples: int = 4000, seed: int = 42) -> pd.DataFrame:
    """Generate a biologically calibrated rare-disease variant dataset modeled on ClinVar + gnomAD EAS.

    Specifically includes an 'Indonesian / Southeast-East Asian VUS population-bias' archetype:
    variants that appear rare in Euro-centric global cohorts (AF_GLOBAL ~ 0.0002 - 0.0015)
    but are common benign local polymorphisms in East/Southeast Asia (AF_EAS ~ 0.015 - 0.09).
    """
    rng = np.random.default_rng(seed)
    rows = []

    # Archetype proportions:
    # 0: True Pathogenic LoF (nonsense/frameshift/canonical splice) - 16%
    # 1: True Pathogenic Missense (conserved catalytic/transmembrane domain) - 24%
    # 2: True Pathogenic Splice/Moderate Missense - 8%
    # 3: Benign Common Global Variant - 16%
    # 4: Benign Indonesian/Asian Enriched Polymorphism ('VUS Trap') - 16%
    # 5: Benign Rare Missense / Synonymous / Splice-region - 20%
    probs = [0.16, 0.24, 0.08, 0.16, 0.16, 0.20]
    archetypes = rng.choice(len(probs), size=n_samples, p=probs)

    for idx, arch in enumerate(archetypes):
        if arch == 0:  # Pathogenic LoF
            consequence = rng.choice(["stop_gained", "frameshift_variant", "splice_acceptor_variant"])
            phylop = float(np.clip(rng.normal(7.2, 1.6), 1.5, 10.0))
            gerp = float(np.clip(rng.normal(5.1, 0.8), 1.0, 6.17))
            damage = float(np.clip(rng.normal(0.92, 0.06), 0.70, 1.0))
            grantham = float(np.clip(rng.normal(0.85, 0.12), 0.4, 1.0))
            domain = int(rng.random() < 0.75)
            af_global = float(rng.choice([0.0, 1e-6, 5e-6, 2e-5]))
            af_eas = float(af_global * rng.uniform(0.5, 2.0))
            pli = float(np.clip(rng.beta(6.0, 1.5), 0.35, 1.0))
            cadd = float(np.clip(rng.normal(35.0, 4.0), 23.0, 50.0))
            label = 1 if rng.random() < 0.97 else 0

        elif arch == 1:  # Pathogenic Missense in Critical Domain (e.g. PLA2G6, ABCC8, GBE1 R198T)
            consequence = "missense_variant"
            phylop = float(np.clip(rng.normal(7.8, 1.3), 2.5, 10.0))
            gerp = float(np.clip(rng.normal(5.3, 0.6), 2.0, 6.17))
            damage = float(np.clip(rng.normal(0.87, 0.08), 0.58, 1.0))
            grantham = float(np.clip(rng.normal(0.68, 0.18), 0.20, 1.0))
            domain = int(rng.random() < 0.88)
            af_global = float(rng.uniform(0.0, 6e-5))
            af_eas = float(rng.uniform(0.0, 8e-5))
            pli = float(np.clip(rng.beta(3.5, 2.0), 0.20, 1.0))
            cadd = float(np.clip(rng.normal(28.5, 3.2), 20.0, 40.0))
            label = 1 if rng.random() < 0.94 else 0

        elif arch == 2:  # Pathogenic Non-canonical Splice / Moderate Domain Missense
            consequence = rng.choice(["splice_region_variant", "missense_variant"])
            phylop = float(np.clip(rng.normal(5.8, 1.4), 1.5, 9.5))
            gerp = float(np.clip(rng.normal(4.4, 0.9), 1.0, 6.0))
            damage = float(np.clip(rng.normal(0.76, 0.09), 0.50, 0.96))
            grantham = float(np.clip(rng.normal(0.55, 0.18), 0.15, 0.95))
            domain = int(rng.random() < 0.60)
            af_global = float(rng.uniform(0.0, 1.2e-4))
            af_eas = float(rng.uniform(0.0, 1.5e-4))
            pli = float(np.clip(rng.beta(3.0, 2.2), 0.15, 1.0))
            cadd = float(np.clip(rng.normal(24.5, 2.8), 18.0, 34.0))
            label = 1 if rng.random() < 0.84 else 0

        elif arch == 3:  # Benign Common Global Variant
            consequence = rng.choice(["missense_variant", "synonymous_variant", "splice_region_variant"])
            phylop = float(np.clip(rng.normal(1.2, 1.8), -3.0, 6.0))
            gerp = float(np.clip(rng.normal(0.5, 1.6), -4.0, 4.5))
            damage = float(np.clip(rng.normal(0.22, 0.15), 0.0, 0.65))
            grantham = float(np.clip(rng.normal(0.28, 0.18), 0.0, 0.80))
            domain = int(rng.random() < 0.12)
            af_global = float(rng.uniform(0.005, 0.048))
            af_eas = float(np.clip(af_global * rng.uniform(0.6, 1.6), 0.003, 0.08))
            pli = float(np.clip(rng.beta(1.8, 3.5), 0.0, 0.95))
            cadd = float(np.clip(rng.normal(9.5, 4.5), 0.5, 21.0))
            label = 0

        elif arch == 4:  # Indonesian / Southeast-East Asian Enriched Benign Polymorphism ('VUS Trap')
            # Looks moderately conserved & globally rare (<0.15%), but AF_EAS is 1.2% - 8.5% -> Benign!
            consequence = "missense_variant"
            phylop = float(np.clip(rng.normal(4.2, 1.8), -1.0, 8.2))
            gerp = float(np.clip(rng.normal(3.1, 1.3), -1.0, 5.4))
            damage = float(np.clip(rng.normal(0.54, 0.17), 0.15, 0.85))
            grantham = float(np.clip(rng.normal(0.45, 0.19), 0.05, 0.88))
            domain = int(rng.random() < 0.30)
            af_global = float(rng.uniform(0.00015, 0.0018))
            af_eas = float(rng.uniform(0.012, 0.085))
            pli = float(np.clip(rng.beta(2.5, 2.5), 0.05, 0.98))
            cadd = float(np.clip(rng.normal(19.5, 4.2), 8.0, 27.5))
            label = 0

        else:  # Benign Rare Missense / Synonymous / Non-conserved Variant
            consequence = rng.choice(
                ["missense_variant", "synonymous_variant", "splice_region_variant"],
                p=[0.55, 0.30, 0.15],
            )
            phylop = float(np.clip(rng.normal(1.6, 1.7), -3.5, 5.5))
            gerp = float(np.clip(rng.normal(1.1, 1.5), -4.0, 4.2))
            damage = float(np.clip(rng.normal(0.26, 0.16), 0.0, 0.62))
            grantham = float(np.clip(rng.normal(0.25, 0.17), 0.0, 0.72))
            domain = int(rng.random() < 0.15)
            af_global = float(rng.uniform(0.0, 0.0025))
            af_eas = float(rng.uniform(0.0, 0.0040))
            pli = float(np.clip(rng.beta(2.0, 3.0), 0.0, 0.95))
            cadd = float(np.clip(rng.normal(12.0, 4.5), 1.0, 22.5))
            label = 0 if rng.random() < 0.96 else 1

        rows.append(
            {
                "variant_id": f"CLINVAR_SYN_{idx:05d}",
                "consequence": consequence,
                "phylop_score": round(phylop, 4),
                "gerp_rs": round(gerp, 4),
                "in_silico_damage": round(damage, 4),
                "grantham_norm": round(grantham, 4),
                "is_critical_domain": domain,
                "gnomad_af_global": af_global,
                "gnomad_af_eas": af_eas,
                "gene_pli": round(pli, 4),
                "cadd_phred": round(cadd, 3),
                "is_pathogenic": int(label),
            }
        )

    return pd.DataFrame(rows)
