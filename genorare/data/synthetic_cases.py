"""Synthetic Clinical Benchmark Cases Grounded in East Java (RSUD Dr. Soetomo / FK Unair, RSSA Malang) & BGSi Literature."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import numpy as np


@dataclass
class ClinicalBenchmarkCase:
    """Self-contained clinical test scenario with VCF text, HPO terms, and optional partner hospital cohorts."""

    case_id: str
    title: str
    institution_context: str
    reference_citation: str
    inheritance_mode: str  # "recessive", "dominant", "denovo", or "singleton"
    patient_hpo_terms: List[str]
    causal_gene: str
    causal_locus_key: str
    vcf_text: str
    partner_hospital_genotypes: Dict[str, Dict[str, str]]


def _format_vcf_header(samples: List[str]) -> str:
    sample_cols = "\t".join(samples)
    return (
        "##fileformat=VCFv4.2\n"
        "##source=GenoRare_EastJava_Clinical_Benchmark\n"
        "##reference=GRCh38\n"
        f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{sample_cols}\n"
    )


def _generate_background_vcf_lines(
    rng: np.random.Generator,
    n_variants: int,
    samples: List[str],
    include_asian_vus_decoys: bool = True,
) -> List[str]:
    """Generate realistic background exome variants (benign rare, non-segregating carriers, Asian VUS decoys)."""
    bg_genes = ["MUC12", "UBXN11", "TTN", "OBSCN", "SYNE1", "NEB", "RYR1", "PAH", "GBE1", "VDR"]
    bases = ["A", "C", "G", "T"]
    lines: List[str] = []

    for i in range(n_variants):
        chrom = str((i % 22) + 1)
        pos = 100_000 + i * 1373
        ref = bases[i % 4]
        alt = bases[(i + 1 + (i % 3)) % 4]
        gene = bg_genes[i % len(bg_genes)]

        if include_asian_vus_decoys and i < 6:
            # Deceptive Asian/Indonesian benign polymorphism: looks conserved & globally rare,
            # and even happens to segregate recessively in 2 cases, but AF_EAS is 3.2% - 6.8%!
            consequence = "missense_variant"
            phylop = round(float(rng.uniform(4.8, 6.9)), 2)
            gerp = round(float(rng.uniform(3.6, 4.9)), 2)
            damage = round(float(rng.uniform(0.58, 0.75)), 2)
            grantham = round(float(rng.uniform(0.45, 0.70)), 2)
            domain = 1 if i % 2 == 0 else 0
            af_global = 0.0006
            af_eas = round(float(rng.uniform(0.032, 0.068)), 4)
            pli = 0.45
            cadd = round(float(rng.uniform(21.0, 25.0)), 1)
            hgvs = f"c.{300 + i * 7}{ref}>{alt}(p.AsianPolymorphism{i + 1})"
            if len(samples) == 3 and i < 2:
                gts = ["1/1", "0/1", "0/1"]  # Segregates recessively, testing ML's ability to reject Asian benign!
            else:
                gts = ["0/1"] + ["0/0"] * (len(samples) - 1)
        else:
            consequence = str(rng.choice(["missense_variant", "synonymous_variant", "splice_region_variant"]))
            phylop = round(float(rng.uniform(-1.5, 4.2)), 2)
            gerp = round(float(rng.uniform(-2.0, 3.2)), 2)
            damage = round(float(rng.uniform(0.05, 0.48)), 2)
            grantham = round(float(rng.uniform(0.05, 0.45)), 2)
            domain = 0
            af_global = round(float(rng.uniform(0.0002, 0.018)), 5)
            af_eas = round(float(rng.uniform(0.0003, 0.025)), 5)
            pli = round(float(rng.uniform(0.05, 0.65)), 2)
            cadd = round(float(rng.uniform(4.0, 17.5)), 1)
            hgvs = f"c.{500 + i * 11}{ref}>{alt}"
            if len(samples) == 3:
                # Non-segregating trio combinations (e.g., 0/1 in proband & father, or 0/0 in proband)
                pattern_idx = i % 4
                if pattern_idx == 0:
                    gts = ["0/1", "0/1", "0/0"]
                elif pattern_idx == 1:
                    gts = ["0/1", "0/0", "0/1"]
                elif pattern_idx == 2:
                    gts = ["0/0", "0/1", "0/0"]
                else:
                    gts = ["1/1", "1/1", "0/1"]
            else:
                gts = ["0/1" if i % 3 != 0 else "1/1"]

        info = (
            f"GENE={gene};HGVS={hgvs};CONSEQUENCE={consequence};PHYLOP={phylop};GERP={gerp};"
            f"DAMAGE={damage};GRANTHAM={grantham};DOMAIN={domain};AF_GLOBAL={af_global};"
            f"AF_EAS={af_eas};PLI={pli};CADD={cadd}"
        )
        lines.append(
            f"{chrom}\t{pos}\trs_bg_{i:04d}\t{ref}\t{alt}\t99\tPASS\t{info}\tGT\t" + "\t".join(gts)
        )
    return lines


def build_soetomo_pla2g6_trio_case(n_background: int = 180) -> ClinicalBenchmarkCase:
    """Case 1: RSUD Dr. Soetomo Surabaya (Widianti et al., PMC9842998) — PLA2G6 Autosomal Recessive NBIA-PLAN."""
    rng = np.random.default_rng(202601)
    samples = ["PROBAND_SOETOMO", "FATHER", "MOTHER"]
    lines = _generate_background_vcf_lines(rng, n_background, samples)

    # Causal homozygous recessive PLA2G6 catalytic-domain missense variant (c.991G>T / p.Asp331Tyr)
    causal_info = (
        "GENE=PLA2G6;HGVS=c.991G>T(p.Asp331Tyr);CONSEQUENCE=missense_variant;"
        "PHYLOP=8.92;GERP=5.68;DAMAGE=0.95;GRANTHAM=0.80;DOMAIN=1;"
        "AF_GLOBAL=0.00001;AF_EAS=0.00002;PLI=0.68;CADD=32.4"
    )
    lines.append(f"22\t38129542\trs_pla2g6_plan\tG\tT\t99\tPASS\t{causal_info}\tGT\t1/1\t0/1\t0/1")

    # Also add a secondary plausible benign recessive candidate in MUC12 (like Table 2 of PRISM paper!)
    muc12_info = (
        "GENE=MUC12;HGVS=c.1420C>T(p.Ala474Val);CONSEQUENCE=missense_variant;"
        "PHYLOP=0.85;GERP=0.40;DAMAGE=0.21;GRANTHAM=0.32;DOMAIN=0;"
        "AF_GLOBAL=0.0012;AF_EAS=0.0028;PLI=0.01;CADD=10.8"
    )
    lines.append(f"7\t100635120\trs_muc12_benign\tC\tT\t99\tPASS\t{muc12_info}\tGT\t1/1\t0/1\t0/1")

    vcf_text = _format_vcf_header(samples) + "\n".join(lines) + "\n"
    return ClinicalBenchmarkCase(
        case_id="soetomo_pla2g6_trio",
        title="Kasus 1 (Trio Resesif): Neurodegenerasi Anak PLA2G6 — RSUD Dr. Soetomo Surabaya",
        institution_context="Dept. Ilmu Kesehatan Anak FK Unair / RSUD Dr. Soetomo Surabaya",
        reference_citation="Widianti N, Hanindita MH, Widjaja NA, Irawan R. PMC9842998 (PMID: 36694760)",
        inheritance_mode="recessive",
        patient_hpo_terms=["HP:0002376", "HP:0001250", "HP:0001272", "HP:0012444", "HP:0001252"],
        causal_gene="PLA2G6",
        causal_locus_key="22:38129542:G:T",
        vcf_text=vcf_text,
        partner_hospital_genotypes={
            "RSSA_MALANG_CASE": {"22:38129542:G:T": "0/1"},
            "SARDJITO_BGSI_HUB": {"22:38129542:G:T": "1/1"},
        },
    )


def build_unair_chi_singleton_case(n_background: int = 150) -> ClinicalBenchmarkCase:
    """Case 2: FK Unair / RSUD Dr. Soetomo (Fiasry, Faizi, Rochmah et al., Romanian J Pediatr 2026) — Singleton CHI."""
    rng = np.random.default_rng(202602)
    samples = ["PROBAND_CHI_SOETOMO"]
    lines = _generate_background_vcf_lines(rng, n_background, samples)

    # Pathogenic ABCC8 K-ATP channel mutation causing persistent Congenital Hyperinsulinism
    causal_info = (
        "GENE=ABCC8;HGVS=c.4414G>A(p.Asp1472Asn);CONSEQUENCE=missense_variant;"
        "PHYLOP=9.15;GERP=5.75;DAMAGE=0.96;GRANTHAM=0.72;DOMAIN=1;"
        "AF_GLOBAL=0.000008;AF_EAS=0.00001;PLI=0.74;CADD=34.1"
    )
    lines.append(f"11\t17415928\trs_abcc8_chi\tG\tA\t99\tPASS\t{causal_info}\tGT\t1/1")

    vcf_text = _format_vcf_header(samples) + "\n".join(lines) + "\n"
    return ClinicalBenchmarkCase(
        case_id="unair_chi_singleton",
        title="Kasus 2 (Singleton Neonatus): Congenital Hyperinsulinism ABCC8 — RSUD Dr. Soetomo",
        institution_context="Divisi Endokrinologi Anak FK Unair / RSUD Dr. Soetomo Surabaya",
        reference_citation="Fiasry D, Kurnia R, Hisbiyah Y, Faizi M, Rochmah N. Romanian J Pediatr 2026;75(3):167-174",
        inheritance_mode="singleton",
        patient_hpo_terms=["HP:0001943", "HP:0001250", "HP:0001254"],
        causal_gene="ABCC8",
        causal_locus_key="11:17415928:G:A",
        vcf_text=vcf_text,
        partner_hospital_genotypes={},
    )


def build_jatim_sardjito_denovo_case(n_background: int = 140) -> ClinicalBenchmarkCase:
    """Case 3: Cross-Hospital De Novo Epileptic Encephalopathy (RSUD Dr. Soetomo / RSSA <-> Hub BGSi Sardjito)."""
    rng = np.random.default_rng(202603)
    samples = ["PROBAND_EPILEPSY", "UNAFFECTED_FATHER", "UNAFFECTED_MOTHER"]
    lines = _generate_background_vcf_lines(rng, n_background, samples)

    # De novo SCN1A truncating variant (present in affected probands, absent 0/0 in unaffected parents)
    causal_info = (
        "GENE=SCN1A;HGVS=c.1837C>T(p.Arg613Ter);CONSEQUENCE=stop_gained;"
        "PHYLOP=8.65;GERP=5.61;DAMAGE=0.98;GRANTHAM=0.95;DOMAIN=1;"
        "AF_GLOBAL=0.0;AF_EAS=0.0;PLI=1.00;CADD=41.0"
    )
    lines.append(f"2\t166045210\trs_scn1a_denovo\tC\tT\t99\tPASS\t{causal_info}\tGT\t0/1\t0/0\t0/0")

    vcf_text = _format_vcf_header(samples) + "\n".join(lines) + "\n"
    return ClinicalBenchmarkCase(
        case_id="jatim_sardjito_denovo",
        title="Kasus 3 (De Novo & Kolaborasi Lintas-RS): Epileptic Encephalopathy SCN1A — Jatim ↔ BGSi Sardjito",
        institution_context="Kolaborasi Terenkripsi RSUD Dr. Soetomo / RSSA Malang ↔ Hub BGSi RSUP Dr. Sardjito",
        reference_citation="Triono A, Iskandar K, Gunadi, dkk. PMC12302292 (2025) & PRISM PMC12512125",
        inheritance_mode="denovo",
        patient_hpo_terms=["HP:0001250", "HP:0001263", "HP:0002373"],
        causal_gene="SCN1A",
        causal_locus_key="2:166045210:C:T",
        vcf_text=vcf_text,
        partner_hospital_genotypes={
            "SARDJITO_DEE_AFFECTED": {"2:166045210:C:T": "0/1"},
            "RSSA_MALANG_UNAFFECTED_CTRL": {},
        },
    )


def get_all_benchmark_cases() -> Dict[str, ClinicalBenchmarkCase]:
    cases = [
        build_soetomo_pla2g6_trio_case(),
        build_unair_chi_singleton_case(),
        build_jatim_sardjito_denovo_case(),
    ]
    return {c.case_id: c for c in cases}
