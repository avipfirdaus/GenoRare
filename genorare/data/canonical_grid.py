"""Canonical Variant Grid & Bit-Sliced Genotype Harmonizer for PRISM-Lite + GenoRare ML."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import pandas as pd


DEFAULT_BLOCK_SIZE = 25000

# PRISM 2-bit genotype representation (PMC12512125 Table 1 & saveData.h):
#   0/0 or ./. -> "00" -> (0, 0)
#   0/1 or 1/0 -> "01" -> (0, 1)
#   1/1        -> "10" -> (1, 0)
GENOTYPE_TO_BITS: Dict[str, Tuple[int, int]] = {
    "0/0": (0, 0),
    "0|0": (0, 0),
    "./.": (0, 0),
    ".|.": (0, 0),
    "0": (0, 0),
    "00": (0, 0),
    "0/1": (0, 1),
    "1/0": (0, 1),
    "0|1": (0, 1),
    "1|0": (0, 1),
    "01": (0, 1),
    "1/1": (1, 0),
    "1|1": (1, 0),
    "10": (1, 0),
}


@dataclass(frozen=True)
class GeneMetadata:
    """Curated rare-disease gene profile linking OMIM condition, inheritance, pLI, and HPO phenotypes."""

    symbol: str
    chrom: str
    disease_name: str
    omim_id: str
    inheritance: str
    gene_pli: float
    hpo_terms: Tuple[str, ...]
    clinical_context_id: str = ""


# Curated Rare Disease Gene Panel anchored on East Java (RSUD Dr. Soetomo / FK Unair, RSSA / FKUB)
# and Indonesian National Rare Disease Hubs (RSUP Dr. Sardjito BGSi, RSCM / IMERI FKUI), plus PRISM benchmark.
RARE_DISEASE_GENE_PANEL: Dict[str, GeneMetadata] = {
    "PLA2G6": GeneMetadata(
        symbol="PLA2G6",
        chrom="22",
        disease_name="PLA2G6-Associated Neurodegeneration (NBIA2A / Infantile Neuroaxonal Dystrophy)",
        omim_id="OMIM:256600",
        inheritance="Autosomal Recessive",
        gene_pli=0.68,
        hpo_terms=(
            "HP:0002376",  # Developmental regression
            "HP:0001250",  # Seizure
            "HP:0001272",  # Cerebellar atrophy
            "HP:0012444",  # Brain atrophy / globus pallidus lesion
            "HP:0001252",  # Hypotonia
        ),
        clinical_context_id="RSUD Dr. Soetomo Surabaya (PMC9842998)",
    ),
    "ABCC8": GeneMetadata(
        symbol="ABCC8",
        chrom="11",
        disease_name="Congenital Hyperinsulinism (Familial Hyperinsulinemic Hypoglycemia 1)",
        omim_id="OMIM:256450",
        inheritance="Autosomal Recessive / Dominant",
        gene_pli=0.74,
        hpo_terms=(
            "HP:0001943",  # Hypoglycemia
            "HP:0001250",  # Seizure
            "HP:0001254",  # Lethargy
            "HP:0001520",  # Large for gestational age / macrosomia
        ),
        clinical_context_id="FK Unair / RSUD Dr. Soetomo Surabaya (Romanian J Pediatr 2026)",
    ),
    "KCNJ11": GeneMetadata(
        symbol="KCNJ11",
        chrom="11",
        disease_name="Congenital Hyperinsulinism / Neonatal Diabetes Mellitus (HHF2)",
        omim_id="OMIM:601820",
        inheritance="Autosomal Recessive / Dominant",
        gene_pli=0.82,
        hpo_terms=("HP:0001943", "HP:0001250", "HP:0001254"),
        clinical_context_id="FK Unair / RSUD Dr. Soetomo Surabaya (CHI Differential Panel)",
    ),
    "OCRL": GeneMetadata(
        symbol="OCRL",
        chrom="X",
        disease_name="Oculocerebrorenal Syndrome of Lowe",
        omim_id="OMIM:309000",
        inheritance="X-Linked",
        gene_pli=0.99,
        hpo_terms=(
            "HP:0000518",  # Congenital cataract
            "HP:0001252",  # Hypotonia
            "HP:0001994",  # Renal Fanconi syndrome
            "HP:0001263",  # Global developmental delay
        ),
        clinical_context_id="Dept. IKA & Genetika Klinik RSUD Dr. Soetomo Surabaya",
    ),
    "COL1A1": GeneMetadata(
        symbol="COL1A1",
        chrom="17",
        disease_name="Osteogenesis Imperfecta Type I-IV",
        omim_id="OMIM:166200",
        inheritance="Autosomal Dominant",
        gene_pli=1.00,
        hpo_terms=(
            "HP:0002659",  # Increased susceptibility to fractures
            "HP:0000592",  # Blue sclerae
            "HP:0004322",  # Short stature
        ),
        clinical_context_id="Studi Multisenter OI FK Unair / RSUD Dr. Soetomo",
    ),
    "VDR": GeneMetadata(
        symbol="VDR",
        chrom="12",
        disease_name="Vitamin D-Dependent Rickets Type 2A / VDR Signaling Disorder",
        omim_id="OMIM:277440",
        inheritance="Autosomal Recessive",
        gene_pli=0.55,
        hpo_terms=("HP:0002748", "HP:0000729", "HP:0004322"),
        clinical_context_id="Divisi Neurologi Anak & Psikiatri RSUD Dr. Soetomo (BJBMS 2026)",
    ),
    "SCN1A": GeneMetadata(
        symbol="SCN1A",
        chrom="2",
        disease_name="Developmental and Epileptic Encephalopathy 6 / Dravet Syndrome",
        omim_id="OMIM:607208",
        inheritance="Autosomal Dominant / De Novo",
        gene_pli=1.00,
        hpo_terms=(
            "HP:0001250",  # Seizure
            "HP:0001263",  # Global developmental delay
            "HP:0002376",  # Developmental regression
            "HP:0002373",  # Febrile seizure
        ),
        clinical_context_id="Rare Disease Hub BGSi RSUP Dr. Sardjito (PMC12302292)",
    ),
    "GBE1": GeneMetadata(
        symbol="GBE1",
        chrom="3",
        disease_name="Glycogen Storage Disease Type IV",
        omim_id="OMIM:232500",
        inheritance="Autosomal Recessive",
        gene_pli=0.45,
        hpo_terms=(
            "HP:0002240",  # Hepatomegaly
            "HP:0001744",  # Splenomegaly
            "HP:0001252",  # Hypotonia
        ),
        clinical_context_id="RSCM & HGRC IMERI FKUI (Novel Indonesian Variant GBE1 R198T)",
    ),
    "TMCO1": GeneMetadata(
        symbol="TMCO1",
        chrom="1",
        disease_name="Cerebrofaciothoracic Dysplasia",
        omim_id="OMIM:213980",
        inheritance="Autosomal Recessive",
        gene_pli=0.79,
        hpo_terms=(
            "HP:0001263",  # Global developmental delay
            "HP:0001999",  # Abnormal facial shape
            "HP:0000767",  # Pectus excavatum / thoracic anomaly
        ),
        clinical_context_id="PRISM Benchmark Reference (PMC12512125)",
    ),
    "PAH": GeneMetadata(
        symbol="PAH",
        chrom="12",
        disease_name="Phenylketonuria (PKU)",
        omim_id="OMIM:261600",
        inheritance="Autosomal Recessive",
        gene_pli=0.38,
        hpo_terms=("HP:0001263", "HP:0001250", "HP:0005982"),
        clinical_context_id="BGSi Priority Rare Metabolic Disease",
    ),
    "DMD": GeneMetadata(
        symbol="DMD",
        chrom="X",
        disease_name="Duchenne / Becker Muscular Dystrophy",
        omim_id="OMIM:310200",
        inheritance="X-Linked",
        gene_pli=1.00,
        hpo_terms=("HP:0003560", "HP:0003236", "HP:0001270"),
        clinical_context_id="BGSi Rare Disease Hub Clinical Trial Target",
    ),
    "NF1": GeneMetadata(
        symbol="NF1",
        chrom="17",
        disease_name="Neurofibromatosis Type 1",
        omim_id="OMIM:162200",
        inheritance="Autosomal Dominant / De Novo",
        gene_pli=1.00,
        hpo_terms=("HP:0000957", "HP:0001067", "HP:0009737"),
        clinical_context_id="BGSi Rare Disease Education Cohort",
    ),
}


def locus_key(chrom: str, pos: int, ref: str, alt: str) -> str:
    """Return canonical CHROM:POS:REF:ALT identifier (without 'chr' prefix)."""
    clean_chrom = str(chrom).replace("chr", "").replace("CHR", "").strip()
    return f"{clean_chrom}:{int(pos)}:{ref.upper()}:{alt.upper()}"


def genotype_to_bits(gt: str) -> Tuple[int, int]:
    """Encode VCF GT field ('0/0', '0/1', '1/1', './.') into PRISM 2-bit pair (bit0, bit1)."""
    token = str(gt).strip().split(":")[0]
    if token in GENOTYPE_TO_BITS:
        return GENOTYPE_TO_BITS[token]
    # Multi-allelic fallback following PRISM Table 1 (x/0 -> 01, x/x -> 10)
    sep = "/" if "/" in token else ("|" if "|" in token else None)
    if sep:
        a, b = token.split(sep, 1)
        if a == "." or b == ".":
            return (0, 0)
        ai, bi = int(a), int(b)
        if ai == 0 and bi == 0:
            return (0, 0)
        if (ai > 0 and bi == 0) or (ai == 0 and bi > 0):
            return (0, 1)
        return (1, 0)
    raise ValueError(f"Unsupported genotype format: {gt!r}")


@dataclass
class CanonicalVariantGrid:
    """Maps variants across hospitals/family members onto a fixed SIMD slot grid (<= 25,000 loci)."""

    block_size: int = DEFAULT_BLOCK_SIZE
    slot_to_locus: List[str] = field(default_factory=list)
    locus_to_slot: Dict[str, int] = field(default_factory=dict)
    locus_records: Dict[str, Dict] = field(default_factory=dict)

    def register_variants(self, variants_df: pd.DataFrame, max_global_maf: float = 0.05) -> None:
        """Register rare variants into deterministic canonical slots after local MAF pre-filtering."""
        filtered = variants_df.copy()
        if "gnomad_af_global" in filtered.columns:
            filtered = filtered[filtered["gnomad_af_global"] <= max_global_maf]

        filtered = filtered.sort_values(by=["chrom", "pos", "ref", "alt"], kind="mergesort")
        for row in filtered.to_dict(orient="records"):
            key = locus_key(row["chrom"], int(row["pos"]), row["ref"], row["alt"])
            if key not in self.locus_to_slot:
                if len(self.slot_to_locus) >= self.block_size:
                    raise ValueError(
                        f"Canonical grid capacity ({self.block_size}) exceeded; partition into multiple blocks."
                    )
                slot = len(self.slot_to_locus)
                self.slot_to_locus.append(key)
                self.locus_to_slot[key] = slot
            self.locus_records[key] = row

    @property
    def active_slots(self) -> int:
        return len(self.slot_to_locus)

    def encode_sample_genotypes(
        self,
        sample_genotypes: Dict[str, str],
        pad_to_block_size: bool = False,
    ) -> Tuple[List[int], List[int]]:
        """Encode a sample's {locus_key: GT} dictionary into bit-sliced vectors (bit0_vec, bit1_vec)."""
        target_len = self.block_size if pad_to_block_size else len(self.slot_to_locus)
        bit0 = [0] * target_len
        bit1 = [0] * target_len

        for key, gt in sample_genotypes.items():
            slot = self.locus_to_slot.get(key)
            if slot is not None:
                b0, b1 = genotype_to_bits(gt)
                bit0[slot] = b0
                bit1[slot] = b1
        return bit0, bit1

    def decode_candidate_slots(self, matching_slots: Iterable[int]) -> pd.DataFrame:
        """Recover candidate variant metadata for decrypted slots that passed PRISM ADD-IN (slot == 0)."""
        rows = []
        for slot in sorted(set(matching_slots)):
            if 0 <= slot < len(self.slot_to_locus):
                key = self.slot_to_locus[slot]
                rec = dict(self.locus_records[key])
                rec["slot_id"] = slot
                rec["locus_key"] = key
                rows.append(rec)
        return pd.DataFrame(rows)


def parse_vcf_text(vcf_text: str) -> Tuple[pd.DataFrame, List[str], Dict[str, Dict[str, str]]]:
    """Parse standard VCF text (single-sample or multi-sample) into metadata DataFrame & sample GT maps.

    INFO fields supported (optional, falls back to sensible defaults if absent):
      GENE, CONSEQUENCE, PHYLOP, GERP, DAMAGE, GRANTHAM, DOMAIN, AF_GLOBAL, AF_EAS, PLI, CADD, HGVS
    """
    sample_names: List[str] = []
    sample_gts: Dict[str, Dict[str, str]] = {}
    records: List[Dict] = []

    for raw_line in vcf_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("##"):
            continue
        if line.startswith("#CHROM"):
            cols = line.lstrip("#").split("\t")
            if len(cols) < 8:
                cols = line.lstrip("#").split()
            if len(cols) >= 10:
                sample_names = cols[9:]
            else:
                sample_names = ["PROBAND"]
            sample_gts = {s: {} for s in sample_names}
            continue

        parts = line.split("\t")
        if len(parts) < 8:
            parts = line.split()
        if len(parts) < 8:
            continue

        chrom, pos_str, var_id, ref, alt, _qual, _flt, info_str = parts[:8]
        pos = int(pos_str)
        info_map: Dict[str, str] = {}
        for item in info_str.split(";"):
            if "=" in item:
                k, v = item.split("=", 1)
                info_map[k.strip().upper()] = v.strip()
            elif item.strip():
                info_map[item.strip().upper()] = "1"

        gene = info_map.get("GENE", "UNKNOWN")
        gene_meta = RARE_DISEASE_GENE_PANEL.get(gene)
        default_pli = gene_meta.gene_pli if gene_meta else 0.35

        consequence = info_map.get("CONSEQUENCE", "missense_variant").lower()
        key = locus_key(chrom, pos, ref, alt)

        if len(parts) >= 10 and sample_names:
            fmt_fields = parts[8].split(":")
            gt_idx = fmt_fields.index("GT") if "GT" in fmt_fields else 0
            for idx, s_name in enumerate(sample_names):
                if 9 + idx < len(parts):
                    s_tokens = parts[9 + idx].split(":")
                    gt_val = s_tokens[gt_idx] if gt_idx < len(s_tokens) else "0/0"
                    sample_gts[s_name][key] = gt_val
        else:
            if not sample_names:
                sample_names = ["PROBAND"]
                sample_gts = {"PROBAND": {}}
            sample_gts[sample_names[0]][key] = info_map.get("GT", "0/1")

        proband_gt = sample_gts[sample_names[0]].get(key, "0/1")
        records.append(
            {
                "locus_key": key,
                "chrom": str(chrom).replace("chr", ""),
                "pos": pos,
                "variant_id": var_id,
                "ref": ref.upper(),
                "alt": alt.upper(),
                "gene": gene,
                "hgvs": info_map.get("HGVS", f"{ref}>{alt}"),
                "consequence": consequence,
                "phylop_score": float(info_map.get("PHYLOP", 3.5)),
                "gerp_rs": float(info_map.get("GERP", 2.5)),
                "in_silico_damage": float(info_map.get("DAMAGE", 0.50)),
                "grantham_norm": float(info_map.get("GRANTHAM", 0.40)),
                "is_critical_domain": int(float(info_map.get("DOMAIN", 0))),
                "gnomad_af_global": float(info_map.get("AF_GLOBAL", 0.0001)),
                "gnomad_af_eas": float(info_map.get("AF_EAS", info_map.get("AF_GLOBAL", 0.0001))),
                "gene_pli": float(info_map.get("PLI", default_pli)),
                "cadd_phred": float(info_map.get("CADD", 18.0)),
                "proband_gt": proband_gt,
            }
        )

    return pd.DataFrame(records), sample_names, sample_gts
