"""Human Phenotype Ontology (HPO) Symptom-to-Gene Relevance Scorer for Pediatric Rare Diseases."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

from genorare.data.canonical_grid import RARE_DISEASE_GENE_PANEL


@dataclass(frozen=True)
class HPOTerm:
    hpo_id: str
    name_en: str
    name_id: str
    ic_weight: float  # Information Content specificity weight (1.0 - 5.0)


HPO_CATALOG: Dict[str, HPOTerm] = {
    "HP:0002376": HPOTerm("HP:0002376", "Developmental regression", "Kemunduran / Regresi Perkembangan Anak", 4.4),
    "HP:0001250": HPOTerm("HP:0001250", "Seizure", "Kejang Berulang / Epilepsi", 2.8),
    "HP:0001272": HPOTerm("HP:0001272", "Cerebellar atrophy", "Atrofi Serebelum (MRI Otak)", 4.6),
    "HP:0012444": HPOTerm("HP:0012444", "Brain atrophy / Globus pallidus lesion", "Atrofi Otak / Lesi Globus Pallidus (NBIA)", 4.8),
    "HP:0001252": HPOTerm("HP:0001252", "Hypotonia", "Hipotonia (Tonus Otot Lemah)", 2.7),
    "HP:0001943": HPOTerm("HP:0001943", "Hypoglycemia", "Hipoglikemia Persisten / Berat", 4.3),
    "HP:0001254": HPOTerm("HP:0001254", "Lethargy", "Letargi / Penurunan Kesadaran Neonatus", 2.4),
    "HP:0001520": HPOTerm("HP:0001520", "Large for gestational age", "Makrosomia / Bayi Besar Masa Kehamilan", 3.5),
    "HP:0001263": HPOTerm("HP:0001263", "Global developmental delay", "Keterlambatan Tumbuh Kembang Global (GDD)", 2.6),
    "HP:0002373": HPOTerm("HP:0002373", "Febrile seizure", "Kejang Demam Kompleks / Dravet", 3.8),
    "HP:0000518": HPOTerm("HP:0000518", "Congenital cataract", "Katarak Kongenital", 4.5),
    "HP:0001994": HPOTerm("HP:0001994", "Renal Fanconi syndrome", "Sindrom Fanconi Ginjal / Tubulopati", 4.9),
    "HP:0002659": HPOTerm("HP:0002659", "Increased susceptibility to fractures", "Tulang Mudah Patah Berulang", 4.7),
    "HP:0000592": HPOTerm("HP:0000592", "Blue sclerae", "Sklera Mata Berwarna Biru", 4.8),
    "HP:0004322": HPOTerm("HP:0004322", "Short stature", "Perawakan Pendek", 2.3),
    "HP:0002240": HPOTerm("HP:0002240", "Hepatomegaly", "Hepatomegali (Pembesaran Hati)", 3.3),
    "HP:0001744": HPOTerm("HP:0001744", "Splenomegaly", "Splenomegali (Pembesaran Limpa)", 3.4),
    "HP:0003560": HPOTerm("HP:0003560", "Muscular dystrophy", "Kelemahan & Distrofi Otot Progresif", 4.7),
    "HP:0003236": HPOTerm("HP:0003236", "Elevated circulating creatine kinase", "Peningkatan Enzim Kreatin Kinase (CK)", 4.2),
    "HP:0001270": HPOTerm("HP:0001270", "Motor delay", "Keterlambatan Motorik", 2.5),
    "HP:0000957": HPOTerm("HP:0000957", "Cafe-au-lait spot", "Bercak Kulit Cafe-au-lait Multipel", 4.4),
    "HP:0001067": HPOTerm("HP:0001067", "Neurofibromas", "Neurofibroma Kutaneus / Pleksiform", 4.9),
    "HP:0001999": HPOTerm("HP:0001999", "Abnormal facial shape", "Dismorfik Wajah", 2.6),
    "HP:0000767": HPOTerm("HP:0000767", "Pectus excavatum", "Kelainan Dinding Dada / Pectus Excavatum", 3.7),
}


def format_hpo_label(hpo_id: str) -> str:
    term = HPO_CATALOG.get(hpo_id)
    if term is None:
        return hpo_id
    return f"{term.hpo_id} — {term.name_id} ({term.name_en})"


def compute_hpo_gene_score(gene_symbol: str, patient_hpo_terms: Iterable[str]) -> Tuple[float, List[str]]:
    """Compute Information-Content weighted HPO phenotype similarity in [0.0, 1.0] for a candidate gene."""
    patient_set = {t.strip().upper() for t in patient_hpo_terms if t and t.strip()}
    if not patient_set:
        return 0.0, []

    gene_meta = RARE_DISEASE_GENE_PANEL.get(str(gene_symbol).upper())
    if gene_meta is None or not gene_meta.hpo_terms:
        return 0.05, []

    gene_set = set(gene_meta.hpo_terms)
    matched_ids = sorted(patient_set.intersection(gene_set))
    if not matched_ids:
        return 0.05, []

    matched_ic = sum(HPO_CATALOG.get(t, HPOTerm(t, t, t, 3.0)).ic_weight for t in matched_ids)
    patient_ic = sum(HPO_CATALOG.get(t, HPOTerm(t, t, t, 3.0)).ic_weight for t in patient_set)
    gene_ic = sum(HPO_CATALOG.get(t, HPOTerm(t, t, t, 3.0)).ic_weight for t in gene_set)

    # Symmetric Dice-IC similarity boosted by precision wrt patient's presenting symptoms
    dice_ic = (2.0 * matched_ic) / max(patient_ic + gene_ic, 1e-6)
    patient_recall = matched_ic / max(patient_ic, 1e-6)
    score = float(min(1.0, 0.55 * patient_recall + 0.45 * dice_ic))
    matched_labels = [format_hpo_label(t) for t in matched_ids]
    return round(score, 4), matched_labels
