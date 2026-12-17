"""LightGBM Pathogenicity Prediction Engine with Evaluation Metrics & HPO Clinical Prioritization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from genorare.data.canonical_grid import RARE_DISEASE_GENE_PANEL
from genorare.data.clinvar_builder import build_clinvar_training_dataset
from genorare.ml.features import FEATURE_COLUMNS, extract_feature_matrix
from genorare.ml.hpo_matcher import compute_hpo_gene_score


@dataclass
class ModelEvaluationMetrics:
    roc_auc: float
    pr_auc: float
    f1_score: float
    brier_score: float
    asian_polymorphism_specificity: float
    n_train: int
    n_test: int


def classify_clinical_tier(ml_prob: float, af_eas: float) -> str:
    """Assign clinical pathogenicity review tier aware of regional Asian allele frequency."""
    if af_eas >= 0.05:
        return "Benign (BA1 Regional Polymorphism)"
    if af_eas >= 0.01 and ml_prob < 0.50:
        return "Likely Benign (BS1 Regional Enriched)"
    if ml_prob >= 0.85:
        return "Pathogenic Candidate"
    if ml_prob >= 0.65:
        return "Likely Pathogenic Candidate"
    if ml_prob <= 0.15:
        return "Benign Candidate"
    if ml_prob <= 0.35:
        return "Likely Benign Candidate"
    return "VUS (Needs Clinical/Functional Review)"


class GenoRarePathogenicityModel:
    """Tabular GBDT (LightGBM) pathogenicity classifier tailored for rare disease variant prioritization."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.estimator = lgb.LGBMClassifier(
            n_estimators=220,
            learning_rate=0.045,
            num_leaves=23,
            max_depth=5,
            subsample_for_bin=5000,
            min_child_samples=18,
            colsample_bytree=0.88,
            subsample=0.88,
            reg_alpha=0.2,
            reg_lambda=0.6,
            random_state=random_state,
            n_jobs=4,
            verbosity=-1,
        )
        self.is_fitted = False
        self.metrics: Optional[ModelEvaluationMetrics] = None

    def fit_and_evaluate(
        self,
        dataset: Optional[pd.DataFrame] = None,
        test_size: float = 0.22,
    ) -> ModelEvaluationMetrics:
        """Train LightGBM classifier and evaluate standard + Asian VUS population-bias metrics."""
        if dataset is None:
            dataset = build_clinvar_training_dataset(n_samples=4000, seed=self.random_state)

        X = extract_feature_matrix(dataset)
        y = dataset["is_pathogenic"].astype(int).to_numpy()

        X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
            X,
            y,
            dataset,
            test_size=test_size,
            random_state=self.random_state,
            stratify=y,
        )

        self.estimator.fit(X_train, y_train)
        self.is_fitted = True

        probs = self.estimator.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)

        # Measure specificity on Indonesian/Asian enriched benign polymorphisms ('VUS trap')
        asian_mask = (
            (df_test["gnomad_af_global"] < 0.002)
            & (df_test["gnomad_af_eas"] >= 0.012)
            & (y_test == 0)
        )
        if asian_mask.sum() > 0:
            asian_spec = float((probs[asian_mask] < 0.50).mean())
        else:
            asian_spec = 1.0

        self.metrics = ModelEvaluationMetrics(
            roc_auc=round(float(roc_auc_score(y_test, probs)), 4),
            pr_auc=round(float(average_precision_score(y_test, probs)), 4),
            f1_score=round(float(f1_score(y_test, preds)), 4),
            brier_score=round(float(brier_score_loss(y_test, probs)), 4),
            asian_polymorphism_specificity=round(asian_spec, 4),
            n_train=int(len(X_train)),
            n_test=int(len(X_test)),
        )
        return self.metrics

    def ensure_fitted(self) -> None:
        if not self.is_fitted:
            self.fit_and_evaluate()

    def predict_variants(
        self,
        variants_df: pd.DataFrame,
        patient_hpo_terms: Optional[Iterable[str]] = None,
        alpha: float = 0.75,
    ) -> pd.DataFrame:
        """Score candidate variants, integrate HPO symptom matching, and sort by clinical priority."""
        self.ensure_fitted()
        if variants_df.empty:
            return variants_df.copy()

        result = variants_df.copy().reset_index(drop=True)
        X = extract_feature_matrix(result)
        ml_probs = self.estimator.predict_proba(X)[:, 1]

        hpo_list = list(patient_hpo_terms) if patient_hpo_terms else []
        use_hpo = len(hpo_list) > 0

        hpo_scores = []
        hpo_matches = []
        omim_diseases = []
        tiers = []

        for idx, row in result.iterrows():
            gene = str(row.get("gene", "UNKNOWN"))
            h_score, matched_labels = compute_hpo_gene_score(gene, hpo_list)
            hpo_scores.append(h_score)
            hpo_matches.append("; ".join(matched_labels) if matched_labels else "-")

            g_meta = RARE_DISEASE_GENE_PANEL.get(gene.upper())
            omim_diseases.append(
                f"{g_meta.disease_name} ({g_meta.omim_id})" if g_meta else "Unmapped / Non-panel Gene"
            )
            tiers.append(classify_clinical_tier(float(ml_probs[idx]), float(row["gnomad_af_eas"])))

        result["ml_pathogenicity_prob"] = np.round(ml_probs, 4)
        result["hpo_match_score"] = hpo_scores
        if use_hpo:
            result["clinical_priority_score"] = np.round(
                alpha * result["ml_pathogenicity_prob"] + (1.0 - alpha) * result["hpo_match_score"],
                4,
            )
        else:
            result["clinical_priority_score"] = result["ml_pathogenicity_prob"]

        result["clinical_tier"] = tiers
        result["matched_hpo_terms"] = hpo_matches
        result["disease_association"] = omim_diseases

        result = result.sort_values(
            by=["clinical_priority_score", "ml_pathogenicity_prob"],
            ascending=[False, False],
            kind="mergesort",
        ).reset_index(drop=True)
        result["priority_rank"] = np.arange(1, len(result) + 1)
        return result

    @property
    def feature_names(self):
        return list(FEATURE_COLUMNS)
