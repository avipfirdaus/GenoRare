"""PRISM-Lite Homomorphic ADD-IN Filtering Circuits (Recessive, Dominant, De Novo, & Cross-Hospital)."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import List, Sequence, Tuple

from genorare.data.canonical_grid import genotype_to_bits
from genorare.fhe.context import PRISMContextManager
from genorare.fhe.encoder import (
    EncryptedSampleGenotype,
    encrypt_constant_vector,
    encrypt_random_blinding_vector,
)


@dataclass
class EncryptedFilterOutput:
    """Result of homomorphic ADD-IN filtering prior to and after authorized committee decryption."""

    inheritance_model: str
    encrypted_result: object
    active_slots: int
    filter_runtime_ms: float
    decrypt_runtime_ms: float
    matching_slots: List[int]
    decrypted_preview: List[int]


def _homomorphic_bit_xnor(
    cc: object,
    ct_sample_bit: object,
    ct_query_bit: object,
    ct_ones: object,
) -> object:
    """Compute 1 - (V - Q)^2 = (V - Q)(Q - V) + 1 in BFV (returns 1 iff V == Q, else 0; mult level 1)."""
    diff0 = cc.EvalSub(ct_sample_bit, ct_query_bit)
    diff1 = cc.EvalSub(ct_query_bit, ct_sample_bit)
    prod = cc.EvalMult(diff0, diff1)
    return cc.EvalAdd(prod, ct_ones)


def run_pattern_query_addin(
    ctx: PRISMContextManager,
    encrypted_samples: Sequence[EncryptedSampleGenotype],
    target_genotypes: Sequence[str],
    model_label: str = "recessive",
    blinding_seed: int = 2026,
) -> EncryptedFilterOutput:
    """Execute PRISM Algorithm 2 (ADD-IN) for exact Mendelian genotype queries (Recessive / Dominant).

    Example target_genotypes for Trio [Proband, Father, Mother]:
      - Autosomal Recessive: ["1/1", "0/1", "0/1"] -> bits [(1,0), (0,1), (0,1)]
      - Autosomal Dominant (paternal): ["0/1", "0/1", "0/0"] -> bits [(0,1), (0,1), (0,0)]
    """
    if len(encrypted_samples) != len(target_genotypes) or not encrypted_samples:
        raise ValueError("encrypted_samples and target_genotypes must be non-empty and equal length.")

    cc = ctx.cc
    n_slots = encrypted_samples[0].active_slots
    n_samples = len(encrypted_samples)

    ct_ones = encrypt_constant_vector(ctx, 1, n_slots)
    ct_two_s = encrypt_constant_vector(ctx, 2 * n_samples, n_slots)
    ct_rand, _ = encrypt_random_blinding_vector(ctx, n_slots, seed=blinding_seed)

    query_cts: List[Tuple[object, object]] = []
    for gt_str in target_genotypes:
        q0, q1 = genotype_to_bits(gt_str)
        query_cts.append(
            (
                encrypt_constant_vector(ctx, q0, n_slots),
                encrypt_constant_vector(ctx, q1, n_slots),
            )
        )

    t0 = time.perf_counter()
    equality_terms: List[object] = []
    for sample, (ct_q0, ct_q1) in zip(encrypted_samples, query_cts):
        equality_terms.append(_homomorphic_bit_xnor(cc, sample.ct_bit0, ct_q0, ct_ones))
        equality_terms.append(_homomorphic_bit_xnor(cc, sample.ct_bit1, ct_q1, ct_ones))

    sum_eq = cc.EvalAddMany(equality_terms)
    zero_if_match = cc.EvalSub(sum_eq, ct_two_s)
    blinded_ct = cc.EvalMult(zero_if_match, ct_rand)
    filter_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    t1 = time.perf_counter()
    decrypted_vals = ctx.decrypt_packed_vector(blinded_ct, n_slots)
    decrypt_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    matching_slots = [idx for idx, val in enumerate(decrypted_vals) if val == 0]
    return EncryptedFilterOutput(
        inheritance_model=model_label,
        encrypted_result=blinded_ct,
        active_slots=n_slots,
        filter_runtime_ms=filter_ms,
        decrypt_runtime_ms=decrypt_ms,
        matching_slots=matching_slots,
        decrypted_preview=decrypted_vals[:20],
    )


def run_recessive_trio_addin(
    ctx: PRISMContextManager,
    proband: EncryptedSampleGenotype,
    father: EncryptedSampleGenotype,
    mother: EncryptedSampleGenotype,
    blinding_seed: int = 2026,
) -> EncryptedFilterOutput:
    """Filter encrypted Trio for Autosomal Recessive inheritance (Proband 1/1, Father 0/1, Mother 0/1)."""
    return run_pattern_query_addin(
        ctx=ctx,
        encrypted_samples=[proband, father, mother],
        target_genotypes=["1/1", "0/1", "0/1"],
        model_label="autosomal_recessive",
        blinding_seed=blinding_seed,
    )


def run_dominant_trio_addin(
    ctx: PRISMContextManager,
    proband: EncryptedSampleGenotype,
    affected_parent: EncryptedSampleGenotype,
    unaffected_parent: EncryptedSampleGenotype,
    blinding_seed: int = 2026,
) -> EncryptedFilterOutput:
    """Filter encrypted Trio for Autosomal Dominant inheritance (Proband 0/1, Affected Parent 0/1, Unaffected 0/0)."""
    return run_pattern_query_addin(
        ctx=ctx,
        encrypted_samples=[proband, affected_parent, unaffected_parent],
        target_genotypes=["0/1", "0/1", "0/0"],
        model_label="autosomal_dominant",
        blinding_seed=blinding_seed,
    )


def run_denovo_addin(
    ctx: PRISMContextManager,
    affected_samples: Sequence[EncryptedSampleGenotype],
    unaffected_samples: Sequence[EncryptedSampleGenotype],
    blinding_seed: int = 2026,
) -> EncryptedFilterOutput:
    """Filter encrypted samples for De Novo / Cross-Hospital Case-Control presence (ADD-IN).

    Since valid genotypes are encoded in {(0,0), (0,1), (1,0)}:
      - Affected presence ('01' or '10') <=> bit0 + bit1 == 1
      - Unaffected absence ('00')        <=> (1 - bit0) + (1 - bit1) == 2
    Total sum reaches (a + 2u) iff present in EVERY affected sample and absent in EVERY unaffected sample.
    """
    if not affected_samples:
        raise ValueError("affected_samples must contain at least one affected proband.")

    cc = ctx.cc
    n_slots = affected_samples[0].active_slots
    a_count = len(affected_samples)
    u_count = len(unaffected_samples)

    ct_ones = encrypt_constant_vector(ctx, 1, n_slots)
    ct_threshold = encrypt_constant_vector(ctx, a_count + 2 * u_count, n_slots)
    ct_rand, _ = encrypt_random_blinding_vector(ctx, n_slots, seed=blinding_seed)

    t0 = time.perf_counter()
    additive_terms: List[object] = []
    for aff in affected_samples:
        additive_terms.append(aff.ct_bit0)
        additive_terms.append(aff.ct_bit1)

    for unaff in unaffected_samples:
        additive_terms.append(cc.EvalSub(ct_ones, unaff.ct_bit0))
        additive_terms.append(cc.EvalSub(ct_ones, unaff.ct_bit1))

    total_sum = cc.EvalAddMany(additive_terms)
    zero_if_match = cc.EvalSub(total_sum, ct_threshold)
    blinded_ct = cc.EvalMult(zero_if_match, ct_rand)
    filter_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    t1 = time.perf_counter()
    decrypted_vals = ctx.decrypt_packed_vector(blinded_ct, n_slots)
    decrypt_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    matching_slots = [idx for idx, val in enumerate(decrypted_vals) if val == 0]
    label = "de_novo" if u_count > 0 else "cross_hospital_shared_variant"
    return EncryptedFilterOutput(
        inheritance_model=label,
        encrypted_result=blinded_ct,
        active_slots=n_slots,
        filter_runtime_ms=filter_ms,
        decrypt_runtime_ms=decrypt_ms,
        matching_slots=matching_slots,
        decrypted_preview=decrypted_vals[:20],
    )


def run_cross_hospital_shared_variant_addin(
    ctx: PRISMContextManager,
    hospital_affected_samples: Sequence[EncryptedSampleGenotype],
    unaffected_controls: Sequence[EncryptedSampleGenotype] = (),
    blinding_seed: int = 2026,
) -> EncryptedFilterOutput:
    """UU PDP Cross-Hospital Matchmaker: find rare variants shared across affected cases in multiple hospitals."""
    return run_denovo_addin(
        ctx=ctx,
        affected_samples=hospital_affected_samples,
        unaffected_samples=unaffected_controls,
        blinding_seed=blinding_seed,
    )
