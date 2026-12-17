"""Cryptographic correctness & full 25,000-slot SIMD benchmark tests for PRISM-Lite BFV-RNS ADD-IN."""

from __future__ import annotations

import numpy as np
import pytest

from genorare.data.canonical_grid import DEFAULT_BLOCK_SIZE, genotype_to_bits
from genorare.fhe.context import PRISMContextManager
from genorare.fhe.encoder import encrypt_sample_bits
from genorare.fhe.prism_addin import (
    run_cross_hospital_shared_variant_addin,
    run_denovo_addin,
    run_dominant_trio_addin,
    run_recessive_trio_addin,
)


@pytest.fixture(scope="module")
def single_key_ctx() -> PRISMContextManager:
    ctx = PRISMContextManager()
    ctx.setup_single_key("RSUD_Dr_Soetomo_Surabaya")
    return ctx


@pytest.fixture(scope="module")
def multiparty_3p_ctx() -> PRISMContextManager:
    ctx = PRISMContextManager()
    ctx.setup_multiparty(["RSUD_Dr_Soetomo_Surabaya", "RSSA_Malang", "RSUP_Dr_Sardjito_BGSi"])
    return ctx


def _encode_gt_list(gts: list[str]) -> tuple[list[int], list[int]]:
    pairs = [genotype_to_bits(g) for g in gts]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def test_full_25000_slot_recessive_addin_exact_match_and_blinding(
    single_key_ctx: PRISMContextManager,
) -> None:
    """Verify full PRISM blockSize=25000 SIMD slots match plaintext recessive filter 100% with <5s runtime."""
    rng = np.random.default_rng(12345)
    choices = np.array(["0/0", "0/1", "1/1"])
    proband_gts = rng.choice(choices, size=DEFAULT_BLOCK_SIZE).tolist()
    father_gts = rng.choice(choices, size=DEFAULT_BLOCK_SIZE).tolist()
    mother_gts = rng.choice(choices, size=DEFAULT_BLOCK_SIZE).tolist()

    expected_slots = [
        idx
        for idx in range(DEFAULT_BLOCK_SIZE)
        if proband_gts[idx] == "1/1" and father_gts[idx] == "0/1" and mother_gts[idx] == "0/1"
    ]
    assert len(expected_slots) > 100

    p0, p1 = _encode_gt_list(proband_gts)
    f0, f1 = _encode_gt_list(father_gts)
    m0, m1 = _encode_gt_list(mother_gts)

    enc_p = encrypt_sample_bits(single_key_ctx, "P", "Soetomo", p0, p1)
    enc_f = encrypt_sample_bits(single_key_ctx, "F", "Soetomo", f0, f1)
    enc_m = encrypt_sample_bits(single_key_ctx, "M", "Soetomo", m0, m1)

    out = run_recessive_trio_addin(single_key_ctx, enc_p, enc_f, enc_m)
    assert out.matching_slots == expected_slots
    assert out.filter_runtime_ms < 5000.0

    # Verify non-matching slots in preview are non-zero blinded values
    expected_set = set(expected_slots)
    for idx, val in enumerate(out.decrypted_preview):
        if idx in expected_set:
            assert val == 0
        else:
            assert val != 0


def test_dominant_and_denovo_under_3party_threshold_fhe(
    multiparty_3p_ctx: PRISMContextManager,
) -> None:
    """Verify Dominant, De Novo, and Cross-Hospital circuits under 3-Hospital Threshold Multiparty BFV."""
    proband_gts = ["0/1", "1/1", "0/1", "0/0", "0/1", "1/1"]
    father_gts = ["0/1", "0/0", "0/0", "0/1", "0/0", "0/1"]
    mother_gts = ["0/0", "0/0", "0/0", "0/0", "0/1", "0/0"]

    p0, p1 = _encode_gt_list(proband_gts)
    f0, f1 = _encode_gt_list(father_gts)
    m0, m1 = _encode_gt_list(mother_gts)

    enc_p = encrypt_sample_bits(multiparty_3p_ctx, "P", "Soetomo", p0, p1)
    enc_f = encrypt_sample_bits(multiparty_3p_ctx, "F", "RSSA", f0, f1)
    enc_m = encrypt_sample_bits(multiparty_3p_ctx, "M", "Sardjito", m0, m1)

    # Paternal Autosomal Dominant: P=0/1, F=0/1, M=0/0 -> only index 0 matches
    dom_out = run_dominant_trio_addin(multiparty_3p_ctx, enc_p, enc_f, enc_m)
    assert dom_out.matching_slots == [0]

    # De Novo: P in {0/1, 1/1} AND F == 0/0 AND M == 0/0 -> indices 1 and 2 match!
    denovo_out = run_denovo_addin(
        multiparty_3p_ctx,
        affected_samples=[enc_p],
        unaffected_samples=[enc_f, enc_m],
    )
    assert denovo_out.matching_slots == [1, 2]

    # Cross-Hospital Shared Variant between P and F (both non-0/0) -> indices 0 and 5 match!
    cross_out = run_cross_hospital_shared_variant_addin(
        multiparty_3p_ctx,
        hospital_affected_samples=[enc_p, enc_f],
    )
    assert cross_out.matching_slots == [0, 5]
