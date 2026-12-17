"""Bit-Sliced SIMD Genotype Encryption for PRISM-Lite BFV-RNS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple
import numpy as np

from genorare.fhe.context import PRISMContextManager


@dataclass
class EncryptedSampleGenotype:
    """Holds the pair of packed BFV ciphertexts (ct_bit0, ct_bit1) for one sample/institution."""

    sample_id: str
    institution: str
    ct_bit0: object
    ct_bit1: object
    active_slots: int


def encrypt_int_vector(ctx: PRISMContextManager, values: Sequence[int]) -> object:
    """Pack and encrypt an integer vector under the collective BFV-RNS public key."""
    if ctx.cc is None or ctx.public_key is None:
        raise RuntimeError("PRISMContextManager must be initialized before encryption.")
    pt = ctx.cc.MakePackedPlaintext([int(v) for v in values])
    return ctx.cc.Encrypt(ctx.public_key, pt)


def encrypt_sample_bits(
    ctx: PRISMContextManager,
    sample_id: str,
    institution: str,
    bit0_vec: Sequence[int],
    bit1_vec: Sequence[int],
) -> EncryptedSampleGenotype:
    """Encrypt bit-sliced 00/01/10 vectors into two SIMD BFV ciphertexts (PRISM encryptVCFData)."""
    if len(bit0_vec) != len(bit1_vec):
        raise ValueError("bit0_vec and bit1_vec must have identical slot length.")
    ct0 = encrypt_int_vector(ctx, bit0_vec)
    ct1 = encrypt_int_vector(ctx, bit1_vec)
    return EncryptedSampleGenotype(
        sample_id=sample_id,
        institution=institution,
        ct_bit0=ct0,
        ct_bit1=ct1,
        active_slots=len(bit0_vec),
    )


def encrypt_constant_vector(ctx: PRISMContextManager, constant_val: int, length: int) -> object:
    """Encrypt a constant integer repeated across `length` SIMD slots."""
    return encrypt_int_vector(ctx, [int(constant_val)] * length)


def encrypt_random_blinding_vector(
    ctx: PRISMContextManager,
    length: int,
    low: int = 1,
    high: int = 1000,
    seed: int = 2026,
) -> Tuple[object, List[int]]:
    """Encrypt non-zero random integers r_k in [1, 1000] mod p = 7340033 for ADD-IN zero-preserving blinding."""
    rng = np.random.default_rng(seed)
    r_vec = [int(x) for x in rng.integers(low, high + 1, size=length)]
    return encrypt_int_vector(ctx, r_vec), r_vec
