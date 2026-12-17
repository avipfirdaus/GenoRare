"""OpenFHE BFV-RNS Cryptographic Context & Threshold Multiparty Key Management (PRISM-Lite)."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional, Sequence
import openfhe as fhe


# PRISM BFV-RNS parameters from mdppml/PRISM (saveData.h) & PMC12512125
PRISM_PLAINTEXT_MODULUS = 7340033
PRISM_MULT_DEPTH_ADDIN = 2
PRISM_RING_DIM = 65536


@dataclass
class KeyCeremonyTelemetry:
    mode: str
    party_names: List[str]
    ring_dimension: int
    plaintext_modulus: int
    multiplicative_depth: int
    keygen_time_ms: float


@dataclass
class PRISMContextManager:
    """Manages OpenFHE BFV-RNS context for Single-Key or Multi-Hospital Threshold FHE."""

    plaintext_modulus: int = PRISM_PLAINTEXT_MODULUS
    multiplicative_depth: int = PRISM_MULT_DEPTH_ADDIN
    ring_dim: int = PRISM_RING_DIM
    cc: Optional[object] = field(default=None, init=False)
    public_key: Optional[object] = field(default=None, init=False)
    _secret_keys: List[object] = field(default_factory=list, init=False, repr=False)
    party_names: List[str] = field(default_factory=list, init=False)
    telemetry: Optional[KeyCeremonyTelemetry] = field(default=None, init=False)

    def _init_cc(self, enable_multiparty: bool) -> object:
        params = fhe.CCParamsBFVRNS()
        params.SetPlaintextModulus(self.plaintext_modulus)
        params.SetMultiplicativeDepth(self.multiplicative_depth)
        params.SetRingDim(self.ring_dim)

        cc = fhe.GenCryptoContext(params)
        cc.Enable(fhe.PKESchemeFeature.PKE)
        cc.Enable(fhe.PKESchemeFeature.KEYSWITCH)
        cc.Enable(fhe.PKESchemeFeature.LEVELEDSHE)
        cc.Enable(fhe.PKESchemeFeature.ADVANCEDSHE)
        if enable_multiparty:
            cc.Enable(fhe.PKESchemeFeature.MULTIPARTY)
        return cc

    def setup_single_key(self, owner_name: str = "RSUD_Dr_Soetomo_Surabaya") -> KeyCeremonyTelemetry:
        """Initialize Single-Key BFV-RNS context (1 Hospital -> Untrusted Cloud FHE Worker)."""
        t0 = time.perf_counter()
        self.cc = self._init_cc(enable_multiparty=False)
        kp = self.cc.KeyGen()
        self.cc.EvalMultKeyGen(kp.secretKey)

        self.public_key = kp.publicKey
        self._secret_keys = [kp.secretKey]
        self.party_names = [owner_name]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        self.telemetry = KeyCeremonyTelemetry(
            mode="Single-Key BFV-RNS",
            party_names=list(self.party_names),
            ring_dimension=int(self.cc.GetRingDimension()),
            plaintext_modulus=self.plaintext_modulus,
            multiplicative_depth=self.multiplicative_depth,
            keygen_time_ms=elapsed_ms,
        )
        return self.telemetry

    def setup_multiparty(self, party_names: Sequence[str]) -> KeyCeremonyTelemetry:
        """Execute N-Party Threshold Key Generation Ceremony (adapted from PRISM saveData.h 2P/4P/8P)."""
        names = list(party_names)
        if len(names) < 2:
            return self.setup_single_key(owner_name=names[0] if names else "Hospital_1")

        t0 = time.perf_counter()
        self.cc = self._init_cc(enable_multiparty=True)
        n_parties = len(names)

        # Round 1: Distributed Public/Secret Share KeyGen
        key_pairs = [self.cc.KeyGen()]
        for i in range(1, n_parties):
            key_pairs.append(self.cc.MultipartyKeyGen(key_pairs[i - 1].publicKey))
        final_pk = key_pairs[-1].publicKey

        # Round 2: Distributed EvalMultKey Ceremony
        eval_mult_keys = [self.cc.KeySwitchGen(key_pairs[0].secretKey, key_pairs[0].secretKey)]
        for i in range(1, n_parties):
            eval_mult_keys.append(
                self.cc.MultiKeySwitchGen(
                    key_pairs[i].secretKey,
                    key_pairs[i].secretKey,
                    eval_mult_keys[0],
                )
            )

        acc_add = eval_mult_keys[0]
        for i in range(1, n_parties):
            acc_add = self.cc.MultiAddEvalKeys(
                acc_add,
                eval_mult_keys[i],
                key_pairs[i].publicKey.GetKeyTag(),
            )

        mult_parts = [
            self.cc.MultiMultEvalKey(key_pairs[i].secretKey, acc_add, final_pk.GetKeyTag())
            for i in range(n_parties)
        ]
        eval_mult_final = mult_parts[0]
        for i in range(1, n_parties):
            eval_mult_final = self.cc.MultiAddEvalMultKeys(
                eval_mult_final,
                mult_parts[i],
                final_pk.GetKeyTag(),
            )

        self.cc.InsertEvalMultKey([eval_mult_final])

        self.public_key = final_pk
        self._secret_keys = [kp.secretKey for kp in key_pairs]
        self.party_names = names
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        self.telemetry = KeyCeremonyTelemetry(
            mode=f"Threshold Multiparty BFV-RNS ({n_parties}-of-{n_parties} Quorum)",
            party_names=list(self.party_names),
            ring_dimension=int(self.cc.GetRingDimension()),
            plaintext_modulus=self.plaintext_modulus,
            multiplicative_depth=self.multiplicative_depth,
            keygen_time_ms=elapsed_ms,
        )
        return self.telemetry

    def decrypt_packed_vector(self, ciphertext: object, active_length: int) -> List[int]:
        """Decrypt packed BFV ciphertext via Single-Key or Collaborative Multiparty Partial Fusion."""
        if self.cc is None or not self._secret_keys:
            raise RuntimeError("PRISMContextManager is not initialized.")

        if len(self._secret_keys) == 1:
            pt = self.cc.Decrypt(self._secret_keys[0], ciphertext)
        else:
            partials = [self.cc.MultipartyDecryptLead([ciphertext], self._secret_keys[0])[0]]
            for sk in self._secret_keys[1:]:
                partials.append(self.cc.MultipartyDecryptMain([ciphertext], sk)[0])
            pt = self.cc.MultipartyDecryptFusion(partials)

        pt.SetLength(active_length)
        values = list(pt.GetPackedValue())[:active_length]
        return [int(v) for v in values]
