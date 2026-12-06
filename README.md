# STRATA offline LoRA folding patch

This patch adds **offline LoRA folding** to STRATA's split engine sources: a
standalone CPU tool that merges a GGUF LoRA adapter into a base GGUF model
and writes a new, complete native GGUF. The inference engine itself does not
change behaviour and never needs to know about adapters — it simply loads the
resulting file like any other model.

## What it does

For each supported (dense) weight matrix the tool computes:

```
W_new = W_base + (alpha / rank) * B * A
```

in FP32, converts the adapted tensors to the storage format STRATA expects
(Q8_0/F32; mixed IQ bases are converted at load), and preserves everything
else byte-for-byte: untouched tensor payloads, shapes, original quantization
types, tokenizer arrays and metadata. Obsolete split/shard bookkeeping keys
are dropped so the merged single-file GGUF loads cleanly.

The fold runs offline on CPU. No PyTorch, no PEFT, no runtime adapter
matrices, no adapter GEMMs in the inference hot path, and no VRAM cost.
The original base model is kept untouched for rollback.

## What is added

- `engine/src/split/src/gguf.{cpp,hpp}` — `Gguf::apply_lora` (folding of
  dense tensors), `Gguf::write_gguf` (GGUF writer that keeps tokenizer
  arrays and drops shard bookkeeping), `Gguf::set_str` (metadata).
  Hardened with 53 checks: overwrite guards (output, source shards,
  hardlinks/symlinks), alpha validation (missing/zero/negative/NaN/Inf/
  underflow/bool/array), adapter integrity (empty/orphan/unknown-name/F16/
  non-finite), shard integrity (index/count/duplicates/conflicts), Q8 range,
  GGUF version, atomic write with cleanup, concurrent-writer safety.
- `engine/src/split/tools/lora_gguf_patch.cpp` — the tool:
  `lora_gguf_patch BASE_SHARD ADAPTER OUT [MODEL_NAME]`. The optional name
  is written to `general.name` so a folded model version is addressable.
- `engine/src/split/tools/lora_check.cpp` — f32 tensor dumps for comparing
  original vs folded (with an empty adapter this proves value preservation).
- `engine/tests/split/lora_synth.py`, `lora_roundtrip.py`,
  `lora_hardening.py` — bit-exact synthetic tests plus the 53 hardening
  checks (only need `uv`).

## Deliberate limits

- Dense tensors only. MoE experts (`*_exps.weight`), `token_embd` and
  `output` are refused ("frozen").
- Base tensors: Q8_0/F32 directly; mixed IQ files (IQ2_S/IQ3_XXS/IQ3_S/
  Q2_0) are converted at load. Pure Q4_K_M bases are rejected.
- A fold writes a full-size copy of the base; check disk space first.
- For shard models, keep the original shards next to the folded file
  (symlinks suffice) where `native_experts.txt` references them.

## Documentation

German usage instructions (`apply_patch.sh check|apply`, `build_tools.sh`,
`run_tests.sh`) are in `LESEN.md`. `docs/STRATA-LoRA-upstream-proposal.md`
carries the full validation report (real 78 GiB two-shard model on 4×
RTX A4000, native reload and inference after folding, 53/53 hardening
checks, songe integration tests against the real C++ tool).
