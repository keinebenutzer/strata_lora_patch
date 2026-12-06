# Proposal: upstream offline LoRA folding for STRATA

**Validation date:** 6 December 2026  
**Audience:** Niko / STRATA maintainers  
**Scope:** Native GGUF weight folding, not runtime adapter switching or a training backend.

## Why integrate this?

Hi Niko,

I would like to propose integrating the offline LoRA folding tools into STRATA. The original implementation and subsequent hardening have now been tested with a real, large mixed-quantization model on four RTX A4000 cards, not just with small synthetic GGUF fixtures.

The main benefit is that external learning systems can update selected model weights while STRATA continues to do what it does best: efficient native inference. Songe's Deep Dream workflow is my immediate use case, but the interface is independent of Songe and can also serve other PEFT-based workflows.

The proposal does not require adding PyTorch, PEFT, training kernels or runtime LoRA matrix multiplications to STRATA. The adapter is folded offline into a new native GGUF model. The resulting file can be loaded by the normal engine, with the original model retained for rollback.

## 1. Design and integration boundary

For each supported weight matrix, the tool computes:

```text
W_new = W_base + (alpha / rank) * B * A
```

The computation is performed in FP32, followed by conversion to the supported storage format where necessary. Only adapted targets are converted and rewritten. Other tensor payloads, shapes and original quantization types are preserved by the export path. Routed expert weights and embeddings are deliberately frozen in the current implementation.

```text
External training (e.g. Songe / PEFT)
                |
                v
        GGUF LoRA adapter
                |
                v
  STRATA lora_gguf_patch (offline CPU tool)
                |
                v
       New complete native GGUF
                |
                v
   Existing STRATA inference engine
```

This is deliberately different from loading an adapter on every inference request. No adapter matrices need to remain resident in VRAM and no additional adapter GEMMs are introduced into decoding or prefill. The trade-off is that each materialized candidate needs disk space for a complete model and a model reload.

## 2. Real-world validation on native Split4

| Item | Tested configuration |
|---|---|
| GPU hardware | 4 × NVIDIA RTX A4000, 16 GiB each, SM86 |
| Host RAM | Approximately 252 GiB |
| CUDA build toolkit | 12.8 |
| Driver | 595.71.05 |
| Engine | `strata-split-4-sm86-v0.2.28-9a49e9f95d` |
| Model | Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S, two GGUF shards |
| GGUF architecture | `qwen4exp` |
| Context limit | 262,144 tokens |
| MTP | K=6, lookup=15 |
| Prefill | 4,096 rows, two chunks per pass |

The tested engine is a local branch containing native Split4, separate VRAM policy changes and the LoRA implementation/hardening. The VRAM policy patch is not part of this LoRA integration proposal.

### Adapter and full-model export

A synthetic, untrained rank-4 adapter was created against the actual model's tensor index. The index contained 264 eligible targets. The selected target was:

| Property | Value |
|---|---|
| Tensor | `blk.11.attn_q.weight` |
| Dimensions | 2,560 × 12,288 |
| Original storage type | Q4_K (GGML type 12) |
| Rank / alpha | 4 / 4 |
| Scaling | 1.0 |
| Adapter parameters | 59,392 |

This exercises the mixed-IQ conversion path as well as the actual weight update. The two original shards were read and exported as a single complete GGUF.

```text
lora_gguf_patch: base has 1224 tensors; preserving untouched original bytes
lora_gguf_patch: folded 1 tensors
lora_gguf_patch: general.name = Qwen3.8-Flash-Next-IQ3_S-LoRA-Test1
wrote 1224 tensors to .../Qwen3.8-Flash-Next-IQ3_S-LoRA-Test1.gguf
Exit status: 0
```

| Export measurement | Result |
|---|---:|
| Output size (ls -lh, rounded) | 78 GiB |
| Wall time | 2 min 13.76 s |
| User CPU time | 1.79 s |
| System CPU time | 74.11 s |
| Maximum RSS | 81,695,676 KiB (~77.91 GiB) |
| Swaps | 0 |
| GPU computation required | None by design |

The RSS includes mapped model data and should not be interpreted as an equivalent amount of additional private heap memory. The single-target run was predominantly I/O-bound. This does not establish the folding time for a large trained adapter with many targets.

### Native inference after folding

The exported file loaded successfully on all four A4000s, with no change to the executable or inference settings apart from the model path/name. A normal request was answered correctly at an observed **128 tokens/s**.

```text
gguf: 770 dense/small tensors converted to Q8_0/F32 at load
fnx: draft layer experts q2_0
fnx: 5638 of 24576 routed experts (11.3 GiB) in RAM
fnx: vram stages card=0 each=121.88 MiB total=243.75 MiB pf-total=1697.04 MiB
sfnx: loaded in 78.9 s, context 262144, MTP K=6, lookup 15, 2 slot(s); 4 cards
```

Selected comparison with the earlier baseline using the same VRAM policy:

| Metric | Baseline | Folded model |
|---|---:|---:|
| Prefill rows / chunks | 4096 / 2 | 4096 / 2 |
| Prefill allocation incl. staging, per GPU | 1697.04 MiB | 1697.04 MiB |
| Routed experts in host RAM | 5619 | 5638 |
| Own KV pages | 477 | 479 |
| Maximum KV positions including borrowed slots | 983808 | 983232 |
| Engine VRAM per GPU (nvidia-smi, folded run) | — | 15578 MiB |

MTP remained enabled and normal prefill/inference worked. This establishes functional compatibility, not identical speculative acceptance rates or performance parity. The 128 tokens/s result is a smoke-test observation, not a controlled A/B benchmark.

## 3. Hardening beyond the original implementation

The original arithmetic and GGUF round-trip tests were extended with a separate hardening patch. The aim is to make the exporter safe enough to use in unattended model-versioning workflows.

- **Preservation:** export mode retains untouched tensor bytes, dimensions and storage types. Only adapted targets are converted. GGUF v3 metadata types are retained, and obsolete split metadata is removed from the merged file.
- **Validation:** reject incomplete A/B pairs, wrong shapes, unknown or frozen targets, architecture mismatch, invalid alpha, non-finite values and malformed GGUF/shard layouts.
- **Publication:** write to a temporary file and publish without clobbering an existing destination. Protect inputs, symlinks and hardlinks. Test concurrent writers and failed writes.
- **Compatibility:** verify that the ordinary GGUF loader can reload the exported file, including converted targets and unchanged expert tensors.
- **Quantization:** retain the normal STRATA conversion policy for adapted dense tensors. This is not a general-purpose quantized LoRA merger for arbitrary architectures or quantization schemes.

### Regression evidence

| Test suite | Result |
|---|---|
| Original LoRA arithmetic tests (F32 and Q8_0) | PASS |
| Original GGUF round-trip | PASS |
| Extended STRATA hardening checks | 53/53 PASS |
| Actual native Split4 build and baseline inference | PASS |
| Full two-shard real-model export and native reload | PASS |
| Songe focused integration suite, development environment | 36/36 PASS |
| Same Songe suite on target machine | 34 PASS, 2 skipped, 0 failures |

The two skipped target-machine tests require PyTorch to construct F16/BF16 PEFT fixtures. The focused suite in the development environment included both. Tests include independent arithmetic comparisons and byte-identical frozen tensors in synthetic fixtures. An independent exhaustive byte comparison of all 1,223 untouched tensors in the full 78-GiB production-scale export has not yet been performed.

The baseline engine also passed six out of six separate quality checks after rebuilding. Those checks were not repeated with the synthetic adapter, which is not intended to demonstrate quality improvement.

## 4. Why Songe is a useful first consumer

Songe collects learning material and can train PEFT adapters during a Deep Dream. With STRATA offline folding, Songe can produce a standalone model candidate instead of imposing a new adapter-aware inference path on the engine.

A separate Songe correction patch implements:

- Architecture metadata copied from the real base GGUF, rather than a hard-coded adapter architecture.
- Strict mapping of Attention, Linear Attention output and shared-expert projection tensors for the Flash-Next training target set.
- The corresponding LoRA-A input-column permutation for the Linear Attention output projection when the training checkpoint uses the original Hugging Face head order.
- F32/F16/BF16 PEFT factor conversion to F32 GGUF adapter tensors, with explicit rejection of incomplete or unsupported adapters.
- Complete shard discovery, disk-space accounting, unique candidate names, and protected publication/cleanup.

The important distinction is that Songe's PEFT exporter has already been tested against the actual hardened native C++ folding tool, not just a mocked executable. The integration tests include shared experts, mixed IQ/Q4_K folding and mathematical verification of the Linear Attention layout transformation.

On the target machine:

```text
test_fold_with_engine_tool PASSED
test_mixed_iq_q4k_folds_with_hardened_tool PASSED
test_peft_candidate_through_real_tool PASSED
34 passed, 2 skipped in 1.37s
```

This is a demonstrated interoperability path. It is not yet a claim that the current large-model Deep Dream pipeline is fully operational: real training checkpoint identity and layout, multi-GPU training, native candidate evaluation and supervised model switching still require validation. An earlier CPU-only dreaming run has been reported, but its artifacts have not yet been recovered for this validation.

## 5. Reproduction and review

Original LoRA work: https://github.com/keinebenutzer/strata_lora_patch

STRATA upstream: https://github.com/Niko1221/Strata

The original LoRA patch bundle is based on upstream commit `209be8e612f987e3f1ccb76f74e2dd16368106eb`; the original patch commit is `3114712ae9e0f2df0fe0f5b10c2f9b04d454dab9`. The later hardening is a separate patch and should be reviewed on top of the original implementation, rebased if necessary. The real-model test used local build commit `9a49e9f95d`.

The hardening changes are concentrated in six files:

```text
engine/src/split/src/gguf.cpp
engine/src/split/src/gguf.hpp
engine/src/split/tools/lora_check.cpp
engine/src/split/tools/lora_gguf_patch.cpp
engine/tests/split/lora_hardening.py
engine/tests/split/lora_roundtrip.py
```

Example invocation of the compiled CPU tool:

```bash
./engine/build-tools/lora_gguf_patch \
    /path/to/base-00001-of-00002.gguf \
    /path/to/adapter.gguf \
    /path/to/new-model.gguf \
    "new-model"
```

The output must be a new path. Keep the original base and the adapter separately for reproducibility and rollback. Repeatedly folding into an already requantized model can accumulate quantization error, so versioning should track the training base and adapter lineage explicitly.

Supporting files available alongside this proposal:

- `strata-lora-hardening-v1.patch` and `strata-lora-hardening-v1-tests.txt`
- `create-lora-smoke-adapter-v2.py`
- `songe-strata-lora-correction-v1.patch` and `songe-strata-lora-correction-v1-tests.txt`

## 6. Proposed upstream scope

I suggest integrating the offline tools and their regression tests as an independent, optional capability, without coupling them to Songe, the custom VRAM policy or a particular GPU count. The hardening patch does not change CUDA kernels. Export functionality should remain isolated from the normal inference path as far as practical.

I am not proposing runtime adapter switching, training inside STRATA or a new model-serving protocol. Those are separate architectural decisions and are not necessary for this use case.

A review focused on the GGUF preservation/conversion logic, adapter validation and atomic output handling would be particularly valuable. I would be happy to adapt the patch to the upstream structure and conventions.

The reason I think this belongs upstream is simple: STRATA can already serve a model whose weights have been modified externally, using the existing high-performance inference path. A maintained native folding tool makes that workflow reproducible and safer, and gives external learning systems a clear integration point without burdening the inference hot path.
