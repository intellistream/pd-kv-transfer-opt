# Teacher-forcing engine hook

`apply_teacher_forcing_patch.py` applies the round-four extension to the
private vLLM source package used by each serving process. The completion API
accepts `teacher_forcing_request_id` and `teacher_forcing_token_ids`, then
passes them through `SamplingParams.extra_args` with the request state.

The hook runs immediately after the normal sampler has processed real model
logits and before vLLM updates request state. It replaces the first sampled
ID for that request with the next frozen target ID. The Round 3 proxy submits
one target ID to P because its prefill request uses `max_tokens=1`. It records
that internal P sample in the proxy trace. The original full target list is
then forwarded to D, which generates the visible response starting at target
position zero. This matches the archived proxy behavior, where the P response
supplies KV-transfer parameters while the D stream supplies user-visible
tokens.

For each request, the patch counts forced output IDs and, on the next model
forward, compares the flattened device `input_ids` with the preceding target
ID. Mismatch counts accumulate on device. At the final target token they are
copied asynchronously to pinned host memory and read after the device event
completes during a later sampling step. No per-token host synchronization is
added. The check count should equal output length minus one because the final
token has no later forward in the same request. The client separately checks
the full streamed token sequence against the target IDs.

Model forward, logits production, attention, KV writes, continuous batching,
and P-to-D KV transfer remain in their regular vLLM execution paths. The
patch covers both base vLLM and the Ascend `ModelRunnerV1.sample_tokens`
override. It requires one output per sampling step. It raises if speculative
decoding is enabled or if a target is missing or exhausted.

Install into a private package tree with:

```bash
python apply_teacher_forcing_patch.py /path/to/private/packages
```

The script saves the three original files under a timestamped backup directory,
requires exact source anchors, and can be rerun without applying duplicate
changes. Run `patch_round3_proxy.py` against a private copy of the archived
proxy so P gets a one-token prefill target while D receives the complete list.
`test_apply_teacher_forcing_patch.py` validates the transformation on a small
source fixture. The patched vLLM and Ascend files were generated from the
restored runtime sources and passed `py_compile`. The archived proxy patch
also passed `py_compile`.
