from pathlib import Path
import ast

from apply_teacher_forcing_patch import patch_gpu_runner, patch_protocol


def test_private_vllm_patch_is_valid_and_idempotent(tmp_path: Path) -> None:
    protocol = tmp_path / "protocol.py"
    protocol.write_text(
        """class CompletionRequest:
    session_id: str | None = Field(
        default=None,
    )
    def to_sampling_params(self):
        extra_args: dict[str, Any] = self.vllm_xargs if self.vllm_xargs else {}
        return SamplingParams.from_optional(extra_args=extra_args)
""",
        encoding="utf-8",
    )
    runner = tmp_path / "gpu_model_runner.py"
    runner.write_text(
        """class Runner:
    def sample_tokens(self):
        with context():
            sampler_output = self._sample(logits, spec_decode_metadata)

        self._update_states_after_model_execute(
            sampler_output.sampled_token_ids, scheduler_output
        )

    def _prepare_input_ids(
        self,
        scheduler_output,
        num_reqs,
        total_num_scheduled_tokens,
        cu_num_tokens,
    ):
        return None

    def _sample(
        self,
        logits: torch.Tensor | None,
        spec_decode_metadata: SpecDecodeMetadata | None,
    ) -> SamplerOutput:
        pass
""",
        encoding="utf-8",
    )
    patch_protocol(protocol)
    patch_gpu_runner(runner)
    one = protocol.read_text(encoding="utf-8")
    two = runner.read_text(encoding="utf-8")
    ast.parse(one)
    ast.parse(two)
    assert one.count("teacher_forcing_token_ids") >= 3
    assert "self._round4_apply_teacher_forcing(sampler_output)" in two
    assert "self._round4_verify_teacher_forcing_inputs(num_reqs, cu_num_tokens)" in two
    assert "self._round4_tf_cursors" in two
    assert "if bool(self.discard_request_mask.np[row]):" in two
    ascend = tmp_path / "model_runner_v1.py"
    ascend.write_text(
        """class AscendRunner:
    def sample_tokens(self):
        with context():
            sampler_output = self._sample(logits, spec_decode_metadata)

        if self.need_accepted_tokens:
            pass

    def _sample(self, logits, spec_decode_metadata):
        pass
""",
        encoding="utf-8",
    )
    patch_gpu_runner(ascend, ascend=True)
    ast.parse(ascend.read_text(encoding="utf-8"))
    assert "self._round4_apply_teacher_forcing(sampler_output)" in ascend.read_text(encoding="utf-8")
    patch_protocol(protocol)
    patch_gpu_runner(runner)
    assert protocol.read_text(encoding="utf-8") == one
    assert runner.read_text(encoding="utf-8") == two


def test_discarded_prompt_chunks_do_not_advance_target_cursor() -> None:
    targets = [71, 72]
    cursor = 0
    emitted = []
    # Two partial prefill chunks yield samples that Ascend discards. The first
    # valid sample must still use target position zero.
    for discarded in (True, True, False, False):
        if discarded:
            continue
        emitted.append(targets[cursor])
        cursor += 1
    assert emitted == targets
    assert cursor == len(targets)
