"""Opt-in native Qwen4 MTP rollback and autoregressive parity test."""

import os

import numpy as np
import pytest


@pytest.mark.parametrize(('tp', 'graphs'), [(1, False), (2, True)])
def test_qwen4_mtp_transaction(tp, graphs):
    artifact = os.environ.get('SHIFTER_QWEN4_MTP_ARTIFACT')
    if not artifact:
        pytest.skip('set SHIFTER_QWEN4_MTP_ARTIFACT and run through tools/safe_run.sh')
    cuda = pytest.importorskip('shifter._cuda')
    from shifter.regions.shifter.qwen4_moe.cuda import Qwen4MoeRegions

    options = cuda.RecipeOptions()
    options.architecture = 'qwen4_moe'
    options.context = 64
    options.chunk = 128
    options.capacity = 2
    options.output_capacity = 6
    options.mtp_depth = 2
    options.graphs = graphs
    options.tensor_parallel = tp
    options.devices = list(range(tp))
    options.regions = dict(Qwen4MoeRegions.implementations)
    program = cuda.prepare_recipe(artifact, options)
    try:
        speculative, reference = program.reserve(), program.reserve()
        for slot in (speculative, reference):
            logits, _ = program.execute([1, 2, 3, 4], list(range(4)), slot, [3])
            assert np.isfinite(logits).all()

        # The whole-window verifier must reproduce an ordinary width-3 target pass
        # bit for bit.  This probe starts both slots from the same prefilled state.
        probe_drafts, (probe_scores, _) = program.propose_verify_batch([speculative], [5], 2)
        probe_ids = [5, *probe_drafts[0]]
        program.abort(speculative)
        probe_reference, _ = program.execute(
            probe_ids, list(range(4, 7)), reference, [0, 1, 2])
        np.testing.assert_array_equal(probe_scores, probe_reference)
        program.release(speculative)
        program.release(reference)

        # Logits of a width-3 pass are only BF16-close to one-token decode; 40-layer
        # accumulation can flip an expert route, so bound the transaction checks.
        atol = 2.0 if '40l' in artifact.lower() else 0.1
        speculative, reference = program.reserve(), program.reserve()
        for slot in (speculative, reference):
            program.execute([1, 2, 3, 4], list(range(4)), slot, [3])

        prefill = [1, 2, 3, 4]
        committed = []
        pending = 5
        for count in (0, 1, 3, 1):
            before = program.frontiers()
            drafts, (scores, _) = program.propose_verify_batch([speculative], [pending], 2)
            ids = [pending, *drafts[0]]
            assert len(ids) == len(scores) == 3
            assert np.isfinite(scores).all()
            assert program.frontiers() == before
            if count == 0:
                program.abort(speculative)
                assert program.frontiers() == before
                continue

            program.commit(speculative, count)
            committed.extend(ids[:count])
            start = before[reference]
            # The parallel verifier must match the ordinary rectangular target
            # pass exactly.  Re-run the same width-3 window on the reference
            # slot, then recreate it from the accepted prefix.
            reference_scores, _ = program.execute(
                ids, [start + j for j in range(len(ids))], reference, list(range(len(ids))))
            np.testing.assert_allclose(reference_scores[:count], scores[:count], rtol=0, atol=atol)
            program.release(reference)
            reference = program.reserve()
            assert program.frontiers()[reference] == 0
            program.execute(prefill, list(range(len(prefill))), reference, [len(prefill) - 1])
            for position, token in enumerate(committed, start=len(prefill)):
                program.execute([token], [position], reference, [0])
            assert program.frontiers() == [len(prefill) + len(committed)] * 2
            pending = int(scores[count - 1].argmax())

        before = program.frontiers()
        drafts, (scores, _) = program.propose_verify_batch([speculative, reference], [pending, pending], 2)
        assert drafts[0] == drafts[1]
        np.testing.assert_allclose(scores[:3], scores[3:], rtol=0, atol=atol)
        program.commit_batch([speculative, reference], [1, 3])
        assert program.frontiers() == [before[speculative] + 1, before[reference] + 3]

        next_token = 7
        continuations = []
        for slot in (speculative, reference):
            logits, _ = program.execute([next_token], [program.frontiers()[slot]], slot, [0])
            continuations.append(logits.copy())
        program.release(speculative)
        program.release(reference)
        for draft, count, actual in zip(drafts, (1, 3), continuations):
            reused = program.reserve()
            assert program.frontiers()[reused] == 0
            program.execute(prefill, list(range(len(prefill))), reused, [len(prefill) - 1])
            prefix = committed + [pending, *draft][:count]
            for position, token in enumerate(prefix, start=len(prefill)):
                program.execute([token], [position], reused, [0])
            expected, _ = program.execute([next_token], [len(prefill) + len(prefix)], reused, [0])
            np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)
            program.release(reused)
    finally:
        program.close()
