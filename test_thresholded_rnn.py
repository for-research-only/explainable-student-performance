"""Unit tests for ThresholdedRNN.

These tests construct a minimal fake "base model" whose pred_logits method
returns a known fixed tensor.  This lets us exercise the wrapper's shift
arithmetic without any of the RNN's real machinery — we don't need saved
model files, real inputs, or the project's dataset pipeline.

Each test has a tight one-line assertion plus a one-line hand-computed
expectation, so failures are easy to diagnose.
"""
import math
import sys

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Stand-in for the RNN class.  Only pred_logits and device are needed by
# ThresholdedRNN; everything else the real RNN provides is irrelevant for
# testing the wrapper's math.
# ---------------------------------------------------------------------------
class FakeRNN(nn.Module):
    """Returns a fixed logit tensor, ignoring input.  For math tests only."""

    def __init__(self, fixed_logits):
        super().__init__()
        # register_buffer makes .to(device) move this along with the module
        self.register_buffer("_fixed", torch.tensor(fixed_logits,
                                                    dtype=torch.float32))
        # A dummy parameter so next(self.parameters()) works.
        self._dummy = nn.Parameter(torch.zeros(1))

    def pred_logits(self, x, length=None, start_index=0):
        # Ignore x entirely; always return the fixed logits.
        return self._fixed.clone()

    def forward(self, x, length=None, start_index=0):
        return torch.sigmoid(self.pred_logits(x, length, start_index))

    def device(self):
        return next(self.parameters()).device


# Make ThresholdedRNN importable from rnn_torch without loading the whole
# project (which pulls in torch.optim, wandb, experiment, etc.).  We only
# import the class itself.
# Import ThresholdedRNN from the real project module.  On the user's
# machine, rnn_torch.py is importable because all its dependencies
# (wandb, dill, experiment, hyperparameters, etc.) are installed.  If you
# are running this test in an isolated environment where those
# dependencies are missing, you can instead extract just the
# ThresholdedRNN class into a smaller module and import it from there —
# the class has no dependencies beyond torch itself.
sys.path.insert(0, ".")
from rnn_torch import ThresholdedRNN  # noqa: E402


def approx(a, b, tol=1e-6):
    """Tolerant float equality; tensor or scalar."""
    if torch.is_tensor(a):
        a = a.detach().cpu().numpy()
    if torch.is_tensor(b):
        b = b.detach().cpu().numpy()
    import numpy as np
    return bool(np.allclose(a, b, atol=tol))


# ---------------------------------------------------------------------------
# Test 1. When threshold = 0.5, the wrapper is the identity in probability
# space.  This is the backward-compatibility guarantee: code that used to
# work with the base model must continue to work with the wrapper.
# ---------------------------------------------------------------------------
def test_identity_at_half():
    # logits chosen to span a wide range: very negative, near zero, positive
    base = FakeRNN(fixed_logits=[[-3.0], [-0.5], [0.0], [0.5], [3.0]])
    wrapper = ThresholdedRNN(base_model=base, threshold=0.5)

    base_probs = torch.sigmoid(base.pred_logits(None))
    wrapped_probs = wrapper(torch.zeros(5, 1))  # input ignored by fake

    assert approx(base_probs, wrapped_probs), \
        f"identity broken: base={base_probs.flatten().tolist()}, " \
        f"wrapped={wrapped_probs.flatten().tolist()}"
    print("Test 1 (identity at threshold=0.5):                 OK")


# ---------------------------------------------------------------------------
# Test 2. A logit equal to logit(threshold) must produce a wrapped
# probability of exactly 0.5.  This is *the* defining property — the whole
# point of the wrapper is that this equation holds.
# ---------------------------------------------------------------------------
def test_threshold_maps_to_half():
    tau = 0.793
    # logit(0.793) = log(0.793 / 0.207) ≈ 1.34379
    c = math.log(tau / (1.0 - tau))
    # Make the base model emit exactly this logit, so its probability is tau.
    base = FakeRNN(fixed_logits=[[c]])
    wrapper = ThresholdedRNN(base_model=base, threshold=tau)

    wrapped = wrapper(torch.zeros(1, 1))
    assert approx(wrapped, torch.tensor([[0.5]])), \
        f"tau should map to 0.5, got {wrapped.item():.6f}"
    print(f"Test 2 (base prob {tau} → wrapped prob 0.5):        OK")


# ---------------------------------------------------------------------------
# Test 3. Ordering of students by probability is preserved.  We hand the
# base model a sorted list of logits (so base probs are sorted) and check
# that the wrapped probs are still sorted in the same order.
# ---------------------------------------------------------------------------
def test_monotonic_ordering():
    sorted_logits = [[-2.0], [-1.0], [0.0], [1.0], [2.0]]
    base = FakeRNN(fixed_logits=sorted_logits)
    wrapper = ThresholdedRNN(base_model=base, threshold=0.793)

    wrapped = wrapper(torch.zeros(5, 1)).flatten().tolist()
    is_sorted = all(wrapped[i] <= wrapped[i + 1] for i in range(len(wrapped) - 1))
    assert is_sorted, f"wrapped not monotonic: {wrapped}"
    print(f"Test 3 (ordering preserved): wrapped = {[round(x, 4) for x in wrapped]}  OK")


# ---------------------------------------------------------------------------
# Test 4. Outputs are valid probabilities (in [0, 1]) for any finite logit
# input.  The logit-shift approach guarantees the output is bounded in
# [0, 1] because sigmoid's range is (0, 1) mathematically and [0, 1] in
# float32 with saturation at extremes.  Probability-space subtraction, by
# contrast, produces values outside [0, 1] — e.g., base prob 0.1 minus
# shift 0.293 = -0.193, which breaks DiCE's cross-entropy loss.
#
# In practice our RNN's logits sit in roughly [-3, +5], nowhere near the
# ±50 range needed to saturate sigmoid; this test uses extreme values
# only to verify the wrapper stays well-defined even in worst cases.
# ---------------------------------------------------------------------------
def test_outputs_are_valid_probabilities():
    # Very extreme logits that would make probability-space shifts fail.
    extreme_logits = [[-50.0], [-10.0], [0.0], [10.0], [50.0]]
    base = FakeRNN(fixed_logits=extreme_logits)

    for tau in [0.1, 0.5, 0.793, 0.95]:
        wrapper = ThresholdedRNN(base_model=base, threshold=tau)
        wrapped = wrapper(torch.zeros(5, 1))
        assert (wrapped >= 0.0).all() and (wrapped <= 1.0).all(), \
            f"tau={tau}: wrapped has value outside [0, 1]: " \
            f"{wrapped.flatten().tolist()}"
    print("Test 4 (outputs in [0, 1] for extreme logits):     OK")


# ---------------------------------------------------------------------------
# Test 5. Classification agreement: for every input, the wrapper's 0.5
# threshold and the base model's `tau` threshold must classify the same
# way.  This is the operational equivalence that makes the wrapper a
# faithful stand-in for the real threshold.
# ---------------------------------------------------------------------------
def test_classification_agreement():
    # Spread logits across the probability space — some below tau, some above.
    logits = [[-2.0], [0.0], [0.5], [1.0], [1.344], [1.5], [3.0]]
    base = FakeRNN(fixed_logits=logits)
    tau = 0.793
    wrapper = ThresholdedRNN(base_model=base, threshold=tau)

    base_probs = torch.sigmoid(base.pred_logits(None)).flatten()
    wrapped_probs = wrapper(torch.zeros(len(logits), 1)).flatten()

    base_class = (base_probs >= tau).tolist()
    wrapped_class = (wrapped_probs >= 0.5).tolist()
    assert base_class == wrapped_class, \
        f"classification mismatch: base={base_class}, wrapped={wrapped_class}"
    print(f"Test 5 (classifications agree across {len(logits)} samples): OK")


# ---------------------------------------------------------------------------
# Test 6. Gradients flow through the wrapper.  DiCE's counterfactual search
# is gradient-based, so the wrapper must be differentiable end-to-end with
# respect to its input.  A NaN or disconnected-graph result here would
# mean DiCE could not make progress.
# ---------------------------------------------------------------------------
def test_gradient_flows_through_wrapper():
    # Build a *real* learnable base model so inputs participate in the graph.
    class TinyLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(3, 1)

        def pred_logits(self, x, length=None, start_index=0):
            # Accept 2D (batch, features); just run the linear layer.
            return self.lin(x)

        def device(self):
            return next(self.parameters()).device

    base = TinyLinear()
    wrapper = ThresholdedRNN(base_model=base, threshold=0.793)

    x = torch.randn(4, 3, requires_grad=True)
    out = wrapper(x)
    # A trivial "loss": sum of outputs.  Just enough to trigger backprop.
    loss = out.sum()
    loss.backward()

    assert x.grad is not None, "input grad is None — autograd graph broken"
    assert torch.isfinite(x.grad).all(), \
        f"input grad has NaN/Inf: {x.grad}"
    print("Test 6 (gradients flow through wrapper):           OK")


# ---------------------------------------------------------------------------
# Test 7. The threshold must be strictly in (0, 1).  Edge values should
# raise rather than silently producing Inf.
# ---------------------------------------------------------------------------
def test_threshold_validation():
    base = FakeRNN(fixed_logits=[[0.0]])
    for bad_tau in [0.0, 1.0, -0.1, 1.1]:
        try:
            ThresholdedRNN(base_model=base, threshold=bad_tau)
        except ValueError:
            continue
        raise AssertionError(f"threshold={bad_tau} should have raised ValueError")
    print("Test 7 (rejects threshold outside (0, 1)):         OK")


if __name__ == "__main__":
    tests = [
        test_identity_at_half,
        test_threshold_maps_to_half,
        test_monotonic_ordering,
        test_outputs_are_valid_probabilities,
        test_classification_agreement,
        test_gradient_flows_through_wrapper,
        test_threshold_validation,
    ]
    failed = 0
    for t in tests:
        try:
            t()
        except AssertionError as e:
            print(f"FAILED: {t.__name__}")
            print(f"  {e}")
            failed += 1

    print()
    print(f"{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(0 if failed == 0 else 1)
