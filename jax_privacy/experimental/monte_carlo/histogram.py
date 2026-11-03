# Copyright 2026 DeepMind Technologies Limited.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Monte Carlo privacy-loss histogram accumulation.

Monte Carlo privacy accounting is fundamentally compute-intensive (requiring
hundreds of millions to billions of samples for typical values of ``delta``),
but it is not memory-intensive if samples are accumulated into a discrete
histogram of fixed size. ``privacy_loss_histogram`` draws dominating-pair
observations in microbatches, scores each observation's privacy loss, and
accumulates the discretized losses into a ``PrivacyLossHistogram`` as described
in Section 3.4 (Algorithm 3) of https://arxiv.org/abs/2610.12712.
"""

import dataclasses
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax_privacy import _validate
from jax_privacy import batch_selection
from jax_privacy.experimental.monte_carlo import jax_sample_generation
from jax_privacy.experimental.monte_carlo import jax_scoring
import numpy as np

__all__ = [
    'PrivacyLossHistogram',
    'privacy_loss_histogram',
]

# Strategies whose scoring is supported by jax_scoring.compute_privacy_loss.
_Strategy = (
    batch_selection.MinSepRandomAllocation
    | batch_selection.RandomAllocationSampling
)


def _make_pattern_sampler(strategy: _Strategy):
  """Returns ``key -> (positions, poisson_mask)`` for ``strategy``."""
  if isinstance(strategy, batch_selection.RandomAllocationSampling):
    return lambda key: jax_sample_generation.sample_random_allocation(
        key,
        strategy.cycle_length,
        strategy.total_participations,
        strategy.iterations,
        sampling_prob=strategy.sampling_prob,
    )
  if isinstance(strategy, batch_selection.MinSepRandomAllocation):
    return lambda key: jax_sample_generation.sample_min_sep_random_allocation(
        key,
        strategy.min_sep,
        strategy.total_participations,
        strategy.iterations,
        random_rotation=strategy.random_rotation,
        sampling_prob=strategy.sampling_prob,
    )
  raise ValueError(f'Unsupported strategy: {type(strategy).__name__}')


def _round_up_to_bin(
    loss: jax.Array, grid_lo: float, grid_step: float, n_bins: int
) -> jax.Array:
  """Rounds losses UP onto the grid, as bin indices in ``[0, n_bins + 1]``."""
  # Discretization follows dp_accounting's pessimistic PLD convention: bin i in
  # 0..n_bins is the grid point grid_lo + i*grid_step (an over-estimate of the
  # true loss); losses <= grid_lo clamp to bin 0 and losses > grid_hi map to the
  # +inf overflow bin at index n_bins + 1.
  idx = jnp.ceil((loss - grid_lo) / grid_step).astype(jnp.int32)
  return jnp.clip(idx, 0, n_bins + 1)


@dataclasses.dataclass(frozen=True)
class PrivacyLossHistogram:
  """Privacy losses rounded UP onto a fixed grid (a pessimistic PLD).

  The grid covers ``[grid_lo, grid_hi]`` in ``grid_step`` increments. The count
  arrays have ``n_bins + 2`` entries: index ``i`` in ``0 .. n_bins`` holds the
  mass rounded up to grid point ``grid_lo + i * grid_step``, and index
  ``n_bins + 1`` holds the ``+inf`` overflow mass (losses above ``grid_hi``).
  Following ``dp_accounting``'s PLD convention, rounding up makes each stored
  loss an over-estimate of the true loss, so downstream hockey-stick accounting
  on this histogram over-estimates ``delta`` (up to Monte Carlo error).

  Attributes:
    counts_pos: Histogram of ``L(y)`` for ``y ~ P``. Shape ``(n_bins + 2,)``.
    counts_neg: Histogram of ``-L(y)`` for ``y ~ Q``. Shape ``(n_bins + 2,)``.
    grid_lo: Lowest grid point (bin 0).
    grid_hi: Highest grid point (bin ``n_bins``).
    grid_step: Spacing between grid points.
  """

  counts_pos: np.ndarray
  counts_neg: np.ndarray
  grid_lo: float
  grid_hi: float
  grid_step: float

  @property
  def n_bins(self) -> int:
    """The number of in-range grid points minus one."""
    return len(self.counts_pos) - 2

  @property
  def num_samples(self) -> int:
    """The number of samples per direction."""
    return int(np.sum(self.counts_pos))

  @property
  def overflow_fraction(self) -> float:
    """Largest fraction of either direction's mass in the overflow bin.

    A nonzero value means the grid's upper bound is too low: those samples land
    above ``grid_hi`` and are treated pessimistically (as ``+inf``) by any
    downstream accounting, so widen ``grid_hi`` for a tighter estimate.
    """
    pos = self.counts_pos[-1] / max(1, self.num_samples)
    neg = self.counts_neg[-1] / max(1, self.num_samples)
    return float(max(pos, neg))

  def __add__(self, other: Any) -> 'PrivacyLossHistogram':
    if not isinstance(other, PrivacyLossHistogram):
      return NotImplemented
    self_meta = (self.grid_lo, self.grid_hi, self.grid_step)
    other_meta = (other.grid_lo, other.grid_hi, other.grid_step)
    assert self_meta == other_meta
    return PrivacyLossHistogram(
        counts_pos=self.counts_pos + other.counts_pos,
        counts_neg=self.counts_neg + other.counts_neg,
        grid_lo=self.grid_lo,
        grid_hi=self.grid_hi,
        grid_step=self.grid_step,
    )

  def __radd__(self, other: object) -> Any:
    # Enables built-in sum() which initializes its accumulator to int 0.
    if other == 0:
      return self
    return NotImplemented


def _accumulate_bincounts(
    per_sample, num_samples, num_bins, *, microbatch_size
):
  """Sums per-sample bin indices into histograms of length ``num_bins``."""
  # A fori_loop over microbatches derives sample indices from the loop counter,
  # so no length-num_samples buffer is materialized and peak memory is
  # O(num_bins + microbatch_size).

  def block(start):
    indices = start + jnp.arange(microbatch_size, dtype=jnp.uint32)
    bins = jax.vmap(per_sample)(indices)
    return jax.tree.map(lambda b: jnp.bincount(b, length=num_bins), bins)

  def body(i, carry):
    return jax.tree.map(jnp.add, carry, block(i * microbatch_size))

  num_microbatches = num_samples // microbatch_size
  return jax.lax.fori_loop(1, num_microbatches, body, block(0))


# Compile the entire pipeline (sampling, scoring, and histogram accumulation)
# into a single jitted function for efficiency.
@jax.jit(
    static_argnums=(0,),
    static_argnames=(
        'num_samples',
        'n_bins',
        'grid_lo',
        'grid_step',
        'microbatch_size',
    ),
)
def _sample_losses_and_bin(
    strategy: _Strategy,
    noise_multiplier: float,
    c_col: jax.typing.ArrayLike,
    key: jax.Array,
    *,
    num_samples: int,
    n_bins: int,
    grid_lo: float,
    grid_step: float,
    microbatch_size: int,
) -> tuple[jax.Array, jax.Array]:
  """Jitted sampling + scoring + histogram accumulation (see public wrapper)."""
  iterations = strategy.iterations
  sample_pattern = _make_pattern_sampler(strategy)

  def per_sample(index: jax.Array) -> tuple[jax.Array, jax.Array]:
    # Algorithm 3 of https://arxiv.org/abs/2610.12712: draw a participation
    # pattern, form positive/negative observations, and score both directions.
    sample_key = jax.random.fold_in(key, index)
    pattern_key, pos_key, neg_key = jax.random.split(sample_key, 3)
    pattern, keep = sample_pattern(pattern_key)
    mode = jax_sample_generation.banded_c_times_pattern(
        c_col, pattern, iterations, keep
    )
    noise_pos = jax.random.normal(pos_key, (iterations,), dtype=c_col.dtype)
    noise_neg = jax.random.normal(neg_key, (iterations,), dtype=c_col.dtype)
    # Positive: y ~ P (mode + noise); negative: y ~ Q (noise), loss negated.
    loss_pos = jax_scoring.compute_privacy_loss(
        strategy, mode + noise_multiplier * noise_pos, noise_multiplier, c_col
    )
    loss_neg = -jax_scoring.compute_privacy_loss(
        strategy, noise_multiplier * noise_neg, noise_multiplier, c_col
    )
    return (
        _round_up_to_bin(loss_pos, grid_lo, grid_step, n_bins),
        _round_up_to_bin(loss_neg, grid_lo, grid_step, n_bins),
    )

  return _accumulate_bincounts(
      per_sample, num_samples, n_bins + 2, microbatch_size=microbatch_size
  )


def privacy_loss_histogram(
    strategy: _Strategy,
    noise_multiplier: float,
    c_col: jax.typing.ArrayLike,
    key: jax.Array,
    *,
    num_samples: int,
    microbatch_size: int | None = None,
    grid_lo: float = -20.0,
    grid_hi: float = 30.0,
    grid_step: float = 1e-3,
) -> PrivacyLossHistogram:
  """Accumulates the privacy-loss histogram for a strategy and noise level.

  Implements the batched Monte Carlo sampling, scoring, and histogram
  accumulation pipeline of Section 3.4 (Algorithm 3) of
  https://arxiv.org/abs/2610.12712. Draws ``num_samples`` dominating-pair
  observations in each direction (rounded up to a whole number of microbatches),
  scores them with ``jax_scoring.compute_privacy_loss``, and rounds the losses
  up onto the grid ``[grid_lo, grid_hi]`` in steps of ``grid_step``. All work
  runs in a single jitted ``fori_loop``, so peak memory scales with the number
  of bins plus one microbatch of activations, not with ``num_samples``.

  Args:
    strategy: The batch selection strategy. Supported:
      ``MinSepRandomAllocation`` and ``RandomAllocationSampling``.
    noise_multiplier: Standard deviation ``sigma`` of the Gaussian noise.
    c_col: The nonzero first-column band of the Toeplitz matrix ``C``, with
      ``len(c_col) <= b`` so participation bands do not overlap.
    key: JAX PRNG key.
    num_samples: Minimum number of samples per direction; rounded up to a whole
      multiple of ``microbatch_size``.
    microbatch_size: Samples processed per loop step (the memory/speed knob).
      Larger values run faster but use more device memory; ``num_samples`` is
      rounded up to a multiple of this so every microbatch is full. If ``None``,
      all ``num_samples`` are processed in a single step.
    grid_lo: Lowest grid point.
    grid_hi: Highest grid point.
    grid_step: Spacing between grid points.

  Returns:
    A ``PrivacyLossHistogram``.
  """
  n_bins = int(round((grid_hi - grid_lo) / grid_step))
  if microbatch_size is None:
    microbatch_size = num_samples
  _validate.positive(num_samples=num_samples, microbatch_size=microbatch_size)
  microbatch_size = min(microbatch_size, num_samples)
  # Round up so every microbatch is full; treats num_samples as a minimum.
  num_samples = math.ceil(num_samples / microbatch_size) * microbatch_size

  kwargs = dict(
      num_samples=num_samples,
      n_bins=n_bins,
      grid_lo=grid_lo,
      grid_step=grid_step,
      microbatch_size=microbatch_size,
  )
  counts_pos, counts_neg = _sample_losses_and_bin(
      strategy, noise_multiplier, c_col, key, **kwargs
  )
  return PrivacyLossHistogram(
      counts_pos=np.asarray(counts_pos),
      counts_neg=np.asarray(counts_neg),
      grid_lo=grid_lo,
      grid_hi=grid_hi,
      grid_step=grid_step,
  )
