"""Same GRU time, paired confidence estimates, one delayed target per request."""
import math

import numpy as np

from .mission10 import Planner as Timing, VesselMargin
from .wave17 import Calibration, Network, Settings


class Feedback(VesselMargin):
    """Keep the reference arm for paired measurement, isolate the two residual streams."""

    def __init__(self, config, risk):
        super().__init__(config)
        self.wave = Calibration(risk)

    def observe(self, mu, rms):
        if self.wave.pending is None:
            raise RuntimeError("missing confirmation")
        wave_mu = self.wave.pending[0]
        super().observe(mu, rms)
        self.wave.observe(wave_mu, rms)


class Planner(Timing):
    """Only the standard profile. The second stage cannot change a slot or delay it."""

    def __init__(self, timing, network=None):
        self.risk = Settings.load()
        self.network = network if network is not None else Network(self.risk.seeds)
        super().__init__(timing, 'standard')

    def reset(self):
        super().reset()
        self.cal = Feedback(self.model.cfg, self.risk)

    def evaluate(self, g, j):
        if self.cal.wave.pending is not None:
            raise RuntimeError("previous request not settled")
        row = super().evaluate(g, j)
        if row['state'] == 'wait' or row['fallback'] or self.fault:
            return row
        # This is the very same history that just made the time commitment.
        try:
            z = self.network.infer(np.asarray(g)[None])
            if (z.shape != (1, 31) or not np.isfinite(z).all()
                    or z[0, 0] < 0 or z[0, 21] < z[0, 0]):
                raise ValueError("invalid confirmation")
            mu = float(z[0, 0])
            width = max(.025 + .05 * mu, float(z[0, 21]) - mu)
            q = self.cal.wave.margin_factor()
            upper = max(row['estimate'], mu + q * width)
            if not math.isfinite(upper):
                raise ValueError("invalid upper bound")
        except Exception:
            # ORT execution providers can use provider-specific exception types.
            # A failed confirmation is never an invitation to use the old approval.
            row.update(decision='temkinli', fallback=True, cause='model_fault',
                       reason='confirmation_fault')
            return row
        yes = upper <= self.profile.budget
        self.cal.wave.commit(mu, width, yes)
        row.update(reference=row['decision'], reference_upper=row['upper'],
                   wave_estimate=mu, width=width, q=q, upper=upper,
                   margin=upper-row['estimate'], decision='oner' if yes else 'temkinli',
                   cause='within_budget' if yes else
                   'motion' if row['estimate'] > self.profile.budget else 'uncertain')
        return row
