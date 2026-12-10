"""Step-by-step replay of several policies at once, for the live dashboard page.

Same rules as replay.replay: at step `now` every policy sees only the series up to `now`, and the
label for a forecast is released to it only when its target time arrives. The frozen network runs
once per step and its output is shared; each policy then applies its own adjustment, which is
exact because none of the policies here change the network's weights.
"""
from collections import defaultdict

import numpy as np
import torch

from replay import SEQ, forecast, make_input


class LiveReplay:
    def __init__(self, model, speed, tod, scaler, policies, t_start, device="cuda:0"):
        self.model, self.speed, self.tod, self.scaler = model.eval(), speed, tod, scaler
        self.policies, self.device, self.now = policies, device, t_start - 1
        self.preds = {name: {} for name in policies}  # issue time -> (12, N) forecast in mph
        self.pending = defaultdict(list)             # target time -> [(issue time, k)]

    def step(self):
        """Advance one 5-minute step. Returns `now` and, per policy, the alarms raised at it."""
        self.now += 1
        now, mean, std = self.now, *self.scaler
        due = self.pending.pop(now, [])
        alarms = {}
        for name, pol in self.policies.items():
            labels = [(s, k, self.preds[name][s][k], self.speed[now]) for s, k in due]
            n = len(getattr(pol, "alarms", []))
            pol.step(now, labels, self.speed[: now + 1])
            alarms[name] = len(getattr(pol, "alarms", [])) > n
        with torch.no_grad():
            x = make_input(self.speed, self.tod, now, self.scaler).to(self.device)
            base = forecast(self.model, x)
            for name, pol in self.policies.items():
                out = pol.adjust(base[None], x)[0] if hasattr(pol, "adjust") else base
                self.preds[name][now] = out.cpu().numpy() * std + mean
        for k in range(SEQ):
            self.pending[now + 1 + k].append((now, k))
        for p in self.preds.values():  # only the last SEQ issue times can still be needed
            p.pop(now - SEQ - 1, None)
        return now, alarms

    def forecast_for(self, name, target, h):
        """Forecast of `name` for time `target`, issued h steps earlier (nan if not issued yet)."""
        row = self.preds[name].get(target - h)
        return row[h - 1] if row is not None else None


if __name__ == "__main__":
    # check: the shared-network live replay gives exactly what replay.replay gives per policy
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    import adapt
    import data
    import gwn
    import replay

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    ckpt = sorted((data.ROOT / "checkpoints").glob("metr_exp1_best_*.pth"))[-1]
    df = data.load_speed_df()
    speed, tod = df.values, replay.time_of_day(df.index)
    scaler = data.official_scaler()
    t0, n = data.test_start(len(speed)), 40
    model = gwn.build(dev, ckpt)
    mk = lambda: {"static": replay.Static(),
                  "ewma": adapt.EWMAResidual(model, tod, scaler, dev, alpha=0.1, decay=0.7)}
    live = LiveReplay(model, speed, tod, scaler, mk(), t0, dev)
    for _ in range(n):
        live.step()
    for name, pol in mk().items():
        ref = replay.replay(gwn.build(dev, ckpt), speed, tod, scaler, t0, t0 + n - 1, pol, dev)["preds"]
        for i in range(n - SEQ - 1, n):
            assert np.allclose(live.preds[name][t0 + i], ref[i], atol=1e-3), (name, i)
    print(f"ok: live replay matches replay.replay for static and ewma over {n} steps on {dev}")
