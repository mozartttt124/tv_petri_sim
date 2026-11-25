from __future__ import annotations

import json

from common import RESULTS, TVParams, run_model


def main(n_events: int = 64):
    prm = TVParams()
    r, sim = run_model(
        prm, t_mod=2000.0, t_warm=0.0, seed=7, trace=True, trace_limit=2000
    )
    trace = sim.trace
    k = next(
        i for i, e in enumerate(trace) if e["transition"] == "Не пройшов контроль"
    )
    fragment = (
        trace[:24] + [None] + trace[max(24, k - 6) : max(24, k - 6) + n_events - 24]
    )
    sim.trace = [e for e in fragment if e is not None]
    out = {
        "gap_after": 24,
        "places": [p.short for p in sim.net.places],
        "place_names": [p.name for p in sim.net.places],
        "transitions": [t.short for t in sim.net.transitions],
        "transition_names": [t.name for t in sim.net.transitions],
        "events": sim.trace,
    }
    json.dump(
        out, open(f"{RESULTS}/protocol.json", "w"), ensure_ascii=False, indent=1
    )
    for e in sim.trace:
        print(
            f"{e['t']:9.3f}  {e['kind']:6s} {e['transition']:22s} M={e['marking']}  b={e['buffers']}"
        )


if __name__ == "__main__":
    main()
