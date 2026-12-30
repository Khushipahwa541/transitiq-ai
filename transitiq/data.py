"""Generate seeded historical journeys. The mechanism is transparent and synthetic."""
import numpy as np
import pandas as pd
from .network import EDGES, FEATURES

def generate(days=240, samples_per_day=145, seed=42):
    rng = np.random.default_rng(seed)
    edges = list(EDGES.values())
    rows = []
    for day in range(days):
        weekday=day%7
        weather = rng.beta(1.3, 3.5)
        shared_shock = rng.normal(0, .45)
        for _ in range(samples_per_day):
            edge = edges[rng.integers(len(edges))]
            hour = int(rng.integers(6,24))
            peak = int(hour in (7,8,9,16,17,18,19) and weekday<5)
            rain = float(np.clip(weather + rng.normal(0,.13),0,1))
            event = int(rng.random() < (.20 if weekday>=4 and hour>=16 else .04))
            traffic = float(np.clip(.24+.31*peak+.14*event+.18*rain+rng.normal(0,.13),0,1))
            # Heteroscedastic delays; nonlinear traffic, interactions, season drift.
            base = (0.20 + edge["km"]*.18 + 5.6*traffic**2 +
                    rain*(1.8+2.5*traffic) + 1.5*peak +
                    event*(1.1+2.7*traffic) + .008*day + shared_shock)
            base *= .63 if edge["priority"] else 1.0
            noise = rng.normal(0, .75+2.0*traffic+1.2*rain)
            incident = rng.exponential(3.4) if rng.random()<(.02+.10*traffic) else 0
            delay = max(0.,base+noise+incident)
            rows.append(dict(edge, day=day, hour=hour, weekday=weekday,
                             rain=rain, traffic=traffic, event=event, delay=delay))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser(); p.add_argument("--output",default="artifacts/synthetic_journeys.csv"); args=p.parse_args()
    generate().to_csv(args.output,index=False)
    print(args.output)
