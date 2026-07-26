import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from proto.latentgrid import LatentGrid, N_MODES, N_ACTIONS

# CHECK 1: forced-mode rollouts byte-identical across modes (obs + grid + state + pos/dir),
# under identical action sequences and identical env seed.
rng = np.random.default_rng(123)
n_fail = 0
for trial in range(50):
    seed = int(rng.integers(1 << 31))
    actions = rng.integers(0, N_ACTIONS, size=40)
    trajs = []
    for forced in range(N_MODES):
        env = LatentGrid(seed=seed)
        o = env.reset()
        env.mode = forced              # force the latent AFTER reset (rng state preserved)
        rec = [(o["grid"].tobytes(), o["state"].tobytes())]
        for a in actions:
            o, _, done, info = env.step(int(a))
            rec.append((o["grid"].tobytes(), o["state"].tobytes(),
                        env.pos.tobytes(), env.dir, env.grid.tobytes()))
        trajs.append(rec)
    for m in range(1, N_MODES):
        if trajs[m] != trajs[0]:
            n_fail += 1
            print(f"trial {trial}: mode {m} traj DIFFERS from mode 0")
print(f"CHECK1 forced-mode byte-identity: {50-n_fail}/50 trials identical across all 4 modes")

# CHECK 2: at pre-evidence steps (n_prior_uses==0), prev_outcome must be all-zero in the data.
from proto.latentgrid import collect_episodes
eps = collect_episodes(n_episodes=200, seed=7)
bad = 0; npre = 0
for e in eps:
    for s in e:
        if s["n_prior_uses"] == 0:
            npre += 1
            if np.abs(s["prev_outcome"]).sum() > 0:
                bad += 1
print(f"CHECK2 pre-evidence steps with nonzero prev_outcome: {bad}/{npre}")

# CHECK 3: mode value vs layout independence — decode mode from RAW first obs (flattened grid+state)
# with a simple logistic probe, episode-level by construction (one row per episode).
import torch, torch.nn as nn, torch.nn.functional as F
X = np.stack([np.concatenate([e[0]["grid"].ravel(), e[0]["state"]]) for e in eps]).astype(np.float32)
y = np.array([e[0]["mode"] for e in eps])
idx = np.random.default_rng(0).permutation(len(X)); cut = int(0.7*len(X))
tr, te = idx[:cut], idx[cut:]
W = nn.Linear(X.shape[1], N_MODES); opt = torch.optim.Adam(W.parameters(), lr=1e-2)
Xt, yt = torch.tensor(X[tr]), torch.tensor(y[tr])
for _ in range(500):
    opt.zero_grad(); F.cross_entropy(W(Xt), yt).backward(); opt.step()
acc = float((W(torch.tensor(X[te])).argmax(1).numpy() == y[te]).mean())
print(f"CHECK3 raw-first-obs -> mode decode acc: {acc:.3f} (chance 0.25)")
