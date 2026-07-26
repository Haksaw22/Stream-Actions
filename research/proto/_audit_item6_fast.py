import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
torch.set_num_threads(4)
from proto.latentgrid import collect_episodes
from proto.recurrent_probe import probe, train_recurrent

seed = 0
eps = collect_episodes(n_episodes=500, seed=seed, epsilon=0.25)
rng = np.random.default_rng(seed)
idx = rng.permutation(len(eps)); cut = int(0.7 * len(eps))
train_eps = [eps[i] for i in idx[:cut]]; test_eps = [eps[i] for i in idx[cut:]]
m = train_recurrent(train_eps, steps=3000, seed=seed, ablate_outcome=False)
rep = probe(m, test_eps, seed=seed, n_null=30)
for k, v in rep.items():
    if k != "verdict": print(f"  {k}: {v}")
print(rep["verdict"][:160])
