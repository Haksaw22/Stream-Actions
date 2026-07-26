"""VLM — pretrained-LLM-as-action-substrate research scaffold.

Step 1 (this package): the falsifying-experiment harness on Crafter.
- env:      Crafter wrapper exposing image + ground-truth symbolic state.
- collect:  trajectory collection -> standardized .npz shards.
- dataset:  shards -> Decision-Transformer training windows (+ control hooks).
- model:    from-scratch Decision Transformer (+ Step-2 init swap-points).
- train:    offline training loop.
- evaluate: closed-loop Crafter rollout + Crafter Score / survival metrics.
- probe:    near-zero-cost action co-occurrence geometry probe (no model needed).

See research-findings.md for the experiment design this implements.
"""

__version__ = "0.1.0"
