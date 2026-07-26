"""Minecraft / VPT build (MC-0+). Linux/cluster only — do not import the env on Windows.

Modules:
  env_spec  the verified VPT obs/action interface contract (pure python, importable anywhere)
  env       MineStudio/minerl HumanSurvival wrapper (lazy import; Linux GPU only)
  ingest    contractor/VPT-rollout data -> our shard format

See minecraft/README.md for the MC-0 setup recipe and definition-of-done checklist,
and ../minecraft-build-plan.md for the full staged plan.
"""
