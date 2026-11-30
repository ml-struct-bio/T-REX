# Notes for coding agents

Follow CONTRIBUTING.md: run `bash scripts/release_check.sh python` before proposing a change, keep archive keys, CLI flags, defaults and LLM prompt bytes unchanged unless the change is intended, and regenerate the prompt snapshot only with `python scripts/all_prompts.py > trex/data/docs/all_prompts_snapshot.txt`. Run GPU or cluster work only through the documented Slurm entry points (`trex prepare` and the prepared `launch.sbatch`).
