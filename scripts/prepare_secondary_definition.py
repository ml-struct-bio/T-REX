#!/usr/bin/env python3
"""Derive opt-in goal settings; never approve, submit, or edit the SU-only base.

Copies are prepare-time artifacts with their base hashes recorded. The original
YAML still owns duration, models, AF2 counts and resource settings. Only the
explicitly approved secondary scope is changed here. Execution contracts and
native inputs remain required; certification is a separate optional workflow.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trex.campaign.variants import OPTIMIZERS, derive  # noqa: E402


def prepare(base: Path, output: Path, *, optimizers=None, goals=None, diagnostics=None):
    """Derive from an explicit goal list; no optimizers unless they are selected.

    Goals describe outcomes, not tool permission. The derivation lives in
    trex.campaign.variants (campaign.yaml's ``variant`` switch uses the same one).
    """
    return derive(base, output, optimizers=optimizers, goals=goals, diagnostics=diagnostics)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--optimizers',nargs='*',choices=OPTIMIZERS,default=None,
                        help='Allowed optional optimizers; pass this flag alone for none. Default: none.')
    parser.add_argument('--goals-file',type=Path,required=True,
                        help='JSON/YAML secondary-goal list; [] means SU-only.')
    parser.add_argument("--diagnostic-groups", nargs="*",
                        help="Independent diagnostic groups; pass alone for none. Default: none.")
    args=parser.parse_args()
    goals = yaml.safe_load(args.goals_file.read_text())
    if goals is None:
        parser.error('--goals-file must contain a list; use [] for SU-only')
    diagnostics = ({"enabled_groups": args.diagnostic_groups}
                   if args.diagnostic_groups is not None else None)
    print(prepare(args.base,args.output,optimizers=args.optimizers,goals=goals,diagnostics=diagnostics))
