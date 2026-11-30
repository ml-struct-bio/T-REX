"""Generate/check derived method-card views from per-method owners. No campaign calls.

Run with --check in verification; without it update only derived card hashes and
the method_context view (target_frame_campaign.json).
Scientific prose and parameters are never invented by this utility.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    changes = []
    def write(path, data, indent=2):
        text = json.dumps(data, indent=indent, ensure_ascii=False) + '\n'
        if path.read_text() != text:
            changes.append(str(path.relative_to(root)))
            if not args.check:
                path.write_text(text)
    for path in sorted((root/'trex/data/config/methods').glob('*.json')):
        if path.name == 'index.json':
            continue
        doc = json.loads(path.read_text())
        for card in doc['variants'].values():
            body = {k:v for k,v in card.items() if k != 'card_sha256'}
            card['card_sha256'] = hashlib.sha256(json.dumps(body, sort_keys=True,
                separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
        write(path, doc)
    if args.check and changes:
        raise SystemExit('Stale method card hashes: ' + ', '.join(changes))
    from trex.methods.cards import context
    for prefix in ('trex/data/config/trex', 'config/trex'):
        path = root/prefix/'target_frame_campaign.json'
        if path.exists():
            doc = json.loads(path.read_text())
            doc['method_context'] = context('target_frame')
            write(path, doc)
    if args.check and changes:
        raise SystemExit('Stale generated views: ' + ', '.join(changes))
    print('Method card views match owners' if not changes else '\n'.join(changes))


if __name__ == '__main__':
    main()
