"""Verify new training does not overlap the board's original 666-image holdout."""
import hashlib
import json
from pathlib import Path

work = Path('/tmp/medimotion-work')
dataset = Path('/tmp/medimotion-data/improved-coco')
manifest = json.loads((dataset / 'source-manifest.json').read_text())
frozen = work / 'improvement-data/frozen-board-test666'
files = [p for p in frozen.rglob('*') if p.suffix.lower() in ('.jpg', '.png', '.jpeg')]
actual = {hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
if len(files) != 666:
    raise ValueError(f'Expected 666 board images; found {len(files)}')
train = {r['sha256'] for r in manifest['train']}
test = {r['sha256'] for r in manifest['test']}
report = {'board_test_images': len(files), 'board_unique_content_hashes': len(actual),
          'reconstructed_test_matching_board': len(actual & test),
          'board_test_overlaps_new_training': len(actual & train)}
(work / 'improvement-data/frozen-test-audit.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
if report['board_test_overlaps_new_training']:
    raise ValueError('Do not continue: board holdout occurs in new training sources')
if actual != test:
    raise ValueError('Reconstructed test differs from the board; inspect source identities')
