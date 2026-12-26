"""Optional read-only validation of original f627ca4 extension checkpoints, no GPU."""
import argparse
from pathlib import Path

from lsf_confirm_data import require
from lsf_confirm_io import read, unseal
from sdc_extend import dataset, load_mode, chunks, OLD_BUDGET, EXTEND, MODES
from sdc_reason import evaluate


def check_batch(batch, indices, olds):
    require([r['index'] for r in batch] == indices, 'missing, duplicate or reordered sample')
    for r in batch:
        ids = r['sample']['generated_ids']
        old = olds[r['index']]['generated_ids']
        require(OLD_BUDGET < len(ids) <= EXTEND['budget'] and ids[:OLD_BUDGET] == old,
                'continuation changed the saved prefix')


def verify(root):
    checksum, manifest = unseal(root)
    base = root/'base'
    src = base/'source'
    frozen, _ = unseal(src)
    recovery, _ = unseal(base)
    require(manifest['extend'] == EXTEND and manifest['base']['source_manifest'] == frozen
            and manifest['base']['recovery_manifest'] == recovery, 'different source or protocol')
    rows, items = dataset()
    for mode in MODES:
        plans, olds, found = load_mode(root, base, mode, rows, items, checksum, False, None)
        targets = [i for i in range(len(items)) if olds[i].get('truncated')
                 and plans[i]['budget'] == OLD_BUDGET]
        require(set(found) == set(targets), 'incomplete extension')
        for k, indices in enumerate(chunks(targets, items)):
            record = read(root/'raw'/mode/f'{k:04d}.json')
            check_batch(record['samples'], indices, olds)
        hardware = read(src/'hardware.json')
        for i in targets:
            pair = items[i]['pair']
            evaluate(mode, found[i]['sample'], dict(plans[i], budget=EXTEND['budget']),
                     rows[pair[0]['program']], pair, hardware)
        print(mode, len(targets), 'prefixes verified, still cut',
              sum(found[i]['sample']['truncated'] for i in targets))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    verify(parser.parse_args().root)
