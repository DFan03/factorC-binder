"""Check new RFD4 complexes: chain A 63 res (renumberable 574-636, 51st = ASN), chain B 60-100 res, no duplicates vs reference shards.
Usage: python3 -I check_gen2.py <arm dir> <new shards, e.g. 4,5,6,7> <ref shards, e.g. 0,1,2,3> [expected per shard]"""
import sys, glob, os
from collections import defaultdict
B = sys.argv[1]; new = sys.argv[2].split(','); ref = sys.argv[3].split(','); per = int(sys.argv[4]) if len(sys.argv) > 4 else 25
def load(f):
    ch = defaultdict(list); seen = set()
    for l in open(f):
        if l.startswith('ATOM'):
            c, rn, ri = l[21], l[17:20], l[22:27]
            if (c, ri) not in seen: seen.add((c, ri)); ch[c].append(rn)
            if l[12:16].strip() == 'CA': ch[c + '_xyz'].append(tuple(round(float(l[30 + 8 * i:38 + 8 * i]), 1) for i in range(3)))
    return ch
def key(f):
    ch = load(f); return ''.join(ch['B']), tuple(ch['B_xyz'])
refkeys = {key(f): f for s in ref for f in glob.glob(f'{B}/shard{s}/complexes/binder_*.pdb')}
refseq = {k[0] for k in refkeys}
bad = 0; n = 0; seqs = set(); xyz = set()
for s in new:
    fs = sorted(glob.glob(f'{B}/shard{s}/complexes/binder_*.pdb'))
    if len(fs) != per: print(f'shard{s}: {len(fs)} complexes, expected {per}'); bad += 1
    for f in fs:
        n += 1; ch = load(f); three = ch['A']
        aa = {'A', 'B'} == {c for c in ch if '_' not in c}
        ok = aa and len(three) == 63 and three[50] == 'ASN' and 60 <= len(ch['B']) <= 100
        k = key(f); dup = k in refkeys or k[1] in {x[1] for x in refkeys} or k in seqs or k[1] in xyz
        seqs.add(k); xyz.add(k[1])
        if not ok or dup or k[0] in refseq: print('PROBLEM', f, 'format_ok', ok, 'dup', dup, 'seq_in_ref', k[0] in refseq); bad += 1
print(f'checked {n} complexes, problems {bad}, distinct binder seqs {len({x[0] for x in seqs})}')
sys.exit(1 if bad else 0)
