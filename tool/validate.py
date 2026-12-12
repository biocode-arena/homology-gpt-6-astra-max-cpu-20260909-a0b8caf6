#!/usr/bin/env python3
"""Validate output without reading annotations or benchmark truth."""
import argparse
import math
from collections import Counter

def ids(path):
    with open(path) as f:
        return {line[1:].split()[0] for line in f if line.startswith('>')}

def validate(queries, targets, output):
    query_ids, target_ids = ids(queries), ids(targets)
    done, pairs, counts = set(), set(), Counter()
    previous, score = None, math.inf
    with open(output) as f:
        for line_number, line in enumerate(f, 1):
            fields = line.rstrip('\n').split('\t')
            assert len(fields) == 4, (line_number, 'column count')
            q, t, e, b = fields
            e, b = float(e), float(b)
            assert q in query_ids and t in target_ids, (line_number, 'identifier')
            assert math.isfinite(e) and e >= 0 and math.isfinite(b), (line_number, 'number')
            if previous != q:
                assert q not in done, (line_number, 'query blocks')
                done.add(q)
                previous, score, pairs = q, math.inf, set()
            assert t not in pairs and b <= score, (line_number, 'duplicate or order')
            score = b
            pairs.add(t)
            counts[q] += 1
    assert counts and max(counts.values()) <= 4000, 'empty output or hit budget'
    print('Valid:', sum(counts.values()), 'hits;', len(counts), 'queries; max', max(counts.values()))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('queries')
    p.add_argument('targets')
    p.add_argument('output')
    a = p.parse_args()
    validate(a.queries, a.targets, a.output)
