#!/usr/bin/env python3
"""Reproduce development-only stress fixtures from an unlabeled FASTA."""
import argparse
import random
from pathlib import Path

def make(source, queries, database, long_database=None):
    records=[]
    key=None
    seq=[]
    count=0
    with open(source) as f, open(queries,'w') as out:
        for line in f:
            if line.startswith('>'):
                if key is not None:records.append((key,''.join(seq)))
                key=line[1:].split()[0]
                seq=[]
                count+=1
            else:seq.append(line.strip())
            if count<=6400:out.write(line)
    if key is not None:records.append((key,''.join(seq)))
    combined=records+[(f'rev{k}_{key}',seq[::-1]) for k in range(19) for key,seq in records]
    random.Random(17249).shuffle(combined)
    with open(database,'w') as out:
        for key,seq in combined:out.write('>'+key+'\n'+seq+'\n')
    if long_database:
        rng=random.Random(561290)
        aa='ARNDCQEGHILKMFPSTWYV'
        weights=[.074,.052,.045,.054,.025,.034,.054,.074,.026,.068,.099,.058,.025,.047,.039,.057,.051,.013,.032,.073]
        with open(long_database,'w') as out:
            for key,seq in combined:
                flank=''.join(rng.choices(aa,weights=weights,k=2*len(seq)))
                n=len(seq)
                out.write('>'+key+'\n'+flank[:n]+seq+flank[n:]+'\n')
    print('Generated',len(combined),'targets from',len(records),'unlabeled input sequences')

def reversals(output):
    thresholds=[25,30,35,40,45,50]
    counts=[0]*len(thresholds)
    queries=[set() for _ in thresholds]
    for line in open(output):
        q,t,e,b=line.split()
        if not t.startswith('rev'):continue
        b=float(b)
        for i,threshold in enumerate(thresholds):
            if b>=threshold:counts[i]+=1;queries[i].add(q)
    for t,n,q in zip(thresholds,counts,queries):
        print('at least',t,'bits:',n,'added-reversal hits in',len(q),'queries')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='mode',required=True)
    m=sub.add_parser('make')
    m.add_argument('source');m.add_argument('queries');m.add_argument('database');m.add_argument('--long-database')
    r=sub.add_parser('reversals');r.add_argument('output')
    a=p.parse_args()
    if a.mode=='make':make(a.source,a.queries,a.database,a.long_database)
    else:reversals(a.output)
