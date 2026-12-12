#!/usr/bin/env python3
"""Create deterministic artificial evolution tests; contains no benchmark labels."""
import argparse
import bisect
import math
import random
from pathlib import Path

AA='ARNDCQEGHILKMFPSTWYV'
BG=[.074,.052,.045,.054,.025,.034,.054,.074,.026,.068,.099,.058,.025,.047,.039,.057,.051,.013,.032,.073]
rng=random.Random(184391)

def draw(weights):
    value=rng.random()*sum(weights)
    for i,p in enumerate(weights):
        value-=p
        if value<=0:return i
    return len(weights)-1

def write_fasta(path, records):
    with open(path,'w') as f:
        for key,seq in records:
            f.write('>'+key+'\n')
            for i in range(0,len(seq),80):f.write(''.join(AA[x] for x in seq[i:i+80])+'\n')

def make(directory):
    import ast
    source=(Path(__file__).parent/'search.cpp').read_text()
    matrix=source.split('static const int8_t B[20][20]=',1)[1].split(';',1)[0]
    matrix=ast.literal_eval(matrix.replace('{','[').replace('}',']'))
    subst=[]
    for a in range(20):
        w=[BG[b]*math.exp(.3176*matrix[a][b]) if b!=a else 0 for b in range(20)]
        subst.append(w)
    def evolve(seq, rate, rates, indels=True):
        out=[]
        for i,a in enumerate(seq):
            if indels and rng.random()<.008:continue
            if indels and rng.random()<.008:out.extend([draw(BG) for _ in range(rng.randrange(1,5))])
            out.append(draw(subst[a]) if rng.random()<min(.99,rate*rates[i]) else a)
        return out
    queries=[];targets=[]
    for fam in range(60):
        n=rng.randrange(80,390)
        ancestor=[draw(BG) for _ in range(n)]
        rates=[.15 if rng.random()<.25 else 1.3 for _ in range(n)]
        query=evolve(ancestor,.3,rates,False)
        queries.append((f'f{fam:03}_q',query))
        targets.append((f'f{fam:03}_q',query))
        for j in range(24):
            rate=.15+j*.032
            target=evolve(ancestor,rate,rates)
            targets.append((f'f{fam:03}_t{j:02}',target))
            targets.append((f'r{fam:03}_t{j:02}',target[::-1]))
    for i in range(12000):
        n=rng.randrange(50,500)
        if i%12==0:
            favored=[rng.randrange(20) for _ in range(4)]
            w=[.1*p for p in BG]
            for a in favored:w[a]+=.225
        else:w=BG
        targets.append((f'n{i:05}',[draw(w) for _ in range(n)]))
    rng.shuffle(targets)
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    write_fasta(directory/'queries.faa',queries);write_fasta(directory/'db.faa',targets)
    print('Created artificial data:',len(queries),'queries;',len(targets),'targets')

def measure(output):
    from collections import defaultdict
    hits=defaultdict(list)
    for line in open(output):
        q,t,e,b=line.split()
        if q!=t:hits[q].append((t,float(b)))
    auc=[];true=[];false=[]
    for q,h in hits.items():
        tp=0;ended=False
        for t,b in h:
            is_true=t[:4]==q[:4]
            (true if is_true else false).append(b)
            if not ended:
                if is_true:tp+=1
                else:ended=True
        auc.append(tp/24)
    print('Artificial-family AUC1:',sum(auc)/60)
    for th in [25,30,35,40,45,50]:
        nt=sum(x>=th for x in true);nf=sum(x>=th for x in false)
        print('threshold',th,'true',nt,'false',nf,'precision',nt/max(1,nt+nf))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['make','measure']);p.add_argument('path')
    a=p.parse_args()
    (make if a.mode=='make' else measure)(a.path)
