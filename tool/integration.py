#!/usr/bin/env python3
"""Offline clean-build, read-only, threading, FASTA, and output checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

SRC=Path(__file__).resolve().parent

def run(command, log, env=None):
    start=time.perf_counter()
    with open(log,'w') as f:
        subprocess.run([str(x) for x in command],stdout=f,stderr=subprocess.STDOUT,check=True,env=env)
    return time.perf_counter()-start

def snapshot(directory):
    return {str(p.relative_to(directory)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in directory.rglob('*') if p.is_file()}

def validate(q,d,out,log):
    run([sys.executable,SRC/'validate.py',q,d,out],log)

def main(dev,work):
    dev=Path(dev).resolve();work=Path(work).resolve()
    work.mkdir(parents=True,exist_ok=False)
    fresh=work/'search'
    shutil.copytree(SRC,fresh,ignore=shutil.ignore_patterns('protein-search','__pycache__','*-test'))
    report={}
    report['build_seconds']=run([fresh/'build.sh'],work/'build.log')
    compiler=shlex.split(os.environ.get('CXX','g++'))
    command=compiler+['-O3','-DNDEBUG','-std=c++17','-march=x86-64-v3','-fopenmp','-pthread',
                      '-Wno-ignored-attributes','-static-libstdc++','-static-libgcc','-s',
                      str(fresh/'test.cpp'),'-o',str(fresh/'self-test')]
    run(command,work/'compile-test.log')
    run([fresh/'self-test'],work/'unit.log')
    for p in fresh.rglob('*'):
        p.chmod(0o555 if p.is_dir() else 0o444|(p.stat().st_mode&0o111))
    fresh.chmod(0o555)
    before=snapshot(fresh)
    q,d=dev/'queries.faa',dev/'db.faa'
    for threads in (8,1):
        out=work/f'dev-{threads}.tsv'
        report[f'dev_{threads}_seconds']=run([fresh/'run.sh',q,d,out,threads],work/f'dev-{threads}.log')
        validate(q,d,out,work/f'validate-{threads}.log')
    assert (work/'dev-8.tsv').read_bytes()==(work/'dev-1.tsv').read_bytes(), 'thread-dependent output'
    env=dict(os.environ,PROTEIN_SEARCH_SEEDED='1')
    report['seeded_seconds']=run([fresh/'run.sh',q,d,work/'seeded.tsv',8],work/'seeded.log',env)
    validate(q,d,work/'seeded.tsv',work/'validate-seeded.log')
    sequence='MKWVTFISLLFLFSSAYSRGVFRRDTHKSEIAHRFKDLGEQHFKGLVLIAFSQYLQKCPYRG'
    edge_q=work/'edge-queries.faa';edge_d=work/'edge-db.faa'
    edge_q.write_text('>lower description\r\n'+sequence.lower()+'\r\n>unknown\nX*BZOJU\n>empty\n>lower duplicate\nAAAA\n')
    edge_d.write_text('>target description\n'+sequence+'\n; a FASTA comment\n>ambiguous\nX*BZOJU\n>tiny\nK\n')
    run([fresh/'run.sh',edge_q,edge_d,work/'edge.tsv',8],work/'edge.log')
    validate(edge_q,edge_d,work/'edge.tsv',work/'validate-edge.log')
    weak_q=work/'weak-q.faa';weak_d=work/'weak-d.faa'
    weak_q.write_text('>q\nX\n');weak_d.write_text('>t\nX\n')
    run([fresh/'run.sh',weak_q,weak_d,work/'weak.tsv',8],work/'weak.log')
    validate(weak_q,weak_d,work/'weak.tsv',work/'validate-weak.log')
    with open(work/'missing-input.log','w') as f:
        error=subprocess.run([str(fresh/'run.sh'),str(work/'missing.faa'),str(d),str(work/'missing.tsv'),'8'],stdout=f,stderr=subprocess.STDOUT)
    assert error.returncode!=0, 'missing input should fail clearly'
    assert snapshot(fresh)==before, 'installation changed during read-only runs'
    report['byte_identical_across_thread_counts']=True
    report['read_only_installation_unchanged']=True
    (work/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dev');parser.add_argument('work')
    args=parser.parse_args()
    main(args.dev,args.work)
