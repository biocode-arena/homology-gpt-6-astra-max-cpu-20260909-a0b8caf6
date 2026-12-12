#!/usr/bin/env bash
set -euo pipefail
umask 022
cd "$(dirname "$0")"
${CXX:-g++} -O3 -DNDEBUG -std=c++17 -march=x86-64-v3 -fopenmp -pthread -Wno-ignored-attributes -static-libstdc++ -static-libgcc -s search.cpp -o protein-search
