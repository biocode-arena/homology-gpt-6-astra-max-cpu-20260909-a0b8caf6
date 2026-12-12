# Protein search implementation

The submission is an original C++17/OpenMP/AVX2 program. It uses no external
homology search program or alignment library, no downloaded assets, and no GPU.
The only scoring matrix asset is the standard 20-amino-acid BLOSUM62 table,
written into the source. No benchmark truth or annotation file was opened.

## Build and interface

Run `search/build.sh`, then
`search/run.sh queries.faa db.faa out.tsv threads`.
The build needs a C++17 compiler with AVX2 and OpenMP support. It links the C++
and GCC support runtimes statically to avoid the development environment's
compiler/runtime version mismatch. The system C and OpenMP runtimes remain
dynamic. The executable is built from source; no binary is submitted.

The program limits OpenMP to the requested thread count. It reads FASTA paths
and writes only the supplied output path, with diagnostic progress on stderr.
It needs no persistent index, scratch files, network access, Python package,
or writable installation directory. Test utilities use Python's standard
library only and are not used by the search.

## Algorithm

FASTA identifiers are the first whitespace-delimited header token. Both cases
are accepted, comment lines are ignored, and repeated query IDs are consolidated. X and stop symbols are nonmatching residues; U maps to C, O to K,
B to N, Z to Q, and J to L. Empty records are represented by an unknown residue.

Each sequence receives a local composition estimate in a 41-residue window.
For a residue, the excess average BLOSUM score against its neighbors, relative
to the background amino-acid distribution, is rounded and clipped. The sum of
the two aligned residues' excesses, divided by two and rounded down, is
subtracted during alignment. Thus the correction is symmetric and applies to
local biased regions as well as whole proteins. A small triplet sketch is used
only to avoid filling profile-training sets with nearly identical sequences.

For a complete database of at most 6 million residues that fits the initial
chunk, every query-target pair is aligned exhaustively. This is the default
path for the domain-sized all-against-all workload.

Larger databases are streamed in chunks bounded by both residue and sequence
counts. Queries are indexed using three spaced seeds of weight six, with
positions [0,1,2,4,6,8], [0,2,3,5,7,8], and [0,1,4,6,9,11]. The reduced alphabet
is A / KR / N / DE / C / Q / G / H / ILMV / FY / P / ST / W. Keys are packed in
base 13. Seeds require three distinct reduced symbols and avoid strongly biased
positions. Query words include up to four reduced words within three score units of the
best word; profiles use up to ten words within five score units. Each target is scanned against the query
index. Seed hits receive a bidirectional ungapped X-drop extension. Thresholds
are 30 for sequence queries and 32 for profiles. The best passing diagonal is
retained per query-target pair.

A 97-diagonal affine-gap band provides a second filter. A composition-adjusted
band score with an eight-point allowance provides a heuristic prefilter. Saturated band scores always
proceed to full alignment; up to 64 additional candidates preserve weaker
fallback hits. All reported alignment scores come from full, unbanded
Smith-Waterman. Gap cost is 12 for the first residue and 1 per additional
residue (equivalently 11 + gap length).

The SIMD dynamic program places independent targets in vector lanes, sorts
batches by length, and supports arbitrary position-specific query scores.
It first uses 32 lanes of saturating 8-bit arithmetic, recomputes saturated
pairs with 16 lanes of 16-bit arithmetic, and uses a 32-bit scalar fallback
if that also saturates. All modes use the same local-alignment recurrence.

Statistical scoring starts with lambda 0.267 and K 0.041. A positive-root
calculation of E[exp(lambda*S)] under the query score distribution and target
composition can reduce the scale. Targets longer than the query receive a
small length penalty. Promising hits are also aligned in reverse order. An
unusually strong reverse alignment reduces the forward score, providing a
sequence-based control for biased matches and reverse-oriented similarity.
The code never classifies targets from their identifiers.

Confident first-pass hits build profiles. Inclusion requires an approximate
E-value below 1e-4, sufficient query coverage, and diversity from already
included aligned sequences. At most 64 candidate training sequences and 33
aligned representatives are retained. Position-based sequence weights and
BLOSUM-derived pseudocounts produce regularized log-odds scores. Profiles are
calibrated on up to 1,024 reversed sample sequences before a second database
pass. The streaming search reduces seed shapes or raises its ungapped threshold if
its observed rate threatens the applicable resource cap. It may omit or end
the optional profile pass with a reserve for writing output; the complete
sequence pass still covers every target. Small databases receive one further refinement with an inclusion
threshold of 1e-5 and another exhaustive pass. A multiple-profile penalty is
applied, and results keep the best adjusted score across passes.

Results are bounded by a deduplicating heap: at most 4,000 targets per query,
with at most 64 of those hits below 25 bits. Output is sorted by
non-increasing adjusted bitscore, with target ID as the deterministic tie
breaker. E-values are the conservative approximation
`query_length * database_residues * 2**(-adjusted_bitscore)`.
The composition, direction, length, and profile corrections mean these are
ranking statistics, not a claim of exactly calibrated BLAST E-values.

## Validation and development record

`search/test.cpp` compares the SIMD implementations with an independent scalar
recurrence, including reverse orientation, variable lengths, arbitrary
profiles, 8/16-bit saturation, traceback scores, and bounded heap updates.
`search/validate.py` checks identifiers, four-column format, finite numbers,
query blocks, sorting, duplicates, and the 4,000-hit budget without labels.
`search/synthetic.py` generates artificial evolving families, reversals, and
composition-biased noise, with a fixed random seed. `search/stress.py` reproduces
the larger generated fixtures, and `search/integration.py` checks a fresh build
in a read-only installation. Artificial-family results
are not benchmark AUC1 measurements.

Initial development runs used the exact following input paths:

```
/tmp/nbb-25728228/20260909T014245977809_homology_codex_agent/dev/mini/queries.faa
/tmp/nbb-25728228/20260909T014245977809_homology_codex_agent/dev/mini/db.faa
```

Build and test commands, including final validation, are recorded in
`search/commands.log`. Development outputs and generated stress data were
written under `/tmp`; none are required at build or run time.


Observed checks on this 8-thread CPU environment (not hidden benchmark scores):

| Check | Result |
| --- | --- |
| Clean offline build | 7.1 seconds |
| Dev, 200 queries / 15,177 targets, final three-pass path | 2.57 seconds |
| Dev, forced streaming-seed path | 0.57 seconds |
| Dev with 1 versus 8 threads | Byte-identical output |
| Read-only copied installation | All contents unchanged after runs |
| SIMD, scalar, traceback, saturation and heap checks | Passed; 3,880 score comparisons |
| AddressSanitizer and UndefinedBehaviorSanitizer | Passed |
| Runtime-reserve paths | Valid complete sequence pass; both skipped and partial refinement tested |
| 15,177-by-15,177 exhaustive search | 188 seconds; 1,302,499 valid hits; 710 MiB peak RSS |
| 6,400 queries / 303,540 generated long targets, about 168 million residues | 394 seconds; 1,345,245 valid hits; 1,037 MiB peak RSS |

The stress timings establish behavior on generated inputs, not a guarantee of
hidden-data performance. There are no claimed benchmark AUC1 or FDR results.


The optional development settings are `PROTEIN_SEARCH_SEEDED=1` (force the
streamed-seed path), `PROTEIN_SEARCH_SINGLE_PASS=1`,
`PROTEIN_SEARCH_ROUNDS=2` (omit the final small-database refinement),
`PROTEIN_SEARCH_SHAPES=1..4`, `PROTEIN_SEARCH_FILTER` (ungapped threshold),
and `PROTEIN_SEARCH_SECONDS` (override the soft runtime reserve for testing).
None is needed for the benchmark interface.
