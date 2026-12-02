# Release validation

Version 0.1.0 · 2026-12-02 · karton101712-star.

| Check | Result and evidence |
|---|---|
| Isolated build | Constructed in a separate directory from an explicit list of research files. English text, relative links, citation metadata, five locally plotted figures, scripts, input inventory and per-file hashes are included. |
| Locked environment | Created a new Python 3.11.15 virtual environment and installed the 58 pinned packages. Pip dependency check passed. No virtual environment, wheel or package cache is included. |
| Source integrity | Checked 50 checkpoint files against the pinned upstream manifest and all 10 other required source inputs against SHA-256. Public support endpoints were separately exercised with empty destinations, including GitHub blob decoding. The original 1.13 GB GEO matrix was previously downloaded from GEO and gzip-validated. It was rehashed for the isolated run. |
| Isolated replay | Copied the package to a different root, staged only required public upstream files there, and used the newly installed environment. Regenerated the profiles from the full GEO counts and recovered all 21 archived inputs and decoded-expression fingerprints. Fifteen published TSV/JSON analysis products were byte-identical, including all main/eager scores, matched lengths, both external comparisons and the official decoder replay. The first-capture table also matched on reprocessing, and the two secondary diagnostic tables were regenerated. |
| Fresh inference | Reran one full MLX Norman AHR + FEV generation at seed 42 using the new environment and recomputed profiles. All 2,695 output token IDs, natural termination, and the complete expression array matched the archived run. The original experiments supply the other 13 Norman generations. This packaging check did not repeat the full generation suite. |
| Attention tests | Two fresh 2.15.0 analytic runs produced identical JSON. The same width-512 signature was independently run with 2.14.0 on this Mac. Width-64 and width-256 controls passed. Random synthetic rows, full-prefill mask substitution and individual-prefix tests are preserved, including controls with little discrepancy. |
| Interpretation and citations | Explicit separation of measured results, candidate task-bit inference, missing author split, measured-population vs single-input metrics, and post hoc checks. No public DOI, named institutional affiliation, independent human sign-off or author endorsement is claimed. |
| Redistribution | Per-file license/provenance class reviewed. Apache-2.0 for original materials and upstream Google adaptation notices, CC0 for the two-column HGNC projection. Upstream model, decoder, tokenizer, GEO data files, full third-party code snapshots and articles are external inputs. [Notices](NOTICE.md) |
| Privacy and safety | Text and decoded structured payloads checked for machine account names, private paths, personal identifiers, credentials, private network addresses and unapproved external destinations. Token archive validated as integer-only arrays with the recorded run lengths. HGNC file decompressed and checked for its two public columns. PNG text metadata and all figures reviewed. No personal manuscript, terminal dumps, input barcodes, private desktop records, access credentials, hidden local metadata, symlinks or Git internals in the release. Scripts only fetch listed upstream sources and perform local analysis. |
| Distribution integrity | Standalone ZIP contains the same allow-listed file bytes as the directory. Archive entries use relative paths, fixed timestamps and normalized permissions. No extended attributes or owner metadata are carried. Run the integrity check below on a clean extraction. |

```sh
python3 scripts/review.py --pristine
```
