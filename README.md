# gaa-evidence

Code, results and study records for empirical tests of the General Adaptive Agency (GAA) framework and its Net Strategic Vitality (NSV) accounting.

The paper and its errata are in [ybaigozin/GAA](https://github.com/ybaigozin/GAA). This repository holds the evidence: every study is recorded with its plan, code, results and verdict, including negative and withdrawn results. Results are not re-run with new settings after the verdict is known.

## Studies

| Folder | Data | Question | Verdict |
| --- | --- | --- | --- |
| [`kfs/`](kfs/) | Kauffman Firm Survey public-use file (real firms, 2004–2011) | Do archival NSV proxies predict firm viability; does weakest-link aggregation beat the average; does FRi add to TRi + TRe | Negative on all three |

More studies will be added as their records are cleaned for publication.

## Conventions

- Branch labels follow TRi / TRe / FRi / FRe (internal and external traction and friction).
- Each study folder states its evidence class: real external data, benchmark, or synthetic.
- Third-party data files are never committed. Each study says where to obtain its data.
- Deviations from a study's plan are listed in its report.

## Licenses

- Code (`*.py` and other source files): MIT, see [`LICENSE`](LICENSE).
- Reports, results files and documentation: CC BY 4.0, see [`LICENSE-docs.md`](LICENSE-docs.md).

The GAA paper itself is not covered by these licenses; see the license in [ybaigozin/GAA](https://github.com/ybaigozin/GAA).
