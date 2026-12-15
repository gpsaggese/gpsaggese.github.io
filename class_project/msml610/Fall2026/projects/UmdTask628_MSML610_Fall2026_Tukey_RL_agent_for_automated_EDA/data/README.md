# Real Data

- Data for the Milestone 4 real-data evaluation, loaded through
  `tukey_real_data.py`, which checks the SHA-256 of every file before use
- Why these files are in the repository: they are four small text files (two
  tables of 44 KB and 47 KB, two edge lists of under 1 KB), the three from
  the Zenodo record are published under CC BY 4.0, the tests and the API
  notebook read them, and no policy is trained on them: the policies train on
  simulated graphs only, one Sachs table chooses among trained policies
  without labels, and the other is evaluated once

## Sachs Et Al. (2005) Flow Cytometry

- Source: Zenodo record 10.5281/zenodo.7681811, "Sachs: Protein and Phospholipids
  Expressions", license CC BY 4.0; archive `sachs.zip`, MD5
  `d50ccd7f88bb3705bcf6eda3978bcc41` (matches the record), SHA-256
  `42d3c5eef7804ce065dec7e16edebb606e0e5b4ae6298310e55e1ca053b959b2`
- Original study: K. Sachs, O. Perez, D. Pe'er, D. A. Lauffenburger and G. P. Nolan,
  "Causal protein-signaling networks derived from multiparameter single-cell data",
  Science 308(5721):523-529, 2005

| File | Content | Used for |
|---|---|---|
| `sachs/cd3cd28.csv` | 853 cells, CD3 and CD28 stimulation | Final evaluation |
| `sachs/cd3cd28_icam2.csv` | 902 cells, ICAM-2 added | Label-free calibration only |
| `sachs/zenodo_ground_truth.csv` | The record's `GroundTruth.csv`, 20 edges | Final evaluation only |
| `sachs/bnlearn_arcs.csv` | The 17 arcs of bnlearn's `sachs` network | Final evaluation only |

- SHA-256 of each committed file, checked by `tukey_real_data.py` before every
  load (a file changed by one byte is refused):
  - `sachs/cd3cd28.csv`: `07087f7020995980f998b6683a85bb974b6e129cd4ce3a8cd55633ab79b814d0`
  - `sachs/cd3cd28_icam2.csv`: `66f2c413ebd3414c5cbea2d3e6206dec8dace0503f6b48b0f31935e740734f80`
  - `sachs/zenodo_ground_truth.csv`: `67b05a985ce34957a9e7b482487600252585196059d446212819e28f2cc3f9cb`
  - `sachs/bnlearn_arcs.csv`: `157447d734e40a908f496c059d1216eacb3d626743757374b4afab45c848dd8a`
- The three files from the archive are copied unchanged (`Data Files/cd3cd28.csv`,
  `Data Files/cd3cd28_icam2.csv`, `GroundTruth.csv`)
- `bnlearn_arcs.csv` lists the parent sets of `sachs.bif` from the bnlearn
  repository (https://www.bnlearn.com/bnrepository/sachs/, file `sachs.bif.gz`,
  SHA-256 `ed1830fbde101ed50cce3c7a3c8cbf1d2f5225531cf35ff09fb3cec0af101bce`)
- The two references disagree:
  - Only in the Zenodo file: PIP2 -> PKC, Plcg -> PKC, PIP3 -> Akt, PIP3 -> Plcg and
    the 2-cycle PIP3 <-> PKA (so it is not a DAG)
  - Only in bnlearn: PKC -> PKA, Erk -> Akt, Plcg -> PIP3
- Neither is a verified ground truth:
  - bnlearn's network is Sachs et al.'s reconstruction from these data; according to
    Mooij and Heskes (2013) it missed 3 of the 18 relations of the literature
    consensus network, found 2 unexpected ones and reversed 1
  - The record does not document where its `GroundTruth.csv` comes from
  - Mooij, Magliacane and Claassen (2020) show data that contradict the consensus
    network (the MEK inhibitor U0126 raises Raf more than tenfold) and decline to use
    it as ground truth
  - Results are therefore reported as agreement with each reference
- The condition descriptions in the record's `sachs_description.Rmd` are wrong for
  several files (e.g., U0126 is listed as "PKC activation"; it inhibits MEK); the
  meanings follow Mooij, Magliacane and Claassen (2020), Table 3
- Preprocessing, fixed in advance: the natural log (Mooij et al. 2020, footnote 31)
  after a floor at the detector limit 1; the files are already censored there (their
  minimum is exactly 1; 0.42% of the entries of `cd3cd28.csv` sit at the limit, as
  Mooij and Heskes 2013 describe); rows are split by a seeded permutation and
  standardized with training statistics

## Diabetes (Efron Et Al. 2004)

- Bundled with scikit-learn (`sklearn.datasets.load_diabetes(scaled=False)`, BSD-3);
  nothing is stored here
- 442 patients; age, sex, body mass index, blood pressure and six blood serum
  measurements (`s1` to `s6`), and the disease progression one year later (`y`)
- There is no reference graph; the evaluation reports label-free metrics and the
  edges that domain knowledge rules out (`diabetes_violations()`): into age or sex,
  out of `y`, and from `s4` (total cholesterol / HDL, computed from `s1` and `s3`)
  into `s1` or `s3`

## References

- B. Efron, T. Hastie, I. Johnstone and R. Tibshirani, "Least angle regression",
  Annals of Statistics 32(2):407-499, 2004
- J. M. Mooij and T. Heskes, "Cyclic causal discovery from continuous equilibrium
  data", UAI 2013
- J. M. Mooij, S. Magliacane and T. Claassen, "Joint causal inference from multiple
  contexts", JMLR 21(99):1-108, 2020
- K. Sachs et al., Science 308(5721):523-529, 2005 (above)
- M. Scutari, "Learning Bayesian networks with the bnlearn R package", Journal of
  Statistical Software 35(3):1-22, 2010
