# ACL 2027 paper: "Correctly Pronounced, Still Misrecognized"

The submission deadline is January 4, 2027 (ARR, anywhere on earth). This folder has two parts.

## 1. The paper text

- `main.tex` is the main file. It only loads packages and includes the sections.
- `sections/` holds one file per section. The order follows `main.tex`: abstract, introduction,
  related work, setup, the penalty (Stages 8 and 9), cross-splicing (Stage 12), inside the model
  (Stages 10, 11 and 13), discussion, limitations, ethics and appendix.
- `refs.bib` holds the references. Every entry was written from memory, so check each one against
  the published version before submission.
- Text in red marked `[PENDING: ...]` waits for the results still running on CHPC. To list it, run
  `grep -n pending sections/*.tex`. Nothing marked pending may remain at submission.

To build the PDF, first get the ACL style files. Copy `acl.sty` and `acl_natbib.bst` from
https://github.com/acl-org/acl-style-files into this folder. Then run:

```bash
cd paper && latexmk -pdf main.tex
```

Overleaf works too. Upload this folder, add the two style files, and compile.

## 2. Figures and analysis (`analysis/`)

Every figure, table and number in the paper comes from one script. That script reads the result
bundles in `asr-error-signals/results/`.

```bash
python paper/analysis/make_all.py
```

The script writes three kinds of output:

- `figures/*.pdf` holds the figures the paper includes. The `.png` copies are for quick viewing.
- `tables/*.tex` holds the tables the sections `\input`.
- `analysis/numbers.md` lists every number the text quotes, with its interval and the bundle it
  came from. When a new bundle arrives, rerun the script and compare the numbers in the text with
  this file. The top of the file lists the results that have not arrived yet.

`analysis/bundles.py` unpacks the bundles into `analysis/.cache/` the first time they are needed.
When the same report appears in several bundles, the copy in the newest bundle wins.

The script needs numpy, pandas and matplotlib.
