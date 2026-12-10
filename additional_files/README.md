# Additional files: build script

`af3.py` rebuilds the tables and Figure S3.1 of Additional file 3 (ground-truth simulation) from aggregate outputs in `rev_results_v8/`:

- `sim/sim_raw.csv` and `sim/summary_rev40.txt`, written by `rev_40_simulation.py` (synthetic data only);
- `summary_rev20.txt` and `floors_by_feature_count.csv`, written by `rev_20_framework.py`.

It recomputes every likelihood and probability from `sim_raw.csv` with the read-out functions of `rev_40_simulation.py` and stops if any value differs from `summary_rev40.txt`. From the repository root:

```bash
conda run -n extub python additional_files/af3.py Additional_file_3.docx
```

`af_builder.py` holds the document helpers. The script requires python-docx (`pip install python-docx`). To read another results folder, set `AF_RESULTS`.
