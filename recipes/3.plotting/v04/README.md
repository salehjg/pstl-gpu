# Plotting recipe v04

```bash
python3 plot_recipes.py --in <RESULTS_DIR> --out .
./generate_plots.sh merged_data.csv
```

Figures land in `./plots-out`. Add `LATEX=1` to the second command to also compile
the `.tex` files to cropped PDFs.
