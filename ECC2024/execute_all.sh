# activate venv
./.generate_figures_venv/Scripts/activate

## Sparsity
python ./figures/sparsity/sparsity_plots.py

## Results
# 1D
python ./figures/results/stat_1d.py
python ./figures/results/stat_1d_err.py
python ./figures/results/dyn_1d.py

# 2D
python ./figures/results/stat_2d.py
python ./figures/results/stat_2d_err.py
python ./figures/results/dyn_2d.py
python ./figures/results/comp_time_2d.py


# 4D
python ./figures/results/combo_4d.py
