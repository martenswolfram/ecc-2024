# create virtual environment
python -m venv .generate_figures_venv

# activate virtual environment (Windows)
.generate_figures_venv\Scripts\activate

# Install required packages
python -m pip install -r C:\Users\wolframmartens\Code\fpe_adaptive_galerkin\requirements.txt

# Install project modules
python -m pip install -e C:\Users\wolframmartens\Code\fpe_adaptive_galerkin\.
