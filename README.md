# Native and AI-Assisted Outlier Detection in a Glass Project Dataset

Code for the article *Native and AI-Assisted Outlier Detection in a Glass Project Dataset*. It studies how to detect and treat outliers in a refractive-index ($n_D$) dataset of 47,954 oxide glasses from SciGlass, in two scenarios:

- **Scenario (i), machine learning only:** suspicious samples are found by a nested cross-validation and removed from the training data (Approach A); Approach B also uses a dedicated k-NN regressor for test samples classified as suspicious.
- **Scenario (ii), specialist-assisted:** the models select the samples with the largest residuals and a glass specialist decides which ones are outliers.

## Repository structure

| Path | Content |
|---|---|
| `code/Experimentos_Tabelas_1a9.ipynb` | **Main notebook.** Runs the experiments and generates the tables and figures of the article |
| `code/tune_catboost.py` | CatBoost hyperparameter search as a separate script, with lower memory use |
| `data/RefractiveIndex_clean.csv` | Pre-processed dataset (atomic fractions and $n_D$) |
| `getting data/Leitura_Dados_Oxidos.ipynb` | Step 1 of the pre-processing: loads SciGlass with GlassPy and filters oxide glasses |
| `getting data/Estudo_RefractiveIndex(nd)_Oxidos.ipynb` | Step 2: selects $n_D$, merges duplicates by the median and saves the dataset |
| `code/Native_ML_VERSAO_FINAL.ipynb`, `code/Exclusive_Machine_Learning_VERSAO_FINAL.ipynb`, `code/Boosting_VERSAO_FINAL - Copia.ipynb` | Earlier notebooks, kept for reference. They are superseded by the main notebook, which lists the corrections made to them in its first cell |

The notebooks are commented in Portuguese.

## How to run

```bash
git clone https://github.com/natanaelbatista99/Native-and-AI-Assisted-Outlier-Detection-in-a-Glass-Project-Dataset.git
cd Native-and-AI-Assisted-Outlier-Detection-in-a-Glass-Project-Dataset
pip install -r requirements.txt
cd code
jupyter notebook Experimentos_Tabelas_1a9.ipynb
```

- Run the notebook from the `code/` folder, because its paths are relative.
- Tables, figures and cached results are written to `results/`, which is not versioned.
- A full run is long, mainly because of the nested cross-validation and the boosting search. `QUICK_MODE = True` in the configuration cell runs a small subsample, for testing only.
- If the CatBoost search runs out of memory, run `python tune_catboost.py` from `code/` and then run the notebook again.
- The random seed is 42.

## Data source

The data come from the [SciGlass](https://github.com/epam/SciGlass) database, available under the Open Database License (ODbL), and were loaded with [GlassPy](https://github.com/drcassar/glasspy) 0.5.3.
