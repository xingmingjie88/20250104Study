# Enhanced soil moisture estimation using UAV hyperspectral data and dielectric models

[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.agwat.2026.110851-blue)](https://doi.org/10.1016/j.agwat.2026.110851)

This repository accompanies the published study on estimating volumetric soil moisture content (SMC) in red-soil farmland by combining unmanned aerial vehicle (UAV) hyperspectral reflectance with soil dielectric constant (SDC) information. The field experiment was conducted on January 4, 2025, at Yunnan Agricultural University, Kunming, China.

## Published article

Xing, M., Wang, E., Liu, Y., Li, C., Zhao, L., Zhu, X., Xu, W., & Xu, X. (2026). Enhanced soil moisture estimation: A hybrid framework integrating UAV hyperspectral data and dielectric models. *Agricultural Water Management*, 337, 110851. https://doi.org/10.1016/j.agwat.2026.110851

## Study overview

The study combines UAV hyperspectral observations (approximately 400–1000 nm) and field measurements of SMC and SDC from 125 sampling locations. It compares empirical dielectric relationships, spectral-index baselines, hyperspectral machine learning, models using measured SDC as an input, and models that constrain hyperspectral predictions using a locally calibrated dielectric relationship. The published evaluation uses five spatial blocks, with predictor selection and hyperparameter tuning restricted to the training observations in each outer fold.

The paper also examines sensitivity to spectral masking and dielectric boundary width, model interpretation, and field-scale mapping. See the published article for the final methods and results.

## Repository contents

The files currently available in this repository document earlier stages of the study workflow. They can be used to examine the tabular data, spectral preprocessing, dielectric calibration and exploratory machine-learning experiments.

| File | Description |
| --- | --- |
| `2.xlsx` | Point-level field measurements and extracted reflectance. Worksheet `2.1` contains 125 observations, including the point identifier, SMC, SDC and bands B6–B219. |
| `2_SG平滑.xlsx` | Preprocessed point-level spectral data and associated measurements. |
| `0SG平滑.py` | Savitzky–Golay smoothing (11-band window, third-order polynomial). |
| `1皮尔逊+Lasso.py` | Exploratory Pearson correlation and LASSO feature selection for SMC. |
| `1皮尔逊+Lasso_SDC.py` | Exploratory spectral feature selection for SDC. |
| `GRADM.xlsx` | Field measurements and estimates from Topp, modified Topp and Herkelrath dielectric models. |
| `fit.py`, `fit2.py` | Cubic SDC–SMC calibration and linear regression on the square root of SDC, respectively. |
| `评价.py` | Calculates R², RMSE and RPD for the dielectric-model estimates. |
| `RF_SVR_LightGBM.py` | Earlier RF, SVR and LightGBM experiments using spectral features and measured SDC. |
| `RF_SVR_lightGBM.py` | Earlier spectral models with SDC-derived prediction boundaries. |
| `反演图.py`, `反演.py` | Earlier image-based prediction and dielectric-constrained mapping scripts. |
| `Metrics.xlsx`, `SMC_models_with_gridsearch.xlsx`, `模型对比.xlsx` | Exploratory model results and performance comparisons. |
| `Data and code.zip` | Earlier structured archive containing data and scripts for dielectric, hyperspectral, data-driven and hybrid models. |

## Environment and getting started

Python 3.11 is recommended. To install the required libraries:

```bash
python -m pip install numpy pandas scipy scikit-learn openpyxl lightgbm rasterio
```

CuPy is optional for GPU acceleration in `评价.py`; NumPy is used when CuPy is unavailable.

Clone the repository in a case-sensitive filesystem (e.g., Linux or WSL), because two existing Python filenames differ only in capitalization:

```bash
git clone https://github.com/xingmingjie88/20250104Study.git
cd 20250104Study
```

Alternatively, extract the structured ZIP archive. Some archived scripts contain machine-specific paths that must be configured before use.

### Quick check: data preprocessing and dielectric calibration

Run the following commands from the repository directory. Use a working copy to preserve the supplied result workbooks.

```bash
python "0SG平滑.py"
python fit.py
python fit2.py
python "评价.py"
```

- The smoothing script reads worksheet `2.1` in `2.xlsx` and writes `2_SG平滑1.xlsx`.
- The calibration scripts read `GRADM.xlsx` and print the fitted coefficients.
- The evaluation script uses existing dielectric estimates in `GRADM.xlsx` to generate `Metrics.xlsx`.

The archived feature-selection scripts read `2_SG平滑.xlsx`:

```bash
python "1皮尔逊+Lasso.py"
python "1皮尔逊+Lasso_SDC.py"
```

Both scripts can write `feature_selection_results.xlsx`. Run them separately or rename the first result before running the second to preserve both outputs. If using the newly smoothed data, explicitly configure the downstream input filename.

The earlier machine-learning scripts use fixed sets of predictors and shuffled cross-validation. The mapping scripts require a compatible hyperspectral raster and updated input/output paths. The original hyperspectral mosaic is not included in the current archive.

## Citation

If you use the data or methods from this work, please cite the published article:

```bibtex
@article{xing2026enhanced,
  author  = {Xing, Mingjie and Wang, Er and Liu, Yun and Li, Cheng
             and Zhao, Lin and Zhu, Xiang and Xu, Weiheng and Xu, Xingqian},
  title   = {Enhanced soil moisture estimation: A hybrid framework
             integrating UAV hyperspectral data and dielectric models},
  journal = {Agricultural Water Management},
  year    = {2026},
  volume  = {337},
  pages   = {110851},
  doi     = {10.1016/j.agwat.2026.110851},
  url     = {https://doi.org/10.1016/j.agwat.2026.110851}
}
```

## Code availability and contact

**The latest code corresponding to the final published version of the article has not yet been synchronized to this repository.** The current archive contains earlier implementations and should not be considered a complete reproduction package for the final published results. If you require the latest code or additional materials, please contact the authors using the contact information provided in the [published article](https://doi.org/10.1016/j.agwat.2026.110851).
