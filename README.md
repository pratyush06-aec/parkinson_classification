# Parkinson Classification

This project is a small, script-based binary classification experiment that uses voice-measurement features to estimate whether a subject may have Parkinson's disease. It loads a CSV dataset, converts the `status` field into a binary label, trains a Support Vector Machine (SVM), and reports training and test accuracy.

> **Important:** This repository is a learning and experimentation project, not a clinical diagnostic tool. Its predictions must not be used for medical diagnosis or treatment decisions.

## Repository Overview

| File | Purpose |
|---|---|
| `main.py` | End-to-end data loading, label preparation, train/test splitting, model training, prediction, and accuracy reporting |
| `parkinson.csv` | 1,195-row tabular dataset containing voice measurements and a target status value |
| `requirements.txt` | Pinned Python package dependencies for the environment |
| `.venv/` | Local Windows virtual environment (not application source code) |

No web interface, API, persisted model artifact, test suite, plotting script, or command-line argument parser is currently included.

## Project Structure

```text
parkinson_classification/
|-- main.py
|-- parkinson.csv
|-- requirements.txt
`-- .venv/
```

The virtual environment directory is machine-local and should normally be excluded by a `.gitignore` entry. It is included in this working directory but is not part of the source logic.

## Dataset

The dataset is stored at `parkinson.csv` and contains 24 columns:

- 1 subject/record identifier: `name`
- 22 numeric voice-measurement features
- 1 target column: `status`

### Dataset Statistics

Observed directly from the CSV:

- **Rows:** 1,195
- **Columns:** 24
- **Missing values:** 0
- **Duplicate full rows:** 0
- **Unique `name` values:** 1,142
- **Numeric feature columns:** 22
- **Raw unique `status` values:** 1,002

The value in `status` is continuous in this CSV rather than consistently limited to `0` and `1`. The first sample in the original dataset format can contain `1.0`, while other records contain probabilities or continuous values spread across the `[0, 1]` interval. The script maps every value below `0.5` to `0` and every value of `0.5` or greater to `1`.

After that conversion, the observed class distribution is:

| Binary class | Meaning | Count |
|---|---|---:|
| `0` | Status below threshold (negative class) | 48 |
| `1` | Status at or above threshold (positive class) | 1,147 |

This creates severe class imbalance: approximately 95.98% of records become class `1`. Accuracy alone is therefore a weak and potentially misleading metric. A model can achieve high accuracy while rarely or never recognizing the minority class.

The `name` column is also not a predictive feature. It is a record identifier and is excluded from `x`.

## Feature Reference

The following descriptions explain the biomedical voice measurements represented by the 22 model inputs. They are not manually supplied by `main.py`; pandas infers them from the CSV headers and numeric values.

### Fundamental Frequency

| Column | Description |
|---|---|
| `MDVP:Fo(Hz)` | Average vocal fundamental frequency, in hertz |
| `MDVP:Fhi(Hz)` | Maximum vocal fundamental frequency, in hertz |
| `MDVP:Flo(Hz)` | Minimum vocal fundamental frequency, in hertz |

### Frequency Variation / Jitter

Jitter measurements quantify cycle-to-cycle variation in fundamental frequency.

| Column | Description |
|---|---|
| `MDVP:Jitter(%)` | Jitter expressed as a percentage |
| `MDVP:Jitter(Abs)` | Absolute jitter, in seconds |
| `MDVP:RAP` | Relative average perturbation |
| `MDVP:PPQ` | Five-point period perturbation quotient |
| `Jitter:DDP` | Average absolute difference of consecutive differences; three times RAP in the standard formulation |

### Amplitude Variation / Shimmer

Shimmer measurements quantify cycle-to-cycle variation in voice amplitude.

| Column | Description |
|---|---|
| `MDVP:Shimmer` | Average shimmer magnitude |
| `MDVP:Shimmer(dB)` | Shimmer expressed in decibels |
| `Shimmer:APQ3` | Three-point amplitude perturbation quotient |
| `Shimmer:APQ5` | Five-point amplitude perturbation quotient |
| `MDVP:APQ` | Amplitude perturbation quotient |
| `Shimmer:DDA` | Average absolute difference between consecutive amplitude differences; three times APQ3 in the standard formulation |

### Noise and Harmonicity

| Column | Description |
|---|---|
| `NHR` | Noise-to-harmonics ratio; higher values generally indicate noisier voice signals |
| `HNR` | Harmonics-to-noise ratio; higher values generally indicate more harmonic, cleaner voice signals |

### Nonlinear Dynamic and Complexity Measures

| Column | Description |
|---|---|
| `RPDE` | Recurrence period density entropy; measures signal recurrence and complexity |
| `DFA` | Detrended fluctuation analysis; estimates statistical scaling of the signal |
| `spread1` | Nonlinear fundamental-frequency variation measure |
| `spread2` | Additional nonlinear fundamental-frequency variation measure |
| `D2` | Correlation dimension; approximates nonlinear dynamical complexity |
| `PPE` | Pitch period entropy; quantifies variation in pitch-period stability |

## Target Column

`status` is the label field. The current script performs a manual threshold normalization:

```python
for i in range(len(dataframe)):
    if dataframe.loc[i, "status"] >= 0.5:
        dataframe.loc[i, "status"] = 1
    else:
        dataframe.loc[i, "status"] = 0

y = dataframe["status"]
```

The loop mutates the original DataFrame in place. It is equivalent to:

```python
y = (dataframe["status"] >= 0.5).astype(int)
```

The loop implementation is retained in `main.py`; the more idiomatic expression is only documentation, not an additional code path.

## Implementation Walkthrough

### 1. Imports

`main.py` imports:

- `pandas` for CSV loading and tabular manipulation
- `numpy` for numerical operations
- `matplotlib.pyplot` for plotting support
- `seaborn` for visualization support
- `sklearn.metrics` for accuracy calculation
- `train_test_split` for partitioning records
- `StandardScaler` for optional feature scaling
- `sklearn.svm.SVC` for the Support Vector Machine classifier

`numpy`, `matplotlib.pyplot`, and `seaborn` are imported but are not used during the current execution path. `StandardScaler` is imported but its scaling block is commented out.

### 2. Data Loading

```python
dataframe = pd.read_csv("D:\\parkinson_classification\\parkinson.csv")
```

The path is absolute and Windows-specific. Running the repository on Linux or moving it to another Windows location will require changing this path. It may be preferable to use a path relative to `main.py`, especially for portable projects.

The same process also creates a `DataFrame` indexed by the default row numbers `0` through `n - 1`.

### 3. Feature and Label Selection

```python
x = dataframe.drop(["name", "status"], axis=1)
```

This creates the feature matrix `x` with 22 columns and 1,195 rows. `name` is excluded because it is an identifier, and `status` is excluded because it is the target.

The label `y` is created after the threshold loop:

```python
y = dataframe["status"]
```

### 4. Train/Test Partition

```python
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.1,
    random_state=2
)
```

The configured split is:

- 90% of records for training
- 10% of records for testing
- Fixed random seed `2` for reproducible row selection
- Default `shuffle=True`
- Default stratification disabled

With 1,195 records, the test partition is 120 records and the training partition is 1,075 records. The script does not use a separate validation set.

Because stratification is disabled and the classes are highly imbalanced, one of the tiny minority-class partitions may contain few or no class `0` records. This can make test accuracy unusually high and not representative of real-world performance.

### 5. Feature Scaling

The file contains this optional block:

```python
# scaler = StandardScaler()
# x_scaled = scaler.fit_transform(x_train)
# x_test_scaled = scaler.transform(x_test)
```

It is completely commented out. Consequently:

- No standardization is applied.
- Features remain at their original scales.
- SVM optimization is sensitive to the resulting scale differences.
- The model is trained on raw feature magnitudes.

For an SVM, fitting the scaler on the training set and applying the same transformation to the test set is generally important. The test data must use training-set statistics, not separately refitted statistics.

### 6. SVM Training

```python
model = svm.SVC()
model.fit(x_train, y_train)
```

This uses scikit-learn's `SVC` with default constructor options unless defaults change across package versions. The explicitly documented repository environment is `scikit-learn==1.9.1`, whose default classifier configuration is:

- One-vs-one approach is used internally for binary classification.
- Default kernel: `rbf`
- Default regularization: `C=1.0`
- Default RBF coefficient: `gamma="scale"`
- Default tolerance: `0.001`
- Default shrinking: enabled
- Default probability estimates: disabled
- Random state: only relevant to probability estimation, not this current model

The SVM model exists only in memory after `fit()`. It is not serialized with `pickle`, `joblib`, or scikit-learn persistence helpers.

### 7. Training and Test Evaluation

```python
train_data = model.predict(x_train)
print(metrics.accuracy_score(y_train, train_data))

test_data = model.predict(x_test)
print(metrics.accuracy_score(y_test, test_data))
```

The script prints two decimal values:

1. Training accuracy
2. Test accuracy

Both are computed with `sklearn.metrics.accuracy_score`, which divides the number of correct predictions by the number of evaluated records.

Observed in this repository environment:

| Evaluation | Accuracy |
|---|---:|
| Training | `0.9683720930232558` (96.8372%) |
| Test | `0.9916666666666667` (99.1667%) |

These values came from the existing script and fixed random seed. They should not be interpreted as clinical performance. With only 120 test records and severe class imbalance, the test accuracy is easily inflated by correct predictions of the majority class.

## Running the Project

### Prerequisites

- Python 3
- Windows path configuration matching the repository location
- `pip`

The repository includes a local `.venv` based on a Python 3.13-compatible environment. The pinned dependencies include NumPy 2.5.5, pandas 3.1.1, and scikit-learn 1.9.1.

### Create a Virtual Environment

From a Command Prompt:

```bat
cd /d D:\parkinson_classification
py -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For PowerShell:

```powershell
cd D:\parkinson_classification
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks script execution, activate the environment from Command Prompt or adjust the local execution policy for the user.

### Run

From the repository root:

```bat
python main.py
```

Example output shape:

```text
0.9683720930232558
0.9916666666666667
```

The exact output can vary if dependencies or the data file are changed. The first line is training accuracy; the second is test accuracy.

## Dependency Map

### Direct Application Dependencies

| Package | Pinned version | Current use |
|---|---:|---|
| pandas | 3.1.1 | CSV loading and DataFrame operations |
| numpy | 2.5.5 | Numerical support |
| scikit-learn | 1.9.1 | Train/test split, SVM, metrics, optional scaling |
| matplotlib | 3.11.2 | Imported plotting support |
| seaborn | 0.13.2 | Imported plotting support |

### Supporting Pinned Packages

The remaining entries in `requirements.txt` support direct packages or the scientific Python runtime:

`cloudpickle`, `contourpy`, `cycler`, `fonttools`, `joblib`, `kiwisolver`, `narwhals`, `packaging`, `pillow`, `pyparsing`, `python-dateutil`, `scipy`, `threadpoolctl`, and `tzdata`.

Package versions should be updated carefully together. Scientific Python packages can depend on compatible NumPy, pandas, SciPy, and scikit-learn binaries.

## Reproducibility

Reproducible elements currently include:

- CSV file contents
- A fixed `random_state=2` for `train_test_split`
- A fixed SVM seed-independent configuration for this unsampled model
- Exact package pins in `requirements.txt`

Not currently reproducible in the strongest sense:

- No model export or environment metadata beyond the virtual environment
- No cross-platform path handling
- No recorded package hash set
- No recorded command-line configuration
- No separate test fixtures or golden output

## Known Implementation Characteristics

1. **Hard-coded Windows path:** only works directly at `D:\parkinson_classification`.
2. **Manual row loop:** thresholding the status label with `loc` is functionally correct but slower and less idiomatic than vectorized operations.
3. **No scaling:** the SVM currently receives raw feature magnitudes.
4. **No stratification:** the split does not preserve class proportions.
5. **Severe class imbalance:** class `1` is overwhelmingly dominant after thresholding.
6. **Accuracy-only evaluation:** no precision, recall, F1-score, ROC-AUC, confusion matrix, or class-specific report is generated.
7. **No held-out prediction:** no public function or CLI accepts a new row for prediction.
8. **No model persistence:** training must be repeated on every run.
9. **No input validation:** missing values, extra columns, malformed values, and wrong labels are not checked.
10. **No medical safeguards:** the project does not collect consent, perform validation, or provide clinical interpretation.
11. **Unused imports and commented diagnostics:** plotting, NumPy, seaborn, and several inspection print statements are present but inactive.

## Recommended Next Improvements

For a robust machine-learning implementation, the next iteration should:

1. Replace the hard-coded CSV path with `pathlib.Path(__file__).resolve().parent / "parkinson.csv"`.
2. Use vectorized binary labeling:

   ```python
   y = (dataframe["status"] >= 0.5).astype(int)
   ```

3. Remove `name` from features and verify every remaining feature is numeric.
4. Add `stratify=y` to the train/test split.
5. Build a scikit-learn pipeline containing `StandardScaler` and `SVC`.
6. Tune `C`, `gamma`, and kernel choices with cross-validation on the training set only.
7. Use stratified k-fold cross-validation instead of relying on one random split.
8. Report a confusion matrix and classification metrics for both classes.
9. Inspect class imbalance before interpreting accuracy.
10. Serialize the fitted pipeline with `joblib` if reusable predictions are needed.
11. Add input validation and functions or a CLI for prediction.
12. Add unit tests for thresholding, split sizes, pipeline training, and metric output.
13. Add a `.gitignore` that excludes `.venv/`, caches, model files, editor data, and generated plots.

A sample evaluation-oriented pipeline would look like:

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

model = make_pipeline(
    StandardScaler(),
    SVC(kernel="rbf", C=1.0, gamma="scale")
)
model.fit(x_train, y_train)
```

That pipeline is not part of the current `main.py` behavior unless implemented by the project owner.

## Data and Privacy

The CSV is voice-derived tabular data and may contain identifying record names. It should be handled according to its original data-use and redistribution terms. This repository does not itself specify a dataset license or source provenance.

Do not upload private health or voice data to this script or expose a trained model without authorization and appropriate evaluation.

## License

No license file is currently present in the repository. Until a license is added, standard copyright rules apply and others should not assume unrestricted reuse, modification, or redistribution rights.
