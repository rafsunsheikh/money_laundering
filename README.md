<a id="readme-top"></a>

[![Contributors][contributors-shield]][contributors-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![License][license-shield]][license-url]

<br />
<div align="center">
  <h1 align="center">Anti Money Laundering Detection</h1>
  <p align="center">
    Machine learning and neural network models that flag money laundering transactions in the IBM synthetic transactions dataset.
    <br /><br />
    <a href="https://rafsunsheikh.github.io/money_laundering/"><strong>Project page »</strong></a>
    &middot;
    <a href="#getting-started"><strong>Get started »</strong></a>
    <br /><br />
    <a href="#methodology">Methodology</a>
    &middot;
    <a href="https://github.com/rafsunsheikh/money_laundering/issues">Report Bug</a>
  </p>
</div>

<details>
  <summary>Table of Contents</summary>
  <ol>
    <li><a href="#about-the-project">About The Project</a>
      <ul>
        <li><a href="#dataset">Dataset</a></li>
        <li><a href="#built-with">Built With</a></li>
      </ul>
    </li>
    <li><a href="#notebooks">Notebooks</a></li>
    <li><a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
      </ul>
    </li>
    <li><a href="#usage">Usage</a></li>
    <li><a href="#methodology">Methodology</a></li>
    <li><a href="#rerun-results-december-2026">Rerun results (December 2026)</a></li>
    <li><a href="#limits">Limits</a></li>
    <li><a href="#credits">Credits</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#contact">Contact</a></li>
  </ol>
</details>

## About The Project

Project page: https://rafsunsheikh.github.io/money_laundering/

Money laundering hides the source of illegal money by moving it through many ordinary looking transactions. This project treats the problem as binary classification: given one bank transaction, predict whether it is laundering (`Is Laundering = 1`) or not (`0`).

The work has two parts:

1. **Data extraction.** The full IBM dataset is too large to work with in memory, so laundering transactions are pulled out of all the dataset files and combined with one medium sized file.
2. **Analysis and modelling.** The combined data is balanced, explored with charts, turned into numeric features, and used to train and compare a range of classifiers, from logistic regression to gradient boosting and deep neural networks.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Dataset

The source is the [IBM Transactions for Anti Money Laundering (AML)][ibm-dataset] dataset on Kaggle. It contains synthetic bank transactions split into six files: `HI-Small`, `HI-Medium`, `HI-Large`, `LI-Small`, `LI-Medium` and `LI-Large`.

The extracted dataset used for modelling is published on Kaggle as [IBM_Anti_Money_Laundering_dataset_Extracted][extracted-dataset].

The data is synthetic. IBM made it with a simulator of people, companies and banks and planted laundering patterns in it, so no row belongs to a real person or a real account (Altman and others, "Realistic Synthetic Financial Transactions for Anti-Money Laundering Models", NeurIPS 2023 Datasets and Benchmarks). The IBM dataset is shared on Kaggle under the Community Data License Agreement, Sharing, version 1.0 (CDLA-Sharing-1.0).

Each transaction has these columns: `Timestamp`, `From Bank`, `Account`, `To Bank`, `Account.1`, `Amount Received`, `Receiving Currency`, `Amount Paid`, `Payment Currency`, `Payment Format` and `Is Laundering`.

| Item | Value |
|------|-------|
| Rows used for modelling | 886,163 |
| Laundering transactions | 386,163 |
| Non laundering transactions (random sample) | 500,000 |
| Currencies | 15, including US Dollar, Euro, Yuan and Bitcoin |
| Payment formats | 7 |
| Features after engineering | 16 |
| Train and test split | 708,930 and 177,233 rows (80/20, stratified) |

All numbers come from the saved outputs in `Anti_money_laundering.ipynb`.

### Built With

* [![Python][python-shield]][python-url]
* [![Jupyter][jupyter-shield]][jupyter-url]
* [![Kaggle][kaggle-shield]][kaggle-url]
* [pandas][pandas-url] and [NumPy][numpy-url] for data handling
* [scikit-learn][sklearn-url] for preprocessing, classical models, grid search and metrics
* [XGBoost][xgboost-url] and [CatBoost][catboost-url] for gradient boosting
* [TensorFlow / Keras][tensorflow-url] for the deep neural network
* [Matplotlib][matplotlib-url] and [seaborn][seaborn-url] for charts

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Notebooks

| Notebook | What it does |
|----------|--------------|
| [`Extract_AML_data.ipynb`](Extract_AML_data.ipynb) | Reads the IBM files in chunks, keeps the laundering transactions, combines them with `LI-Medium_Trans.csv`, shuffles the rows and saves `LI-Medium_and_all_filtered.csv`. Also on Kaggle as [Extract AML Data][extract-notebook]. |
| [`Anti_money_laundering.ipynb`](Anti_money_laundering.ipynb) | Balances the data, explores it, engineers features, then trains and evaluates the models. |

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Getting Started

Both notebooks were built and run on Kaggle, and they read data from Kaggle input paths such as `/kaggle/input/ibm-transactions-for-anti-money-laundering-aml/`. The easiest way to run them is on Kaggle with the datasets attached. To run them locally, download the datasets and change the paths in the notebooks.

### Prerequisites

* Python 3
* A Kaggle account (to run on Kaggle or to download the datasets)
* Enough memory for about 886,000 rows. Reading the large IBM files needs more memory, which is why the extraction notebook reads them in chunks.

### Installation

1. Clone the repository
   ```sh
   git clone https://github.com/rafsunsheikh/money_laundering.git
   cd money_laundering
   ```
2. Install the Python packages the notebooks import
   ```sh
   pip install pandas numpy scikit-learn xgboost catboost tensorflow imbalanced-learn torch matplotlib seaborn scikit-plot
   ```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Usage

1. **Extract the data (optional).** Attach the [IBM AML dataset][ibm-dataset] and run `Extract_AML_data.ipynb`. It saves `LI-Medium_and_all_filtered.csv`. You can skip this step and use the [already extracted dataset][extracted-dataset].
2. **Train and compare the models.** Attach the extracted dataset and run `Anti_money_laundering.ipynb` from top to bottom. It reads `/kaggle/input/ibm-anti-money-laundering-dataset-extracted/LI-Medium_and_all_filtered.csv`.

Training runs on the full training set, and some models (for example the 2,000 tree XGBoost model and 10 fold cross validation) take a long time.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Methodology

### 1. Data extraction

* Each of `HI-Large`, `LI-Large`, `HI-Small`, `LI-Small` and `HI-Medium` is read in chunks of 10,000 rows, and only rows with `Is Laundering = 1` are kept.
* These laundering rows are added to the whole of `LI-Medium_Trans.csv`.
* The combined data is shuffled and saved as `LI-Medium_and_all_filtered.csv`.

### 2. Balancing the data

Laundering transactions are rare, which would bias the models. The notebook keeps every laundering transaction (386,163) and adds a random sample of 500,000 non laundering transactions (`random_state=42`), then shuffles the result.

### 3. Exploratory analysis

* Checks for null values (none found).
* Compares amount paid with amount received, and payment currency with receiving currency, to find cross currency transactions (7,508 rows).
* Plots how often each payment currency and payment format is used, for all transactions and for laundering ones.
* Counts transactions per sending and receiving bank.
* Looks at laundering transactions by day of the month and hour of the day.
* Finds outliers in `Amount Received` using the mean plus or minus three standard deviations: 177 outliers, 147 of them laundering. The outliers are kept because unusual amounts may be a sign of laundering.

### 4. Feature engineering

* `Timestamp` becomes two numeric features, `Hour` and `Minutes`, and is then dropped.
* A new `Different Account` flag is 1 when money goes to a different account and 0 when it goes back to the same account. The raw `Account` and `Account.1` columns are then dropped.
* `Payment Currency` and `Receiving Currency` use frequency encoding (each currency is replaced by how often it appears).
* `Payment Format` uses one hot encoding (7 values).
* All features are standardised with `StandardScaler`.
* The data is split 80/20 into training and test sets, stratified by the label (`random_state=42`).

### 5. Models

| Group | Models |
|-------|--------|
| Linear | Logistic regression, default and tuned with `GridSearchCV` over `penalty` and `C` |
| Tree | Decision tree, default and tuned with `GridSearchCV` over `criterion` and `max_depth` |
| Ensembles | Random forest, extra trees and XGBoost in `RobustScaler` pipelines; XGBoost with its native `DMatrix` API |
| Boosting with cross validation | AdaBoost (random forest base, 200 estimators), CatBoost (1,000 iterations, learning rate 0.1) and XGBoost (2,000 estimators), each with 10 fold cross validation |
| Neural networks | scikit-learn `MLPClassifier` with hidden layers (32, 64, 32, 16, 8, 4); Keras dense network (64, 64, 64, 32, 16, 8, 4 units with 0.2 dropout, sigmoid output, Adam at 0.001, 40 epochs, batch size 64) |

A multinomial naive Bayes model is also written but is commented out in the notebook.

### 6. Evaluation

Models are compared on accuracy, precision, recall and F1 score for both the training and the test set, plus confusion matrices. The neural networks are also checked with ROC curves, ROC AUC and precision recall curves. The boosting models save their scores to `model_results.csv` and their cross validation scores to `cross_validation.csv`.

The copy of `Anti_money_laundering.ipynb` in this repository was saved before its model cells ran. It keeps the charts from the exploration, but it holds no model scores. The next section fills that gap with a rerun.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Rerun results (December 2026)

The folder [`reproduce/`](reproduce) repeats the notebook's data steps and model settings as plain Python scripts, so the scores can be checked on one machine:

* `aml_pipeline.py` balances the data, builds the same 16 features, fits the scaler and makes the same stratified 80/20 split.
* `rerun_models.py` trains each model once and scores it on the test split. It writes `reproduce/results/<mode>.json`.
* `export_tree.py` retrains the tuned decision tree and writes `docs/model/tree.js`, which the project page runs in the browser.
* `test_aml_pipeline.py` checks the data steps (`pytest reproduce`).

To run it, install the packages in `reproduce/requirements.txt`, download `LI-Medium_and_all_filtered.csv` from the [extracted dataset][extracted-dataset], then:

```sh
python reproduce/rerun_models.py extracted PATH/LI-Medium_and_all_filtered.csv
```

Run on an Apple silicon Mac (macOS) with Python 3.12, scikit-learn 1.10.0, XGBoost 3.4.1 and CatBoost 1.2.10. Test set of 177,233 transfers, laundering as the positive class:

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|-------|---------:|----------:|-------:|---:|--------:|
| CatBoost (1,000 iterations) | 0.905 | 0.847 | 0.953 | 0.897 | 0.971 |
| XGBoost (RobustScaler pipeline) | 0.904 | 0.847 | 0.951 | 0.896 | 0.971 |
| XGBoost (2,000 trees) | 0.901 | 0.863 | 0.919 | 0.890 | 0.969 |
| Random forest (RobustScaler pipeline) | 0.899 | 0.858 | 0.922 | 0.889 | 0.968 |
| Decision tree (tuned, gini, depth 8) | 0.889 | 0.814 | 0.966 | 0.883 | 0.947 |
| Extra trees (RobustScaler pipeline) | 0.889 | 0.859 | 0.890 | 0.874 | 0.962 |
| Decision tree (default) | 0.872 | 0.855 | 0.851 | 0.853 | 0.870 |
| MLP (scikit-learn) | 0.874 | 0.870 | 0.835 | 0.852 | 0.939 |
| Logistic regression (default) | 0.871 | 0.863 | 0.836 | 0.849 | 0.901 |
| Logistic regression (tuned, C=0.001, l2) | 0.871 | 0.863 | 0.836 | 0.849 | 0.901 |

Not repeated: the 10 fold cross validation, the Keras network and the GridSearchCV searches (the tuned settings in the notebook were used directly). AdaBoost was only rerun in the smaller same file check below (accuracy 0.872); on the full training set it would take hours on a laptop.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Limits

Read the scores with care. These points were found while rerunning the work:

* **Normal and laundering rows come from different files.** Every normal row comes from `LI-Medium` and is dated September 2022. Most laundering rows (227,761 of 386,163) come from the other five files and are dated between August 2022 and January 2023. The date is dropped before training, so the models cannot read it directly.
* **A same file check gives similar scores.** Running the same steps inside the `HI-Small` file alone (`python reproduce/rerun_models.py same-file PATH/HI-Small_Trans.csv`, 11,880 rows, 2,376 test rows) gives the XGBoost pipeline an accuracy of 0.884, against 0.904 on the extracted data. ACH is the payment format of about 84% of laundering rows in both. Results are in `reproduce/results/same-file.json`.
* **Real laundering is rare.** In `HI-Small` only 5,177 of 5,078,345 rows (about 1 in 981) are laundering, while the test set here is 44% laundering. At 1 in 981, a model that catches 95% of laundering but also flags 13% of normal rows would be right less than 1% of the times it raises a flag. This is arithmetic on the rerun numbers, not a separate experiment.
* **Bank numbers are used as plain numbers.** `From Bank` and `To Bank` are identifiers, but the models treat them as quantities. The tuned decision tree uses `From Bank` for about 18% of its splits by importance.
* **The scaler is fitted before the split,** so the test rows leak a little into the scaling. This was kept in the rerun so the numbers stay comparable with the notebook.
* The notebook's precision, recall and F1 use `average='weighted'`, while the rerun reports them for the laundering class only.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Credits

* Data: [IBM Transactions for Anti Money Laundering (AML)][ibm-dataset] by Erik Altman and others at IBM, CDLA-Sharing-1.0. Paper: E. Altman and others, "Realistic Synthetic Financial Transactions for Anti-Money Laundering Models", NeurIPS 2023 Datasets and Benchmarks ([arXiv:2306.16424](https://arxiv.org/abs/2306.16424)).
* Project page typeface: [Bricolage Grotesque](https://github.com/ateliertriay/bricolage) by Mathieu Triay, SIL Open Font License 1.1 (`docs/fonts/OFL.txt`).
* Charts on the project page are the notebook's own saved outputs.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Contact

MD Rafsun Sheikh: [@rafsunsheikh](https://github.com/rafsunsheikh)

Project link: [https://github.com/rafsunsheikh/money_laundering](https://github.com/rafsunsheikh/money_laundering)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- MARKDOWN LINKS & IMAGES -->
[contributors-shield]: https://img.shields.io/github/contributors/rafsunsheikh/money_laundering.svg?style=for-the-badge
[contributors-url]: https://github.com/rafsunsheikh/money_laundering/graphs/contributors
[stars-shield]: https://img.shields.io/github/stars/rafsunsheikh/money_laundering.svg?style=for-the-badge
[stars-url]: https://github.com/rafsunsheikh/money_laundering/stargazers
[issues-shield]: https://img.shields.io/github/issues/rafsunsheikh/money_laundering.svg?style=for-the-badge
[issues-url]: https://github.com/rafsunsheikh/money_laundering/issues
[license-shield]: https://img.shields.io/github/license/rafsunsheikh/money_laundering.svg?style=for-the-badge
[license-url]: https://github.com/rafsunsheikh/money_laundering/blob/main/LICENSE
[ibm-dataset]: https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml
[extracted-dataset]: https://www.kaggle.com/datasets/rafsunsheikh/ibm-anti-money-laundering-dataset-extracted
[extract-notebook]: https://www.kaggle.com/code/rafsunsheikh/extract-aml-data
[python-shield]: https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white
[python-url]: https://www.python.org/
[jupyter-shield]: https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white
[jupyter-url]: https://jupyter.org/
[kaggle-shield]: https://img.shields.io/badge/Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white
[kaggle-url]: https://www.kaggle.com/
[pandas-url]: https://pandas.pydata.org/
[numpy-url]: https://numpy.org/
[sklearn-url]: https://scikit-learn.org/
[xgboost-url]: https://xgboost.readthedocs.io/
[catboost-url]: https://catboost.ai/
[tensorflow-url]: https://www.tensorflow.org/
[matplotlib-url]: https://matplotlib.org/
[seaborn-url]: https://seaborn.pydata.org/
