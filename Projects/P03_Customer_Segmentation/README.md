# Customer Segmentation Studio

A small, end-to-end customer segmentation application built with Python, scikit-learn, Flask, and a responsive HTML/CSS/JavaScript interface. Upload a CSV, explore its data quality, compare four unsupervised clustering algorithms, inspect segment profiles, and download customer-level assignments.

The interface does not use Streamlit. The application fits a new clustering model to the dataset each time **Run segmentation** is selected; it is an exploratory analysis tool, not a pre-trained system for assigning permanent labels to new customers.

## What it includes

- **Dataset explorer:** CSV upload, preview, column types, missing and unique counts, and summary statistics.
- **Feature selection:** select two or three supported numerical features. The default experiment uses annual income and spending score; age can be included for comparison. `CustomerID` is retained as an identifier and never used as a clustering feature.
- **Four algorithms:** K-Means, hierarchical (agglomerative) clustering, DBSCAN, and Gaussian mixture models.
- **Consistent preprocessing:** selected features are validated and standardized together before clustering. Missing, non-numeric, and infinite feature values are reported rather than silently imputed.
- **Evaluation:** silhouette, Davies–Bouldin, and Calinski–Harabasz scores. DBSCAN noise points are excluded from these scores and reported separately. Scores are unavailable when the remaining labels do not meet the metrics' cluster-count requirements.
- **Results:** responsive scatter plot, cluster sizes, average profiles, human-readable descriptors based on this dataset's income/spending averages, and a downloadable CSV with `Cluster` and `Segment` columns.
- **Exploration script:** a VS Code cell-based EDA workflow in `notebooks/customer_segmentation.py`.

## Project layout

```text
P03_Customer_Segmentation/
├── data/
│   ├── raw/
│   │   └── Mall_Customers.csv
│   └── processed/
├── models/
├── notebooks/
│   └── customer_segmentation.py
├── src/
│   ├── clustering.py
│   ├── evaluation.py
│   ├── preprocessing.py
│   ├── service.py
│   └── visualization.py
├── tests/
│   └── test_segmentation.py
├── web/
│   ├── static/
│   │   ├── css/styles.css
│   │   └── js/app.js
│   └── templates/index.html
├── app.py
├── requirements.txt
└── README.md
```

## Run locally

From this project directory in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). The bundled Mall Customers dataset is analyzed on first load. Upload a CSV or restore the bundled data with **Use bundled sample**.

The app accepts CSV uploads up to 16 MB and 5,000 rows. Uploaded content is processed in memory and is not written to disk. The app binds to localhost by default; configure a production WSGI server and appropriate hosting/security controls before exposing it publicly.

## Input data

The default features use the exact column names `Annual Income (k$)` and `Spending Score (1-100)`. The optional feature is `Age`. A CSV must contain at least two of these columns, depending on the selected features, and at least three customer rows. `CustomerID` and `Gender` are optional; any additional source columns are preserved in the results. Input columns named `Cluster` or `Segment` are reserved for generated output.

Rows with missing or non-numeric values in selected features are rejected with an actionable message. Correct those values or remove affected rows before uploading. The application does not silently drop customers or impute values.

### Bundled dataset limitations

The sample is the Mall Customer Segmentation dataset (200 rows). Its spending score is assigned by the mall; it does not contain transaction histories, purchase frequency, or recency. Results are useful for learning and demonstration, not for claiming production-ready customer lifetime value, loyalty, or churn predictions. Cluster descriptions are relative to the uploaded dataset and should be validated with business context.

## Choose an algorithm

| Algorithm | Main settings | Notes |
|---|---|---|
| K-Means | Number of clusters | Deterministic initialization (`random_state=42`); uses 10 initializations. |
| Hierarchical | Number of clusters, linkage | Supports Ward, complete, average, and single linkage. |
| DBSCAN | Epsilon, minimum samples | Does not require a cluster count; `-1` denotes noise/unassigned customers. |
| Gaussian mixture | Components, covariance type | Uses a fixed random seed; this interface presents the highest-probability component as the assigned cluster. |

Use the evaluation metrics together with cluster sizes, feature profiles, and the scatter plot. Internal metrics alone do not show whether a segmentation is useful to a business. In particular, DBSCAN's metric scores cover only non-noise points, so review the reported noise count as well.

## Explore phase 1 and 2

Run the exploratory workflow from the project directory:

```powershell
python notebooks\customer_segmentation.py
```

The `# %%` sections can also be run individually in VS Code. The script checks data quality, displays summary statistics, plots feature distributions and income against spending, and demonstrates feature selection and scaling.

## Tests

```powershell
python -m unittest discover -s tests -v
```

The tests cover all four algorithm paths, preprocessing validation, DBSCAN noise-aware metrics, and the sample/upload web endpoints.

## API

- `GET /` — web application.
- `GET /api/sample` — preview and summary for the bundled sample.
- `POST /api/analyze` — multipart CSV and analysis settings; without a file, uses the bundled sample. Submit selected features as repeated `features` fields and the algorithm's settings as form fields.

## Suggested next steps

1. Compare two-feature and three-feature results and document the trade-offs.
2. Try a transaction-level retail dataset and derive Recency, Frequency, and Monetary features.
3. Validate segment stability and business usefulness before making campaign decisions.
4. Deploy behind a production WSGI server only after adding deployment-specific controls and review.
