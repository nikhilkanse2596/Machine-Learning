# Cricket Player Clustering using K-Means

An unsupervised machine learning project that segments international ODI cricketers into distinct performance tiers using **K-Means Clustering** based on career batting statistics.

## Project Overview

This notebook analyzes career batting data for **79 international cricketers** (`Cricket.csv`). After feature engineering and standardization, it determines the optimal number of clusters using the **Elbow Method** and **Silhouette Score**, then groups players into **4 clusters** and visualizes the results in both 2D and interactive 3D plots.

## Dataset

The dataset contains **79 rows** and **13 original features** (no missing values or duplicates):

| Column | Description |
| :--- | :--- |
| `Player` | Name and team/region of the cricketer |
| `Span` | Career period (e.g., `1989-2012`) |
| `Mat` | Total matches played |
| `Inns` | Total innings batted |
| `NO` | Number of times not out |
| `Runs` | Total career runs scored |
| `HS` | Highest score in a single innings |
| `Ave` | Career batting average |
| `BF` | Total balls faced |
| `SR` | Career strike rate (runs per 100 balls) |
| `100` | Number of centuries scored |
| `50` | Number of half-centuries scored |
| `0` | Number of ducks (0 runs) |

## Workflow

1. **Data Cleaning & Feature Engineering**
   - Split `Span` into `start` and `end` years to compute career experience (`Exp = end - start`), then dropped `Span`, `start`, and `end`.
   - Removed the not-out asterisk (`*`) from `HS` and converted it to an integer.
   - Verified zero null values and zero duplicate records.
   - Checked feature distributions and outliers using Matplotlib boxplots.
2. **Feature Scaling**
   - Dropped `Player` for modeling and standardized all 12 numerical features using `StandardScaler` ($Z = \frac{x - \mu}{\sigma}$).
3. **Finding Optimal Clusters ($k$)**
   - Evaluated $k \in [2, 7]$ using **WCSS (Elbow Method)** and **Silhouette Score**.
4. **Final Model & Visualization**
   - Trained `KMeans(n_clusters=4, max_iter=150, random_state=32)`.
   - Visualized clusters with a **2D Seaborn scatter plot** (`Runs` vs. `Ave`) and an **interactive 3D Plotly scatter plot** (`Runs`, `Ave`, and `SR` with player hover labels).

## Cluster Summary ($k = 4$)

| Cluster ID | Players | Profile | Notable Examples |
| :--- | :--- | :--- | :--- |
| **Cluster 2** | 9 | All-time legends with the highest career runs, matches, and longevity | SR Tendulkar, KC Sangakkara, RT Ponting, ST Jayasuriya, JH Kallis |
| **Cluster 1** | 26 | Veteran high-volume batters and established match-winners | BC Lara, MS Dhoni, AC Gilchrist, CH Gayle, Yuvraj Singh |
| **Cluster 3** | 10 | High-impact, explosive batters with standout averages, strike rates, or peak scores | AB de Villiers, V Kohli, V Sehwag, HM Amla, IVA Richards, RG Sharma |
| **Cluster 0** | 34 | Solid international batters with moderate career volume | MG Bevan, LRPL Taylor, MEK Hussey, G Gambhir, A Symonds |

## Tech Stack

- **Python 3**
- **Data Manipulation:** `numpy`, `pandas`
- **Machine Learning:** `scikit-learn` (`StandardScaler`, `KMeans`, `silhouette_score`)
- **Visualization:** `matplotlib`, `seaborn`, `plotly`
- **Environment:** Google Colab

## Getting Started

1. Clone the repository:
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
   cd <your-repo-name>
