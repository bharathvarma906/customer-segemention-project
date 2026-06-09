# Customer Segmentation Project

This project demonstrates customer segmentation using behavioral and demographic data.
It includes data generation, feature engineering, clustering, and visualizations to identify distinct customer segments.

## Key Features

- Synthetic data generation for customer demographics and purchase behavior
- Clustering using `scikit-learn` (`KMeans`)
- Purchase pattern analysis and customer preference summaries
- Segment visualization with `matplotlib` and `seaborn`

## Project Structure

- `data/generate_customer_data.py` - creates a synthetic customer dataset
- `data/customer_behavior.csv` - generated dataset (optional)
- `src/customer_segmentation.py` - scripted workflow for preprocessing and clustering
- `notebooks/customer_segmentation_analysis.ipynb` - interactive analysis notebook
- `requirements.txt` - Python dependencies

## Setup

1. Create a Python environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies

```powershell
pip install -r requirements.txt
```

3. Generate the dataset

```powershell
python data/generate_customer_data.py
```

4. Run the analysis script or notebook

```powershell
python src/customer_segmentation.py
```

or open the notebook:

```powershell
jupyter notebook notebooks/customer_segmentation_analysis.ipynb
```

## Expected Outcome

- Understand customer groups based on age, recency, frequency, monetary value, and preferences
- Visualize characteristics for each segment
- Use insights to support targeted marketing and product recommendations
