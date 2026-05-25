# Bank Fraud Detection – Data Analysis & Visualization

This repository contains a small Python project that demonstrates a complete data‑analysis pipeline for a **bank fraud detection** dataset. It showcases:

- **Data preprocessing** (scaling, one‑hot encoding)
- **Synthetic fraud label creation** (top 5 % of transaction amounts are marked as fraud)
- **Linear regression** to predict transaction amount
- **Decision‑tree classifier** for fraud detection (ROC‑AUC plot)
- **K‑Means clustering** with PCA visualisation
- **Additional visualisations**:
  - Bar chart of class distribution (`class_distribution.png`)
  - Correlation heat‑map of numeric features (`correlation_heatmap.png`)

All generated plots are saved under the `outputs/` folder.

## Project structure
```
data_analysis_and_visualization/
├── analysis.py          # main script
├── requirements.txt     # Python dependencies
├── .gitignore           # ignores data, outputs, virtual‑env files
├── data/                # (empty – placeholder, keep with .gitkeep)
│   └── .gitkeep
├── outputs/            # generated plots (ignored by Git)
└── README.md           # you are reading it now
```

## Quick start
```powershell
# 1️⃣ Install dependencies (if not already installed)
python -m pip install -r requirements.txt

# 2️⃣ Ensure the CSV file is placed in the expected location:
#    data_analysis_and_visualization/data/bank_fraud.csv
#    (You can copy your original file there.)

# 3️⃣ Run the analysis
python analysis.py

# 4️⃣ Open the generated images
explorer "outputs"
```

## Preparing the repository for GitHub
1. Initialise a local Git repo:
   ```bash
   git init
   git add .
   git commit -m "Initial commit – data‑analysis pipeline"
   ```
2. Add a remote (replace `<YOUR_REPO_URL>` with the URL you created on GitHub):
   ```bash
   git remote add origin <YOUR_REPO_URL>
   git branch -M main   # rename default branch to main (optional)
   git push -u origin main
   ```

Feel free to fork, modify, or extend the analysis (e.g., add more models, use a real fraud label, or build a web dashboard). Happy coding!
