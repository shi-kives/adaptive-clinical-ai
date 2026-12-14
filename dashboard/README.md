# Adaptive Clinical AI results dashboard

## Run locally

From the repository root:

```powershell
python -m pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

The dashboard reads experiment tables, timing reports, and image figures from `experiments/`. It includes the Adaptive visualizations and the RareSight evaluation metrics/t-SNE artifact under `dashboard/data/` and `dashboard/assets/`, so it does not rely on a sibling RareSight checkout at runtime. It does not load model checkpoints, PathMNIST arrays, or a Chroma database.

## Deploy on Streamlit Community Cloud

1. Push this repository and its dashboard artifacts to a GitHub branch available to Streamlit Community Cloud.
2. In Streamlit Community Cloud, choose **Create app** and select the repository and branch.
3. Set **Main file path** to `dashboard/app.py`.
4. The app dependencies are in `dashboard/requirements.txt`, next to the entrypoint.
5. Deploy.

After deployment, pushes to the selected branch update the app automatically. The CPU/T4 timing JSON files and saved comparison chart are in `experiments/03_rapid_onboarding/001_set_selection/results/`.
