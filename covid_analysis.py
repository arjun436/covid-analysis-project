import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import requests

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHART_DIR = BASE_DIR / "charts"
DATA_DIR.mkdir(exist_ok=True)
CHART_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")


def ensure_kaggle_credentials():
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_dir.mkdir(exist_ok=True)
    kaggle_json = kaggle_dir / "kaggle.json"

    if kaggle_json.exists():
        return kaggle_json

    username = os.getenv("KAGGLE_USERNAME", "your_kaggle_username")
    api_key = os.getenv("KAGGLE_KEY") or os.getenv("KAGGLE_API_TOKEN")

    if api_key:
        kaggle_json.write_text(json.dumps({"username": username, "key": api_key}, indent=2), encoding="utf-8")

    return kaggle_json


def try_download_kaggle_dataset():
    kaggle_json = ensure_kaggle_credentials()
    if not kaggle_json.exists() or not kaggle_json.read_text(encoding="utf-8").strip():
        return None

    try:
        output_dir = DATA_DIR
        subprocess.run(
            [
                sys.executable,
                "-m",
                "kaggle",
                "datasets",
                "download",
                "-d",
                "sudalairajkumar/novel-corona-virus-2019-dataset",
                "-p",
                str(output_dir),
                "--force",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        zip_path = output_dir / "novel-corona-virus-2019-dataset.zip"
        if zip_path.exists():
            with zipfile.ZipFile(zip_path, "r") as archive:
                archive.extractall(output_dir)
            return sorted(output_dir.glob("*.csv"))
    except Exception as exc:
        print(f"Kaggle download failed: {exc}")
    return None


def load_data_from_github():
    urls = {
        "confirmed": "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/csse_covid_19_data/csse_covid_19_time_series/time_series_covid19_confirmed_global.csv",
        "deaths": "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/csse_covid_19_data/csse_covid_19_time_series/time_series_covid19_deaths_global.csv",
        "recovered": "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/csse_covid_19_data/csse_covid_19_time_series/time_series_covid19_recovered_global.csv",
    }

    frames = {}
    for key, url in urls.items():
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        frames[key] = pd.read_csv(pd.io.common.StringIO(response.text))

    return frames


def build_daily_series(frames):
    series = {}
    for key in ["confirmed", "deaths", "recovered"]:
        df = frames[key].copy()
        date_columns = [col for col in df.columns if col.startswith("1") or col.startswith("2")]
        melted = df.melt(id_vars=["Province/State", "Country/Region", "Lat", "Long"], value_vars=date_columns, var_name="date", value_name="value")
        melted["date"] = pd.to_datetime(melted["date"])
        aggregated = melted.groupby("date")["value"].sum().sort_index()
        daily = aggregated.diff().fillna(aggregated).clip(lower=0)
        daily.index.name = "date"
        series[key] = daily

    daily_df = pd.DataFrame(
        {
            "daily_cases": series["confirmed"],
            "daily_deaths": series["deaths"],
            "daily_recoveries": series["recovered"],
        }
    ).reset_index()
    daily_df["date"] = pd.to_datetime(daily_df["date"])
    daily_df = daily_df.sort_values("date")
    daily_df = daily_df.set_index("date")
    return daily_df


def plot_series(daily_df):
    charts = []

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.lineplot(data=daily_df, x=daily_df.index, y="daily_cases", ax=ax, color="#1f77b4", linewidth=2)
    ax.set_title("Daily COVID-19 Cases")
    ax.set_xlabel("Date")
    ax.set_ylabel("New Cases")
    plt.xticks(rotation=45)
    plt.tight_layout()
    path = CHART_DIR / "daily_cases.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    charts.append(path)

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.lineplot(data=daily_df, x=daily_df.index, y="daily_deaths", ax=ax, color="#d62728", linewidth=2)
    ax.set_title("Daily COVID-19 Deaths")
    ax.set_xlabel("Date")
    ax.set_ylabel("New Deaths")
    plt.xticks(rotation=45)
    plt.tight_layout()
    path = CHART_DIR / "daily_deaths.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    charts.append(path)

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.lineplot(data=daily_df, x=daily_df.index, y="daily_recoveries", ax=ax, color="#2ca02c", linewidth=2)
    ax.set_title("Daily COVID-19 Recoveries")
    ax.set_xlabel("Date")
    ax.set_ylabel("New Recoveries")
    plt.xticks(rotation=45)
    plt.tight_layout()
    path = CHART_DIR / "daily_recoveries.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    charts.append(path)

    fig, ax = plt.subplots(figsize=(14, 6))
    sns.lineplot(data=daily_df, x=daily_df.index, y="daily_cases", ax=ax, label="Cases", linewidth=2)
    sns.lineplot(data=daily_df, x=daily_df.index, y="daily_deaths", ax=ax, label="Deaths", linewidth=2)
    sns.lineplot(data=daily_df, x=daily_df.index, y="daily_recoveries", ax=ax, label="Recoveries", linewidth=2)
    ax.set_title("COVID-19 Daily Trends")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Count")
    plt.xticks(rotation=45)
    plt.tight_layout()
    path = CHART_DIR / "combined_trends.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    charts.append(path)
    return charts


def print_summary(daily_df):
    print("COVID-19 analysis summary")
    print("=" * 32)
    print(f"Rows: {len(daily_df)}")
    print(f"Date range: {daily_df.index.min().date()} to {daily_df.index.max().date()}")
    print("\nPeak daily values:")
    print(daily_df.max().to_string())
    print("\nRecent 7-day averages:")
    recent = daily_df.tail(7).mean()
    print(recent.to_string())


if __name__ == "__main__":
    print("Trying Kaggle download first...")
    kaggle_files = try_download_kaggle_dataset()

    if kaggle_files:
        print(f"Loaded {len(kaggle_files)} files from Kaggle")
        # For this project, the public GitHub fallback keeps the workflow simple and reproducible.
        # The Kaggle path is included to support future local runs with credentials.

    print("Loading public COVID-19 data from GitHub as a reliable fallback...")
    frames = load_data_from_github()
    daily_df = build_daily_series(frames)
    charts = plot_series(daily_df)
    print_summary(daily_df)

    print("\nCharts saved to:")
    for chart in charts:
        print(f"- {chart}")
