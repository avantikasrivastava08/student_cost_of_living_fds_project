"""
CampusPulse - Simple Data Cleaning Script

Keep this Python file and your original CSV in the SAME folder.
Then run: python data_cleaning.py

The script creates:
1. cleaned_dataset.csv
2. data_quality_report.csv
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parent
INPUT_FILE = FOLDER / "student_raw_dataset_with_inconsistencies.csv"

def clean_money(value):
    if pd.isna(value):
        return np.nan

    s = str(value).strip().lower()
    s = s.replace("₹", "").replace(",", "").replace(" ", "")

    if s in {"", "—", "-", "na", "n/a", "none", "null"}:
        return np.nan
    if s == "ten thousand":
        return 10000.0

    # Convert ranges such as 12–13k to their midpoint.
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*[–-]\s*(\d+(?:\.\d+)?)k?", s)
    if match:
        a, b = map(float, match.groups())
        if s.endswith("k") or (a < 1000 and b < 1000):
            a, b = a * 1000, b * 1000
        return (a + b) / 2

    if s.endswith("k"):
        number = pd.to_numeric(s[:-1], errors="coerce")
        return number * 1000 if pd.notna(number) else np.nan

    number = pd.to_numeric(s, errors="coerce")
    if pd.isna(number) or number < 0 or number > 100000:
        return np.nan
    return float(number)


def clean_age(value):
    if pd.isna(value):
        return np.nan
    s = str(value).strip().lower().replace("years", "").replace("year", "").strip()
    if s == "twenty":
        return 20
    number = pd.to_numeric(s, errors="coerce")
    if pd.isna(number) or number < 15 or number > 100:
        return np.nan
    return int(number)


def clean_year(value):
    if pd.isna(value):
        return np.nan
    s = str(value).strip().lower()
    words = {"first": 1, "second": 2, "third": 3, "fourth": 4}
    if s in words:
        return words[s]
    number = pd.to_numeric(s, errors="coerce")
    if pd.isna(number) or number not in [1, 2, 3, 4]:
        return np.nan
    return int(number)


def clean_text(value):
    if pd.isna(value):
        return np.nan
    value = re.sub(r"\s+", " ", str(value)).strip()
    if value.lower() in {"", "—", "-", "na", "n/a", "none", "null", "unknown"}:
        return np.nan
    return value


def main():
    if not INPUT_FILE.exists():
        print("ERROR: Original CSV not found.")
        print("Put the original CSV in the same folder as data_cleaning.py.")
        print("Expected filename:", INPUT_FILE.name)
        return

    df = pd.read_csv(INPUT_FILE)
    df.columns = [column.strip().lower().replace(" ", "_") for column in df.columns]

    # Remove names for privacy and create anonymous IDs.
    if "name" in df.columns:
        df.drop(columns=["name"], inplace=True)
    df.insert(0, "student_id", [f"STU{i:03d}" for i in range(1, len(df) + 1)])

    # Clean numeric columns.
    for column in ["allowance", "expenditure"]:
        if column in df.columns:
            df[column] = df[column].apply(clean_money)

    if "age" in df.columns:
        df["age"] = df["age"].apply(clean_age)
    if "year" in df.columns:
        df["year"] = df["year"].apply(clean_year)

    # Standardize text values.
    maps = {
        "gender": {
            "female": "Female", "f": "Female", "femle": "Female",
            "male": "Male", "m": "Male", "malee": "Male", "mlae": "Male"
        },
        "stay": {
            "hostel": "Hostel", "in-campus hostel": "In-campus Hostel",
            "in campus hostel": "In-campus Hostel", "flat": "Flat",
            "home": "Home", "pg": "PG", "out-campus": "Out-campus",
            "out campus": "Out-campus", "out-campus hostel": "Out-campus Hostel"
        },
        "campus": {
            "bidoli": "Bidholi", "bidholi": "Bidholi",
            "bidholi campus": "Bidholi"
        },
        "locality": {
            "in-campus": "In-campus", "incampus": "In-campus",
            "out-campus": "Out-campus", "out campus": "Out-campus"
        },
        "course": {
            "btech cse data science": "BTech CSE Data Science",
            "btech cse": "BTech CSE", "btech cs": "BTech CS",
            "btech cyber": "BTech Cyber", "btech aerospace": "BTech Aerospace",
            "b.des": "B.Des", "bba": "BBA", "b.pharma": "B.Pharma"
        }
    }

    for column in ["gender", "stay", "campus", "locality", "course"]:
        if column in df.columns:
            df[column] = df[column].apply(clean_text)
            mapping = maps.get(column, {})
            df[column] = df[column].apply(
                lambda x: mapping.get(x.lower(), x) if isinstance(x, str) else np.nan
            )

    # Save both output files in this same folder.
    cleaned_file = FOLDER / "cleaned_dataset.csv"
    report_file = FOLDER / "data_quality_report.csv"

    df.to_csv(cleaned_file, index=False)

    report = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": [df[column].isna().sum() for column in df.columns],
        "Data Type": [str(df[column].dtype) for column in df.columns]
    })
    report.to_csv(report_file, index=False)

    print("\nDATA CLEANING COMPLETED!")
    print("Total records:", len(df))
    print("Total columns:", len(df.columns))
    print("Cleaned dataset saved as:", cleaned_file.name)
    print("Quality report saved as:", report_file.name)
    print("\nMissing values after cleaning:")
    print(df.isnull().sum())


if __name__ == "__main__":
    main()
