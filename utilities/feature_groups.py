import pandas as pd


CATEGORY_TO_GROUP = {
    "Demographics": "demographics",

    "Cardiovascular risk factors": "cv_history",
    "Cardiovascular disease": "cv_history",

    "Non-cardiovascular disease": "non_cv_comorbidity",

    "Outcomes - Cardiovascular": "prior_cv_events",

    "Cardiac Procedures - Valve": "cardiac_procedures",
    "Cardiac Procedures - Heart failure": "cardiac_procedures",
    "Cardiac devices (CIED)": "cardiac_procedures",
    "Cardiac Procedures - PCI": "cardiac_procedures",
    "Cardiac Procedures - CABG": "cardiac_procedures",

    "Medications - Cardiac": "medications",

    "Labs": "labs",

    "Cardiac Procedures - Diagnostic - Resting ECG": "ecg",
}


def assign_group(variable, category):
    """
    Assign each variable to one clinical feature group.
    No variables are intentionally assigned to 'other'.
    Prefix rules are used as a safety net when the data dictionary
    category is missing or slightly inconsistent.
    """

    variable = str(variable)
    category = str(category)

    if variable.startswith("demographics_"):
        return "demographics"

    if variable.startswith("labs_"):
        return "labs"

    if variable.startswith("ecg_"):
        return "ecg"

    if variable.startswith("meds_"):
        return "medications"

    if variable.startswith("event_cv_"):
        return "prior_cv_events"

    if (
        variable.startswith("proc_cvsurg_")
        or variable.startswith("pci_")
        or variable.startswith("cabg_")
        or variable.startswith("cied_")
    ):
        return "cardiac_procedures"

    if variable.startswith("non_cv_"):
        return "non_cv_comorbidity"

    if variable.startswith("cv_"):
        return "cv_history"

    if category in CATEGORY_TO_GROUP:
        return CATEGORY_TO_GROUP[category]

    raise ValueError(
        f"Unmapped variable: {variable} with category: {category}. "
        "Please add it to CATEGORY_TO_GROUP or assign_group()."
    )


def infer_feature_groups(
    columns,
    exclude_cols,
    data_dictionary_path="data/data_dictionary.xlsx",
):
    dictionary = pd.read_excel(data_dictionary_path)

    required_cols = {"Variable", "Category"}

    missing_cols = required_cols - set(dictionary.columns)

    if missing_cols:
        raise ValueError(
            f"Data dictionary must contain columns {required_cols}. "
            f"Missing: {missing_cols}"
        )

    dictionary = dictionary[
        dictionary["Variable"].isin(columns)
    ].copy()

    dictionary = dictionary[
        ~dictionary["Variable"].isin(exclude_cols)
    ].copy()

    groups = {}

    dictionary_vars = set(dictionary["Variable"])

    for _, row in dictionary.iterrows():
        variable = row["Variable"]
        category = row["Category"]

        group = assign_group(
            variable,
            category,
        )

        groups.setdefault(group, []).append(variable)

    # Catch variables present in the dataset but absent from dictionary.
    for variable in columns:
        if variable in exclude_cols:
            continue

        if variable not in dictionary_vars:
            group = assign_group(
                variable,
                category="missing_from_dictionary",
            )

            groups.setdefault(group, []).append(variable)

    return {
        group: features
        for group, features in groups.items()
        if len(features) > 0
    }


def feature_summary(groups):
    return pd.DataFrame(
        {
            "group": list(groups.keys()),
            "n_features": [
                len(features)
                for features in groups.values()
            ],
            "example_features": [
                ", ".join(features[:5])
                for features in groups.values()
            ],
        }
    )