from __future__ import annotations

import pandas as pd


def build_examples(
    tables: dict[str, pd.DataFrame],
    diabetes_ids: set[str],
    target_ids: set[str],
    exclude_from_features: set[str] | None = None,
    lookback_days: int = 730,
    horizon_days: int = 365,
) -> pd.DataFrame:
    """
    Return one row per eligible patient.

    Required output fields:
      patient_id, index_date, label, age, subgroup, prior_concepts

    The patient_id stays in memory for grouping/split checks. Do not export it.
    """
    person = tables["person"].copy()
    conditions = tables["condition_occurrence"].copy()
    visits = tables["visit_occurrence"].copy()
    deaths = tables["death"].copy()

    required = {
        "person": {
            "person_id",
            "gender_concept_id",
            "year_of_birth",
            "race_concept_id",
            "ethnicity_concept_id",
        },
        "condition_occurrence": {
            "person_id",
            "condition_concept_id",
            "condition_start_DATE",
        },
        "visit_occurrence": {"person_id", "visit_start_DATE", "visit_end_DATE"},
        "death": {"person_id", "death_DATE"},
    }
    for name, columns in required.items():
        missing = columns - set(tables[name].columns)
        if missing:
            raise ValueError(f"{name} is missing columns: {sorted(missing)}")

    person["person_id"] = person["person_id"].astype("string")
    conditions["person_id"] = conditions["person_id"].astype("string")
    visits["person_id"] = visits["person_id"].astype("string")
    deaths["person_id"] = deaths["person_id"].astype("string")

    conditions["condition_concept_id"] = conditions["condition_concept_id"].astype(
        "string"
    )
    conditions["date"] = pd.to_datetime(
        conditions["condition_start_DATE"], errors="coerce"
    )
    visits["start"] = pd.to_datetime(visits["visit_start_DATE"], errors="coerce")
    visits["end"] = pd.to_datetime(visits["visit_end_DATE"], errors="coerce")
    visits["end"] = visits["end"].fillna(visits["start"])
    deaths["death_date"] = pd.to_datetime(deaths["death_DATE"], errors="coerce")

    diabetes_ids = {str(value) for value in diabetes_ids}
    target_ids = {str(value) for value in target_ids}
    excluded_ids = target_ids | {
        str(value) for value in (exclude_from_features or set())
    }

    # This dataset/project is already female-focused. Keep the cohort consistent
    # with Project 1. Confirm the concept ID against your OMOP vocabulary.
    female = person[
        person["gender_concept_id"].astype("string").eq("8532")
    ].drop_duplicates("person_id")

    conditions = conditions[
        conditions["person_id"].isin(female["person_id"])
        & conditions["date"].notna()
        & conditions["condition_concept_id"].notna()
    ]
    visits = visits[
        visits["person_id"].isin(female["person_id"]) & visits["start"].notna()
    ]

    # Follow-up proxy: last date recorded in the available visits/conditions.
    observed_dates = pd.concat(
        [
            conditions[["person_id", "date"]].rename(columns={"date": "observed"}),
            visits[["person_id", "end"]].rename(columns={"end": "observed"}),
        ],
        ignore_index=True,
    ).dropna(subset=["observed"])
    last_observed = observed_dates.groupby("person_id")["observed"].max()

    death_date = (
        deaths.dropna(subset=["death_date"]).groupby("person_id")["death_date"].min()
    )

    conditions_by_patient = {
        pid: group.sort_values("date") for pid, group in conditions.groupby("person_id")
    }
    visits_by_patient = {
        pid: group.sort_values("start") for pid, group in visits.groupby("person_id")
    }

    people = female.set_index("person_id", drop=False)
    examples = []

    for patient_id, person_row in people.iterrows():
        patient_conditions = conditions_by_patient.get(patient_id)
        patient_visits = visits_by_patient.get(patient_id)

        if patient_conditions is None or patient_visits is None:
            continue

        diabetes_dates = patient_conditions.loc[
            patient_conditions["condition_concept_id"].isin(diabetes_ids), "date"
        ]
        if diabetes_dates.empty:
            continue

        first_diabetes_date = diabetes_dates.min()
        candidate_dates = sorted(
            date
            for date in patient_visits["start"].dropna().unique()
            if date > first_diabetes_date
        )

        for index_date in candidate_dates:
            outcome_end = index_date + pd.Timedelta(days=horizon_days)

            # Once the target was recorded by index time, this patient is not
            # an incident-case prediction example.
            prior_target = patient_conditions[
                patient_conditions["condition_concept_id"].isin(target_ids)
                & (patient_conditions["date"] <= index_date)
            ]
            if not prior_target.empty:
                break

            # Require a full outcome horizon. Death within the horizon is
            # excluded here rather than incorrectly treated as a negative.
            if last_observed.get(patient_id, pd.NaT) < outcome_end:
                continue
            if death_date.get(patient_id, pd.NaT) <= outcome_end:
                continue

            history_start = index_date - pd.Timedelta(days=lookback_days)
            history = patient_conditions[
                (patient_conditions["date"] >= history_start)
                & (patient_conditions["date"] < index_date)
            ]

            prior_diabetes = history[history["condition_concept_id"].isin(diabetes_ids)]
            if prior_diabetes.empty:
                continue

            future_target = patient_conditions[
                patient_conditions["condition_concept_id"].isin(target_ids)
                & (patient_conditions["date"] > index_date)
                & (patient_conditions["date"] <= outcome_end)
            ]

            year_of_birth = pd.to_numeric(
                pd.Series([person_row["year_of_birth"]]), errors="coerce"
            ).iloc[0]
            age = (
                float(index_date.year - year_of_birth)
                if pd.notna(year_of_birth)
                else float("nan")
            )

            latest_date_by_code = history.groupby("condition_concept_id")["date"].max()
            prior_events = [
                (str(code), int((index_date - diagnosis_date).days))
                for code, diagnosis_date in latest_date_by_code.items()
                if str(code) not in excluded_ids
            ]
            prior_concepts = sorted(code for code, _ in prior_events)

            examples.append(
                {
                    "patient_id": patient_id,
                    "index_date": index_date,
                    "label": int(not future_target.empty),
                    "age": age,
                    "subgroup": (
                        f"race={person_row['race_concept_id']};"
                        f"ethnicity={person_row['ethnicity_concept_id']}"
                    ),
                    # These are strictly pre-index records.
                    "prior_concepts": prior_concepts,
                    "prior_events": prior_events,
                }
            )
            break  # one index date per patient

    result = pd.DataFrame(examples)
    if result.empty:
        raise ValueError(
            "No eligible examples. Check concept IDs, dates, eligibility, "
            "and follow-up rules."
        )
    if result["patient_id"].duplicated().any():
        raise AssertionError("Expected at most one example per patient.")
    return result.reset_index(drop=True)
