import pandas as pd
import numpy as np
import dask.dataframe as dd
from src.utils.resources_utils import profile


def get_number_activities(df, result_df):
    needed_columns = ["PhysicianID", "BenefitCode"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["PhysicianID"])["BenefitCode"].count().reset_index(name="number_activities")
    number_activities_for_doctor_df = tmp_df[["PhysicianID", "number_activities"]]

    number_activities_for_doctor_df["PhysicianID"] = number_activities_for_doctor_df["PhysicianID"].astype(str)
    result_df = result_df.merge(number_activities_for_doctor_df, how="left", on="PhysicianID")
    return result_df


def get_number_providers_for_doctor(df, result_df):
    needed_columns = ["PhysicianID", "ProviderID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["PhysicianID"])["ProviderID"].nunique().reset_index(name="number_doc_provider")
    number_providers_for_doctor_df = tmp_df[["PhysicianID", "number_doc_provider"]]

    number_providers_for_doctor_df["PhysicianID"] = number_providers_for_doctor_df["PhysicianID"].astype(str)
    result_df = result_df.merge(number_providers_for_doctor_df, how="left", on="PhysicianID")
    return result_df


def get_average_of_activities_per_day(df, result_df):
    needed_columns = ["PhysicianID", "ServiceStartDate", "PatientID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]
    tmp_df_size = tmp_df.groupby(["PhysicianID", "ServiceStartDate"])["PatientID"].count().reset_index(name="size")
    average_of_patient_per_day_df = tmp_df_size.groupby(["PhysicianID"])["size"].mean().reset_index(
        name="avg_activities_day")

    average_of_patient_per_day_df["PhysicianID"] = average_of_patient_per_day_df["PhysicianID"].astype(str)
    result_df = result_df.merge(average_of_patient_per_day_df, how="left", on="PhysicianID")
    return result_df


def get_average_of_activities_per_week(df, result_df):
    needed_columns = ["PhysicianID", "service_week_in_month", "PatientID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]
    tmp_df_size = tmp_df.groupby(["PhysicianID", "service_week_in_month"])["PatientID"].count().reset_index(
        name="size")
    average_number_of_patient_per_week_df = tmp_df_size.groupby(["PhysicianID"])["size"].mean().reset_index(
        name="avg_activities_week")

    average_number_of_patient_per_week_df["PhysicianID"] = average_number_of_patient_per_week_df["PhysicianID"].astype(str)
    result_df = result_df.merge(average_number_of_patient_per_week_df, how="left", on="PhysicianID")
    return result_df


def get_total_of_activities_per_month(df, result_df):
    needed_columns = ["PhysicianID", "service_month", "PatientID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]
    tmp_df_size = tmp_df.groupby(["PhysicianID", "service_month"])["PatientID"].count().reset_index(name="size")
    total_number_patients_per_month_df = tmp_df_size.groupby(["PhysicianID"])["size"].sum().reset_index(
        name="total_activities_month")

    total_number_patients_per_month_df["PhysicianID"] = total_number_patients_per_month_df["PhysicianID"].astype(str)
    result_df = result_df.merge(total_number_patients_per_month_df, how="left", on="PhysicianID")
    return result_df


def get_average_of_patient_per_day(df, result_df):
    needed_columns = ["PhysicianID", "ServiceStartDate", "PatientID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]
    tmp_df_size = tmp_df.groupby(["PhysicianID", "ServiceStartDate"])["PatientID"].nunique().reset_index(name="size")
    average_of_patient_per_day_df = tmp_df_size.groupby(["PhysicianID"])["size"].mean().reset_index(
        name="avg_patient_day")

    average_of_patient_per_day_df["PhysicianID"] = average_of_patient_per_day_df["PhysicianID"].astype(str)
    result_df = result_df.merge(average_of_patient_per_day_df, how="left", on="PhysicianID")
    return result_df


def get_average_of_patient_per_week(df, result_df):
    needed_columns = ["PhysicianID", "service_week_in_month", "PatientID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]
    tmp_df_size = tmp_df.groupby(["PhysicianID", "service_week_in_month"])["PatientID"].nunique().reset_index(
        name="size")
    average_number_of_patient_per_week_df = tmp_df_size.groupby(["PhysicianID"])["size"].mean().reset_index(
        name="avg_patient_week")

    average_number_of_patient_per_week_df["PhysicianID"] = average_number_of_patient_per_week_df["PhysicianID"].astype(str)
    result_df = result_df.merge(average_number_of_patient_per_week_df, how="left", on="PhysicianID")
    return result_df


def get_total_of_patient_per_month(df, result_df):
    needed_columns = ["PhysicianID", "service_month", "PatientID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]
    tmp_df_size = tmp_df.groupby(["PhysicianID", "service_month"])["PatientID"].nunique().reset_index(name="size")
    total_number_patients_per_month_df = tmp_df_size.groupby(["PhysicianID"])["size"].sum().reset_index(
        name="total_patient_month")

    total_number_patients_per_month_df["PhysicianID"] = total_number_patients_per_month_df["PhysicianID"].astype(str)
    result_df = result_df.merge(total_number_patients_per_month_df, how="left", on="PhysicianID")
    return result_df


def get_std_number_patients_per_month(df, result_df):
    needed_columns = ["PhysicianID", "service_month"]  # , PatientID]]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]
    std_number_patients_per_month_df = tmp_df.groupby(["PhysicianID"])["service_month"].std().reset_index(
        name="std_service_month")

    std_number_patients_per_month_df["PhysicianID"] = std_number_patients_per_month_df["PhysicianID"].astype(str)
    result_df = result_df.merge(std_number_patients_per_month_df, how="left", on="PhysicianID")
    return result_df


def get_mode_number_patients_per_month(df, result_df):
    needed_columns = ["PhysicianID", "service_month"]  # , PatientID]]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]
    mode_number_patients_per_month_df = tmp_df.groupby(["PhysicianID"])["service_month"].agg(
        lambda x: pd.Series.mode(x)[0]).reset_index(
        name="mode_service_month")

    mode_number_patients_per_month_df["PhysicianID"] = mode_number_patients_per_month_df["PhysicianID"].astype(str)
    mode_number_patients_per_month_df["mode_service_month"] = mode_number_patients_per_month_df["mode_service_month"].astype(int)
    result_df = result_df.merge(mode_number_patients_per_month_df, how="left", on="PhysicianID")
    return result_df


def get_skew_number_patients_per_month(df, result_df):
    needed_columns = ["PhysicianID", "service_month"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]
    skew_number_patients_per_month_df = tmp_df.groupby(["PhysicianID"])["service_month"].agg(
        pd.Series.skew).reset_index(name="skew_service_month")

    skew_number_patients_per_month_df["PhysicianID"] = skew_number_patients_per_month_df["PhysicianID"].astype(str)
    result_df = result_df.merge(skew_number_patients_per_month_df, how="left", on="PhysicianID")
    return result_df


def get_kurtosis_number_patients_per_month(df, result_df):
    needed_columns = ["PhysicianID", "service_month"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]
    kurtosis_number_patients_per_month_df = tmp_df.groupby(["PhysicianID"])["service_month"].agg(
        pd.Series.kurtosis).reset_index(name="kurtosis_service_month")

    kurtosis_number_patients_per_month_df["PhysicianID"] = kurtosis_number_patients_per_month_df["PhysicianID"].astype(str)
    result_df = result_df.merge(kurtosis_number_patients_per_month_df, how="left", on="PhysicianID")
    return result_df


def get_males_females_ratio(df, result_df):
    needed_columns = ["PhysicianID", "Gender"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]
    tmp_df = tmp_df.groupby(['PhysicianID', "Gender"]).size().reset_index(name="count_gender")

    tmp_df = pd.pivot_table(tmp_df, values='count_gender', index=['PhysicianID'], columns=['Gender'],
                            aggfunc=np.sum, fill_value=0).reset_index()

    if "Male" in tmp_df.columns and "Female" not in tmp_df.columns:
        tmp_df["Female"] = 0
        tmp_df["all_gender"] = tmp_df["Male"]
    elif "Male" not in tmp_df.columns and "Female" in tmp_df.columns:
        tmp_df["Male"] = 0
        tmp_df["all_gender"] = tmp_df["Female"]
    else:
        tmp_df["all_gender"] = tmp_df["Female"] + tmp_df["Male"]

    tmp_df["percentage_male_patients"] = tmp_df["Male"] / tmp_df["all_gender"]
    tmp_df["percentage_female_patients"] = tmp_df["Female"] / tmp_df["all_gender"]

    males_females_ratio_df = tmp_df[["PhysicianID", "percentage_male_patients", "percentage_female_patients"]]
    males_females_ratio_df["PhysicianID"] = males_females_ratio_df["PhysicianID"].astype(str)
    result_df = result_df.merge(males_females_ratio_df, how="left", on="PhysicianID")
    return result_df


def get_ratio_new_old_patients_df(df, result_df):
    needed_columns = ["PhysicianID", "PatientID", "ServiceStartDate"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]
    tmp_df = tmp_df.groupby(["PhysicianID", "PatientID"]).size().reset_index(name="patient_visits")
    tmp_df["new_patient"] = "Old"
    tmp_df.loc[tmp_df["patient_visits"] <= 1, "new_patient"] = "New"
    tmp_df = tmp_df.groupby(['PhysicianID', "new_patient"]).size().reset_index(name="count_new_patient")
    tmp_df = pd.pivot_table(tmp_df, values='count_new_patient', index=['PhysicianID'], columns=['new_patient'],
                            aggfunc=np.sum, fill_value=0).reset_index()

    if "New" in tmp_df.columns and "Old" not in tmp_df.columns:
        tmp_df["Old"] = 0
        tmp_df["all_patient"] = tmp_df["New"]
    elif "New" not in tmp_df.columns and "Old" in tmp_df.columns:
        tmp_df["New"] = 0
        tmp_df["all_patient"] = tmp_df["Old"]
    else:
        tmp_df["all_patient"] = tmp_df["New"] + tmp_df["Old"]

    tmp_df["percentage_old_patients"] = tmp_df["Old"] / tmp_df["all_patient"]
    tmp_df["percentage_New_patients"] = tmp_df["New"] / tmp_df["all_patient"]
    ratio_new_old_patients_df = tmp_df[["PhysicianID", "percentage_old_patients", "percentage_New_patients"]]

    ratio_new_old_patients_df["PhysicianID"] = ratio_new_old_patients_df["PhysicianID"].astype(str)
    result_df = result_df.merge(ratio_new_old_patients_df, how="left", on="PhysicianID")
    return result_df


def get_number_patients_each_week(df, result_df):
    needed_columns = ["PhysicianID", "service_week_in_month", "PatientID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]
    tmp_df = tmp_df.groupby(["PhysicianID", "service_week_in_month", "PatientID"]).size().reset_index(
        name="size")

    number_patients_week_1_df = tmp_df[tmp_df["service_week_in_month"] == 1][["PhysicianID", "size"]]
    number_patients_week_1_df = number_patients_week_1_df.groupby(["PhysicianID"])["size"].sum().reset_index(
        name="Week_1_size")

    number_patients_week_2_df = tmp_df[tmp_df["service_week_in_month"] == 2][["PhysicianID", "size"]]
    number_patients_week_2_df = number_patients_week_2_df.groupby(["PhysicianID"])["size"].sum().reset_index(
        name="Week_2_size")

    number_patients_week_3_df = tmp_df[tmp_df["service_week_in_month"] == 3][["PhysicianID", "size"]]
    number_patients_week_3_df = number_patients_week_3_df.groupby(["PhysicianID"])["size"].sum().reset_index(
        name="Week_3_size")

    number_patients_week_4_df = tmp_df[tmp_df["service_week_in_month"] == 4][["PhysicianID", "size"]]
    number_patients_week_4_df = number_patients_week_4_df.groupby(["PhysicianID"])["size"].sum().reset_index(
        name="Week_4_size")

    number_patients_week_1_df["PhysicianID"] = number_patients_week_1_df["PhysicianID"].astype(str)
    result_df = result_df.merge(number_patients_week_1_df, how="left", on="PhysicianID")

    number_patients_week_2_df["PhysicianID"] = number_patients_week_2_df["PhysicianID"].astype(str)
    result_df = result_df.merge(number_patients_week_2_df, how="left", on="PhysicianID")

    number_patients_week_3_df["PhysicianID"] = number_patients_week_3_df["PhysicianID"].astype(str)
    result_df = result_df.merge(number_patients_week_3_df, how="left", on="PhysicianID")

    number_patients_week_4_df["PhysicianID"] = number_patients_week_4_df["PhysicianID"].astype(str)
    result_df = result_df.merge(number_patients_week_4_df, how="left", on="PhysicianID")
    return result_df


def get_number_patients_seasonality(df, result_df):
    needed_columns = ["PhysicianID", "PatientID", "is_holiday"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]
    tmp_df = tmp_df[tmp_df["is_holiday"] == 1]

    tmp_df = tmp_df.groupby(["PhysicianID", "PatientID"]).size().reset_index(name="size_patient_days_Off")
    number_patients_seasonality_days_df = tmp_df.groupby(["PhysicianID"])["size_patient_days_Off"].sum().reset_index()

    number_patients_seasonality_days_df["PhysicianID"] = number_patients_seasonality_days_df["PhysicianID"].astype(str)
    result_df = result_df.merge(number_patients_seasonality_days_df, how="left", on="PhysicianID")
    return result_df


def get_number_revisit_24h_same_diagnosis_month(df, result_df):
    needed_columns = ["PhysicianID", "ServiceStartDate", "PatientID", "PrimaryDiagnosisCodeID",
                      "ClaimID"]  # ,"service_month"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]
    tmp_df = tmp_df.groupby(["PhysicianID", "ServiceStartDate", "PatientID", "PrimaryDiagnosisCodeID"])[
        "ClaimID"].count().reset_index(name="size_month_24")
    tmp_df = tmp_df[tmp_df["size_month_24"] >= 2]
    number_revisit_24h_same_diagnosis_month_df = tmp_df.groupby(["PhysicianID"])[
        "size_month_24"].sum().reset_index()

    number_revisit_24h_same_diagnosis_month_df["PhysicianID"] = number_revisit_24h_same_diagnosis_month_df["PhysicianID"].astype(str)
    result_df = result_df.merge(number_revisit_24h_same_diagnosis_month_df, how="left", on="PhysicianID")
    return result_df


def get_number_revisit_48h_same_diagnosis_month(df, result_df):
    needed_columns = [
        "PhysicianID",
        "ServiceStartDate",
        "ServiceStartDate_next_day",
        "PatientID",
        "PrimaryDiagnosisCodeID",
        "ClaimID"
    ]

    if not all(col in df.columns for col in needed_columns):
        return result_df

    if not isinstance(df, dd.DataFrame):
        tmp_df = df[needed_columns].copy()
        for col in tmp_df.columns:
            tmp_df[col] = tmp_df[col].astype(str)
        dask_df = dd.from_pandas(tmp_df, npartitions=max(1, len(tmp_df) // 10000))
    else:
        dask_df = df[needed_columns].astype(str)

    joined_df = dask_df.merge(
        dask_df,
        left_on=['ServiceStartDate', 'PhysicianID', 'PatientID', 'PrimaryDiagnosisCodeID'],
        right_on=['ServiceStartDate_next_day', 'PhysicianID', 'PatientID', 'PrimaryDiagnosisCodeID'],
        suffixes=('_left', '_right'),
        how='inner'
    )

    grouped = joined_df.groupby([
        'PhysicianID',
        'ServiceStartDate_next_day_right',
        'ServiceStartDate_next_day_left',
        'PatientID',
        'PrimaryDiagnosisCodeID'
    ])['ClaimID_left'].nunique().reset_index()

    provider_agg = grouped.groupby('PhysicianID')['ClaimID_left'].sum().reset_index()
    provider_agg = provider_agg.rename(columns={'ClaimID_left': 'size_revisit_48h_same_diagnosis'})

    provider_summary = provider_agg.compute()

    if len(provider_summary) == 0:
        result_df['size_revisit_48h_same_diagnosis'] = 0
        return result_df

    provider_summary['PhysicianID'] = provider_summary['PhysicianID'].astype(str)
    result_df['PhysicianID'] = result_df['PhysicianID'].astype(str)

    provider_summary = provider_summary.drop_duplicates(subset=['PhysicianID'], keep='first')

    result_df = result_df.merge(
        provider_summary,
        how='left',
        on='PhysicianID'
    )

    result_df['size_revisit_48h_same_diagnosis'] = result_df['size_revisit_48h_same_diagnosis'].fillna(0)

    return result_df


def get_revisit_same_diagnosis_other_doctor(df, result_df):
    needed_columns = ["Id", "PhysicianID", "ServiceStartDate", "PatientID", "PrimaryDiagnosisCodeID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    if not isinstance(df, dd.DataFrame):
        tmp_df = df[needed_columns].copy()
        for col in tmp_df.columns:
            tmp_df[col] = tmp_df[col].astype(str)
        tmp_df = dd.from_pandas(tmp_df, npartitions=max(1, len(tmp_df) // 10000))
    else:
        tmp_df = df[needed_columns].astype(str)

    tmp_df_1 = tmp_df.merge(
        tmp_df,
        on=["ServiceStartDate", "PatientID", "PrimaryDiagnosisCodeID"],
        suffixes=("_1", "_2")
    )

    tmp_df_1 = tmp_df_1[tmp_df_1["PhysicianID_1"] != tmp_df_1["PhysicianID_2"]]

    tmp_df_filtered = tmp_df_1[["Id_1", "PhysicianID_1", "ServiceStartDate", "PatientID", "PrimaryDiagnosisCodeID"]]
    tmp_df_filtered.columns = ["Id", "PhysicianID", "ServiceStartDate", "PatientID", "PrimaryDiagnosisCodeID"]

    tmp_df_filtered = tmp_df_filtered.drop_duplicates()

    revisit_counts = tmp_df_filtered.groupby("PhysicianID").size()

    revisit_counts = revisit_counts.compute()
    revisit_same_diagnosis_other_doctor_df = revisit_counts.reset_index(name="size_revisit_same_diagnosis_other_doctor")

    revisit_same_diagnosis_other_doctor_df["PhysicianID"] = revisit_same_diagnosis_other_doctor_df[
        "PhysicianID"].astype(str)
    result_df = result_df.merge(revisit_same_diagnosis_other_doctor_df, how="left", on="PhysicianID")

    return result_df


def get_percentage_doctor_primary_diagnosis(df, result_df):
    needed_columns = ["PhysicianID", "PrimaryDiagnosisCodeID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["PhysicianID", "PrimaryDiagnosisCodeID"]).size()
    tmp_df = tmp_df.groupby(level=1, group_keys=False).apply(lambda x: x / float(x.sum())).reset_index(name="Percentage_PrimaryDiagnosisCodeID")
    tmp_df = tmp_df[["PhysicianID", "Percentage_PrimaryDiagnosisCodeID"]]

    percentage_doctor_primary_diagnosis_df = tmp_df.groupby("PhysicianID").sum().reset_index()
    percentage_doctor_primary_diagnosis_df["PhysicianID"] = percentage_doctor_primary_diagnosis_df["PhysicianID"].astype(str)
    result_df = result_df.merge(percentage_doctor_primary_diagnosis_df, how="left", on="PhysicianID")
    return result_df


def get_percentage_doctor_rare_primary_diagnosis(df, result_df):
    needed_columns = ["PhysicianID", "PrimaryDiagnosisCodeID", "Rare_PrimaryDiagnosisCodeID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    sum_df = tmp_df[["PhysicianID", "Rare_PrimaryDiagnosisCodeID"]].groupby(["PhysicianID"])[
        "Rare_PrimaryDiagnosisCodeID"].sum().reset_index()
    tmp_df = tmp_df[["PhysicianID", "PrimaryDiagnosisCodeID"]].groupby(
        ["PhysicianID"]).count().reset_index()
    sum_df["PhysicianID"] = sum_df["PhysicianID"].astype("str")
    tmp_df["PhysicianID"] = tmp_df["PhysicianID"].astype("str")
    percentage_doctor_rare_primary_diagnosis_df = sum_df.merge(tmp_df, how="inner", on="PhysicianID")
    percentage_doctor_rare_primary_diagnosis_df["Percentage_Rare_PrimaryDiagnosisCodeID"] = \
        percentage_doctor_rare_primary_diagnosis_df["Rare_PrimaryDiagnosisCodeID"] / \
        percentage_doctor_rare_primary_diagnosis_df["PrimaryDiagnosisCodeID"].astype(int)

    percentage_doctor_rare_primary_diagnosis_df = percentage_doctor_rare_primary_diagnosis_df[["PhysicianID", "Percentage_Rare_PrimaryDiagnosisCodeID"]]
    percentage_doctor_rare_primary_diagnosis_df["PhysicianID"] = percentage_doctor_rare_primary_diagnosis_df["PhysicianID"].astype(str)
    result_df = result_df.merge(percentage_doctor_rare_primary_diagnosis_df, how="left", on="PhysicianID")
    return result_df


def get_percentage_physician_same_medication(df, result_df):
    needed_columns = ["PhysicianID", "ServiceID", "ServiceType"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = df[tmp_df["ServiceType"] == "medication"]
    tmp_df = tmp_df.groupby(["PhysicianID", "ServiceID"]).size().reset_index(name="size_ServiceCode")
    tmp_sum_df = tmp_df.groupby(["PhysicianID"])["size_ServiceCode"].sum().reset_index(
        name="sum_ServiceCode")
    tmp_max_df = tmp_df.groupby(["PhysicianID"])["size_ServiceCode"].max().reset_index(
        name="max_ServiceCode")
    tmp_df = tmp_sum_df.merge(tmp_max_df, how="inner", on="PhysicianID")

    tmp_df["Percentage_Physician_Same_Medication"] = tmp_df["max_ServiceCode"] / tmp_df[
        "sum_ServiceCode"]
    percentage_provider_same_medication_df = tmp_df[["PhysicianID", "Percentage_Physician_Same_Medication"]]

    percentage_provider_same_medication_df["PhysicianID"] = percentage_provider_same_medication_df["PhysicianID"].astype(str)
    result_df = result_df.merge(percentage_provider_same_medication_df, how="left", on="PhysicianID")
    return result_df


def get_percentage_provider_rare_medication(df, result_df):
    needed_columns = ["PhysicianID", "ServiceID", "Rare_ServiceID", "ServiceType"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = df[tmp_df["ServiceType"] == "medication"]
    sum_df = tmp_df[["PhysicianID", "Rare_ServiceID"]].groupby(["PhysicianID"])[
        "Rare_ServiceID"].sum().reset_index(name="sum_Rare_ServiceID")
    tmp_df = tmp_df[["PhysicianID", "ServiceID"]].groupby(["PhysicianID"]).count().reset_index()
    tmp_df.columns = ["PhysicianID", "count_ServiceID"]

    sum_df["PhysicianID"] = sum_df["PhysicianID"].astype("str")
    tmp_df["PhysicianID"] = tmp_df["PhysicianID"].astype("str")

    percentage_doctor_rare_service_code_df = sum_df.merge(tmp_df, how="inner", on="PhysicianID")
    percentage_doctor_rare_service_code_df["Percentage_Physician_Rare_Medication"] = \
        percentage_doctor_rare_service_code_df["sum_Rare_ServiceID"] / \
        percentage_doctor_rare_service_code_df["count_ServiceID"]
    percentage_doctor_rare_procedure_code_df = percentage_doctor_rare_service_code_df[
        ["PhysicianID", "Percentage_Physician_Rare_Medication"]]

    percentage_doctor_rare_procedure_code_df["PhysicianID"] = percentage_doctor_rare_procedure_code_df[
        "PhysicianID"].astype(str)
    result_df = result_df.merge(percentage_doctor_rare_procedure_code_df, how="left", on="PhysicianID")
    return result_df


def get_percentage_physician_same_procedure_description(df, result_df):
    needed_columns = ["PhysicianID", "ProcedureDescription"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["PhysicianID", "ProcedureDescription"]).size().reset_index(
        name="size_ServiceCode_description")
    tmp_sum_df = tmp_df.groupby(["PhysicianID"])["size_ServiceCode_description"].sum().reset_index(
        name="sum_ServiceCode_description")
    tmp_max_df = tmp_df.groupby(["PhysicianID"])["size_ServiceCode_description"].max().reset_index(
        name="max_ServiceCode_description")
    tmp_df = tmp_sum_df.merge(tmp_max_df, how="inner", on="PhysicianID")

    tmp_df["Percentage_Physician_Same_procedure_code_description"] = tmp_df["max_ServiceCode_description"] / \
                                                                     tmp_df["sum_ServiceCode_description"]
    percentage_provider_same_procedure_code_description_df = tmp_df[
        ["PhysicianID", "Percentage_Physician_Same_procedure_code_description"]]

    percentage_provider_same_procedure_code_description_df["PhysicianID"] = percentage_provider_same_procedure_code_description_df["PhysicianID"].astype(str)
    result_df = result_df.merge(percentage_provider_same_procedure_code_description_df, how="left", on="PhysicianID")
    return result_df


def get_percentage_physician_rare_procedure_description(df, result_df):
    needed_columns = ["PhysicianID", "ProcedureDescription", "Rare_ServiceID", "ServiceType"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    sum_df = tmp_df[["PhysicianID", "ProcedureDescription", "Rare_ServiceID"]].groupby(["PhysicianID", "ProcedureDescription"])[
        "Rare_ServiceID"].sum().reset_index(name="sum_Rare_ProcedureDescription")
    tmp_df = tmp_df[["PhysicianID", "ProcedureDescription"]].groupby(
        ["PhysicianID", "ProcedureDescription"]).size().reset_index(name="count_ProcedureDescription")
    sum_df["PhysicianID"] = sum_df["PhysicianID"].astype("str")
    tmp_df["PhysicianID"] = tmp_df["PhysicianID"].astype("str")
    percentage_doctor_rare_service_code_df = sum_df.merge(tmp_df, how="inner", on=["PhysicianID", "ProcedureDescription"])
    percentage_doctor_rare_service_code_df = percentage_doctor_rare_service_code_df.groupby(["PhysicianID"]).sum().reset_index()
    percentage_doctor_rare_service_code_df["Percentage_Physician_Rare_ProcedureDescription"] = \
        percentage_doctor_rare_service_code_df["sum_Rare_ProcedureDescription"] / \
        percentage_doctor_rare_service_code_df["count_ProcedureDescription"].astype(int)
    percentage_doctor_rare_procedure_code_df = percentage_doctor_rare_service_code_df[
        ["PhysicianID", "Percentage_Physician_Rare_ProcedureDescription"]]

    percentage_doctor_rare_procedure_code_df["PhysicianID"] = percentage_doctor_rare_procedure_code_df[
        "PhysicianID"].astype(str)
    result_df = result_df.merge(percentage_doctor_rare_procedure_code_df, how="left", on="PhysicianID")
    return result_df


def get_number_distinct_services(df, result_df):
    needed_columns = ["PhysicianID", "ServiceType"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["PhysicianID", "ServiceType"])["ServiceType"].count().reset_index(name="Count")

    ServiceType_list = np.unique(df["ServiceType"])
    for service in ServiceType_list:
        number_service_df = tmp_df[tmp_df["ServiceType"] == service][["PhysicianID", "Count"]]
        number_service_df = number_service_df[["PhysicianID", "Count"]]
        number_service_df.columns = ["PhysicianID", f"{service}_Count"]

        number_service_df["PhysicianID"] = number_service_df["PhysicianID"].astype(str)
        result_df = result_df.merge(number_service_df, how="left", on="PhysicianID")

    return result_df


def get_number_overall_services(df, result_df):
    needed_columns = ["PhysicianID", "ServiceType"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    number_services_df = tmp_df.groupby(["PhysicianID"]).size().reset_index(name="Count_services")
    number_services_df["PhysicianID"] = number_services_df["PhysicianID"].astype(str)
    result_df = result_df.merge(number_services_df, how="left", on="PhysicianID")
    return result_df


def get_number_costy_services(df, result_df):
    needed_columns = ["PhysicianID", "ServiceType", "outlier_unit_price"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df[tmp_df["ServiceType"] != "medication"]
    number_costy_services_df = tmp_df.groupby(["PhysicianID"])["outlier_unit_price"].sum().reset_index(
        name="total_outlier_services")

    number_costy_services_df["PhysicianID"] = number_costy_services_df["PhysicianID"].astype(str)
    result_df = result_df.merge(number_costy_services_df, how="left", on="PhysicianID")
    return result_df


def get_number_costy_drugs(df, result_df):
    needed_columns = ["PhysicianID", "ServiceType", "outlier_unit_price"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df[tmp_df["ServiceType"] == "medication"]
    number_costy_drugs_df = tmp_df.groupby(["PhysicianID", "ServiceType"])[
        "outlier_unit_price"].sum().reset_index(name="total_outlier_services_MEDICATION")
    number_costy_drugs_df = number_costy_drugs_df[
        ["PhysicianID", "total_outlier_services_MEDICATION"]]

    number_costy_drugs_df["PhysicianID"] = number_costy_drugs_df["PhysicianID"].astype(str)
    result_df = result_df.merge(number_costy_drugs_df, how="left", on="PhysicianID")
    return result_df


def get_average_services_patient(df, result_df):
    needed_columns = ["PhysicianID", "PatientID", "ServiceType"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["PhysicianID", "PatientID"])["ServiceType"].count().reset_index(
        name="total_patient_services")
    average_services_patient_df = tmp_df.groupby(["PhysicianID"])["total_patient_services"].mean().reset_index(
        name="average_patient_services")

    average_services_patient_df["PhysicianID"] = average_services_patient_df["PhysicianID"].astype(str)
    result_df = result_df.merge(average_services_patient_df, how="left", on="PhysicianID")
    return result_df


def chapter_range_comparison(df_chapter, chapter_range):
    try:
        chapter_range_parts = chapter_range.split('-')
        part1 = chapter_range_parts[0].strip()
        part2 = chapter_range_parts[1].strip()

        if not df_chapter[1:].isdigit():
            return False

        chapter_letter = df_chapter[0]
        chapter_number = int(df_chapter[1:])

        part1_letter = part1[0]
        part1_number = int(part1[1:])
        part2_letter = part2[0]
        part2_number = int(part2[1:])

        if chapter_letter == part1_letter and chapter_number >= part1_number:
            return True
        elif chapter_letter == part2_letter and chapter_number <= part2_number:
            return True
        elif part1_letter < chapter_letter < part2_letter:
            return True

        return False
    except (IndexError, ValueError):
        return False


def get_icd10_range(df, result_df):
    needed_columns = ["PhysicianID", "Cahpter_substr"]

    if not all(col in df.columns for col in needed_columns):
        return result_df

    df_dask = dd.from_pandas(df, npartitions=max(1, len(df) // 10000))

    tmp_df = df_dask[needed_columns]
    tmp_df = tmp_df.astype(str)

    icd10_range = [
        "A00-B99", "C00-D49", "D50-D89", "E00-E89", "F01-F99", "G00-G99",
        "H00-H59", "H60-H95", "I00-I99", "J00-J99", "K00-K95", "L00-L99",
        "M00-M99", "N00-N99", "O00-O9A", "P00-P96", "Q00-Q99", "R00-R99",
        "S00-T88", "V00-Y99", "Z00-Z99"
    ]

    tmp_df = tmp_df.assign(_merge_key=1)

    icd10_range_df = pd.DataFrame(icd10_range, columns=["ICD code range"])
    icd10_range_df['_merge_key'] = 1
    icd10_range_dd = dd.from_pandas(icd10_range_df, npartitions=1)

    cross_joined = tmp_df.merge(icd10_range_dd, on='_merge_key', how='inner')
    cross_joined = cross_joined.drop('_merge_key', axis=1)

    cross_joined = cross_joined.assign(
        in_range=cross_joined.apply(
            lambda row: chapter_range_comparison(row['Cahpter_substr'], row['ICD code range']),
            axis=1,
            meta=('in_range', 'bool')
        )
    )

    matched_df = cross_joined[cross_joined['in_range']]
    matched_df = matched_df.drop('in_range', axis=1)

    matched_count = matched_df.shape[0].compute()

    if matched_count == 0:
        for range_code in icd10_range:
            result_df[range_code] = 0
        return result_df

    matched_computed = matched_df.compute()
    icd10_range_result = pd.crosstab(
        matched_computed['PhysicianID'],
        matched_computed['ICD code range']
    ).reset_index()

    icd10_range_result['PhysicianID'] = icd10_range_result['PhysicianID'].astype(str)
    result_df['PhysicianID'] = result_df['PhysicianID'].astype(str)

    icd10_range_result = icd10_range_result.drop_duplicates(subset=['PhysicianID'], keep='first')

    result_df = result_df.merge(
        icd10_range_result,
        how='left',
        on='PhysicianID'
    )

    for col in icd10_range_result.columns:
        if col != 'PhysicianID':
            result_df[col] = result_df[col].fillna(0)

    return result_df


def get_percentage_unlisted_codes(df, result_df):
    needed_columns = ["PhysicianID", "is_unlisted_code"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["PhysicianID", "is_unlisted_code"]).size()
    tmp_df = tmp_df.groupby(level=0, group_keys=False).apply(lambda x: x / float(x.sum())).reset_index(
        name="percentage_unlisted_code")
    percentage_unlisted_codes_df = tmp_df[tmp_df["is_unlisted_code"] == 1]
    percentage_unlisted_codes_df = percentage_unlisted_codes_df[["PhysicianID", "percentage_unlisted_code"]]

    percentage_unlisted_codes_df["PhysicianID"] = percentage_unlisted_codes_df["PhysicianID"].astype(str)
    result_df = result_df.merge(percentage_unlisted_codes_df, how="left", on="PhysicianID")
    return result_df


def get_average_claims_patient(df, result_df):
    needed_columns = ["PhysicianID", "PatientID", "ClaimID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["PhysicianID", "PatientID", "ClaimID"]).size().reset_index(
        name="size_patient_claim")
    average_claims_patient_df = tmp_df.groupby(["PhysicianID"])["size_patient_claim"].mean().reset_index(
        name="mean_patient_claim")

    average_claims_patient_df["PhysicianID"] = average_claims_patient_df["PhysicianID"].astype(str)
    result_df = result_df.merge(average_claims_patient_df, how="left", on="PhysicianID")
    return result_df


def get_max_claims_patient(df, result_df):
    needed_columns = ["PhysicianID", "PatientID", "ClaimID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["PhysicianID", "PatientID", "ClaimID"]).size().reset_index(
        name="size_patient_claim")
    max_claims_patient_df = tmp_df.groupby(["PhysicianID"])["size_patient_claim"].max().reset_index(
        name="max_patient_claim")

    max_claims_patient_df["PhysicianID"] = max_claims_patient_df["PhysicianID"].astype(str)
    result_df = result_df.merge(max_claims_patient_df, how="left", on="PhysicianID")
    return result_df


def get_min_claims_patient(df, result_df):
    needed_columns = ["PhysicianID", "PatientID", "ClaimID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["PhysicianID", "PatientID", "ClaimID"]).size().reset_index(
        name="size_patient_claim")
    min_claims_patient_df = tmp_df.groupby(["PhysicianID"])["size_patient_claim"].min().reset_index(
        name="min_patient_claim")

    min_claims_patient_df["PhysicianID"] = min_claims_patient_df["PhysicianID"].astype(str)
    result_df = result_df.merge(min_claims_patient_df, how="left", on="PhysicianID")
    return result_df


def get_average_diagnosis_claims(df, result_df):
    needed_columns = ["PhysicianID", "ClaimID", "Count_All_Diagnosis"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["PhysicianID", "ClaimID"])["Count_All_Diagnosis"].sum().reset_index(
        name="sum_claim_diagnosis")
    average_diagnosis_claims_df = tmp_df.groupby(["PhysicianID"])["sum_claim_diagnosis"].mean().reset_index(
        name="mean_claim_diagnosis")

    average_diagnosis_claims_df["PhysicianID"] = average_diagnosis_claims_df["PhysicianID"].astype(str)
    result_df = result_df.merge(average_diagnosis_claims_df, how="left", on="PhysicianID")
    return result_df


def get_max_diagnosis_claims(df, result_df):
    needed_columns = ["PhysicianID", "ClaimID", "Count_All_Diagnosis"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["PhysicianID", "ClaimID"])["Count_All_Diagnosis"].sum().reset_index(
        name="sum_claim_diagnosis")
    max_diagnosis_claims_df = tmp_df.groupby(["PhysicianID"])["sum_claim_diagnosis"].max().reset_index(
        name="max_claim_diagnosis")

    max_diagnosis_claims_df["PhysicianID"] = max_diagnosis_claims_df["PhysicianID"].astype(str)
    result_df = result_df.merge(max_diagnosis_claims_df, how="left", on="PhysicianID")
    return result_df


def get_min_diagnosis_claims(df, result_df):
    needed_columns = ["PhysicianID", "ClaimID", "Count_All_Diagnosis"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["PhysicianID", "ClaimID"])["Count_All_Diagnosis"].sum().reset_index(
        name="sum_claim_diagnosis")
    min_diagnosis_claims_df = tmp_df.groupby(["PhysicianID"])["sum_claim_diagnosis"].min().reset_index(
        name="min_claim_diagnosis")

    min_diagnosis_claims_df["PhysicianID"] = min_diagnosis_claims_df["PhysicianID"].astype(str)
    result_df = result_df.merge(min_diagnosis_claims_df, how="left", on="PhysicianID")
    return result_df


def get_average_consultation_day(df, result_df):
    needed_columns = ["PhysicianID", "ServiceType", "ServiceStartDate"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df[tmp_df["ServiceType"] == "consultation"]
    tmp_df = tmp_df.groupby(["PhysicianID", "ServiceStartDate"])["ServiceType"].count().reset_index(
        name="Count_Cons_Day")
    average_consultation_day_df = tmp_df.groupby(["PhysicianID"])["Count_Cons_Day"].mean().reset_index(
        name="mean_CONSULTATION_Day")

    average_consultation_day_df["PhysicianID"] = average_consultation_day_df["PhysicianID"].astype(str)
    result_df = result_df.merge(average_consultation_day_df, how="left", on="PhysicianID")
    return result_df


def get_max_consultation_day(df, result_df):
    needed_columns = ["PhysicianID", "ServiceType", "ServiceStartDate"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df[tmp_df["ServiceType"] == "consultation"]
    tmp_df = tmp_df.groupby(["PhysicianID", "ServiceStartDate"])["ServiceType"].count().reset_index(
        name="Count_Cons_Day")
    max_consultation_day_df = tmp_df.groupby(["PhysicianID"])["Count_Cons_Day"].max().reset_index(
        name="max_CONSULTATION_Day")

    max_consultation_day_df["PhysicianID"] = max_consultation_day_df["PhysicianID"].astype(str)
    result_df = result_df.merge(max_consultation_day_df, how="left", on="PhysicianID")
    return result_df


def get_min_consultation_day(df, result_df):
    needed_columns = ["PhysicianID", "ServiceType", "ServiceStartDate"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df[tmp_df["ServiceType"] == "consultation"]
    tmp_df = tmp_df.groupby(["PhysicianID", "ServiceStartDate"])["ServiceType"].count().reset_index(
        name="Count_Cons_Day")
    min_consultation_day_df = tmp_df.groupby(["PhysicianID"])["Count_Cons_Day"].min().reset_index(
        name="min_CONSULTATION_Day")

    min_consultation_day_df["PhysicianID"] = min_consultation_day_df["PhysicianID"].astype(str)
    result_df = result_df.merge(min_consultation_day_df, how="left", on="PhysicianID")
    return result_df


def get_number_controlled_medicine(df, result_df):
    needed_columns = ["PhysicianID", "Product Control"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df[tmp_df["Product Control"] == "Controlled"]
    tmp_df = tmp_df.groupby(["PhysicianID", "Product Control"]).size().reset_index(name="num_controlled_drug")
    number_controlled_medicine_df = tmp_df[["PhysicianID", "num_controlled_drug"]]

    number_controlled_medicine_df["PhysicianID"] = number_controlled_medicine_df["PhysicianID"].astype(str)
    result_df = result_df.merge(number_controlled_medicine_df, how="left", on="PhysicianID")
    return result_df


def get_drug_manufacturer(df, result_df):
    needed_columns = ["PhysicianID", "MANUFACTURER"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["PhysicianID", "MANUFACTURER"]).size().reset_index(name="num_drug_MANUFACTURER")
    drug_manufacturer_df = pd.pivot_table(tmp_df, values='num_drug_MANUFACTURER', index=['PhysicianID'],
                                          columns=['MANUFACTURER'], aggfunc=np.sum, fill_value=0)
    drug_manufacturer_df.columns = [f"MANUFACTURER_{x}" for x in drug_manufacturer_df.columns]
    drug_columns = drug_manufacturer_df.columns
    drug_manufacturer_df = drug_manufacturer_df.reset_index()
    drug_manufacturer_df["max"] = drug_manufacturer_df[drug_columns].max(axis=1)
    drug_manufacturer_df["same_drug_MANUFACTURER_percent"] = drug_manufacturer_df[drug_columns].sum(axis=1)
    drug_manufacturer_df["same_drug_MANUFACTURER_percent"] = drug_manufacturer_df["max"] / drug_manufacturer_df[
        "same_drug_MANUFACTURER_percent"]
    drug_manufacturer_df = drug_manufacturer_df[["PhysicianID", "same_drug_MANUFACTURER_percent"]]
    drug_manufacturer_df["PhysicianID"] = drug_manufacturer_df["PhysicianID"].astype(str)
    result_df = result_df.merge(drug_manufacturer_df, how="left", on="PhysicianID")
    return result_df


@profile
def generate_doctor_features(df, output_directory):
    if "PhysicianID" not in df.columns:
        return None, []

    result_df = pd.DataFrame(df["PhysicianID"].drop_duplicates())
    result_df["PhysicianID"] = result_df["PhysicianID"].astype(str)

    result_df = get_number_activities(df, result_df)
    result_df = get_number_providers_for_doctor(df, result_df)
    result_df = get_average_of_activities_per_day(df, result_df)
    result_df = get_average_of_activities_per_week(df, result_df)
    result_df = get_total_of_activities_per_month(df, result_df)
    result_df = get_average_of_patient_per_day(df, result_df)
    result_df = get_average_of_patient_per_week(df, result_df)
    result_df = get_total_of_patient_per_month(df, result_df)
    result_df = get_std_number_patients_per_month(df, result_df)
    result_df = get_mode_number_patients_per_month(df, result_df)
    result_df = get_skew_number_patients_per_month(df, result_df)
    result_df = get_kurtosis_number_patients_per_month(df, result_df)
    result_df = get_males_females_ratio(df, result_df)
    result_df = get_ratio_new_old_patients_df(df, result_df)
    result_df = get_number_patients_each_week(df, result_df)
    result_df = get_number_patients_seasonality(df, result_df)
    result_df = get_number_revisit_24h_same_diagnosis_month(df, result_df)
    result_df = get_number_revisit_48h_same_diagnosis_month(df, result_df)
    result_df = get_revisit_same_diagnosis_other_doctor(df, result_df)
    result_df = get_percentage_doctor_primary_diagnosis(df, result_df)
    result_df = get_percentage_doctor_rare_primary_diagnosis(df, result_df)
    result_df = get_percentage_physician_same_medication(df, result_df)
    result_df = get_percentage_provider_rare_medication(df, result_df)
    result_df = get_percentage_physician_same_procedure_description(df, result_df)
    result_df = get_percentage_physician_rare_procedure_description(df, result_df)
    result_df = get_number_distinct_services(df, result_df)
    result_df = get_number_overall_services(df, result_df)
    result_df = get_number_costy_services(df, result_df)
    result_df = get_number_costy_drugs(df, result_df)
    result_df = get_average_services_patient(df, result_df)
    result_df = get_icd10_range(df, result_df)
    result_df = get_percentage_unlisted_codes(df, result_df)
    result_df = get_average_claims_patient(df, result_df)
    result_df = get_max_claims_patient(df, result_df)
    result_df = get_min_claims_patient(df, result_df)
    result_df = get_average_diagnosis_claims(df, result_df)
    result_df = get_max_diagnosis_claims(df, result_df)
    result_df = get_min_diagnosis_claims(df, result_df)
    result_df = get_average_consultation_day(df, result_df)
    result_df = get_max_consultation_day(df, result_df)
    result_df = get_min_consultation_day(df, result_df)
    result_df = get_number_controlled_medicine(df, result_df)
    result_df = get_drug_manufacturer(df, result_df)

    result_df = result_df.fillna(0)

    feature_cols = list(result_df.columns)
    feature_cols.remove("PhysicianID")
    result_df.drop(result_df[feature_cols].std()[(result_df[feature_cols].std() == 0)].index, axis=1, inplace=True)
    feature_cols = list(result_df.columns)
    feature_cols.remove("PhysicianID")

    # result_df.to_parquet(os.path.join(output_directory, "doctor_outpatient_features.parquet"), index=False)

    return result_df, feature_cols
