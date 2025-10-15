import pandas as pd
import numpy as np
from src.utils.resources_utils import profile
import dask.dataframe as dd


def get_number_number_activities(df, result_df):
    needed_columns = ["ProviderID", "BenefitCode"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["ProviderID"])["BenefitCode"].count().reset_index(name="number_activities")
    number_activities_code_df = tmp_df[["ProviderID", "number_activities"]]

    number_activities_code_df["ProviderID"] = number_activities_code_df["ProviderID"].astype(str)
    number_activities_code_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(number_activities_code_df, how="left", on="ProviderID")
    return result_df


def get_number_practitioner_license(df, result_df):
    needed_columns = ["ProviderID", "PhysicianID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    number_doctors_provider_df = tmp_df.groupby(["ProviderID"])["PhysicianID"].nunique().reset_index(
        name="count_Practitioner_License")

    number_doctors_provider_df = number_doctors_provider_df[["ProviderID", "count_Practitioner_License"]]
    number_doctors_provider_df["ProviderID"] = number_doctors_provider_df["ProviderID"].astype(str)
    number_doctors_provider_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(number_doctors_provider_df, how="left", on="ProviderID")
    return result_df


def get_avg_patient_day(df, result_df):
    needed_columns = ["ProviderID", "PatientID", "service_day_in_year"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["ProviderID", "service_day_in_year"])["PatientID"].nunique().reset_index(
        name="count_service_day_in_year")
    avg_number_patients_day_df = tmp_df.groupby(["ProviderID"])["count_service_day_in_year"].agg(**{
        "Avg_Number_patient_Day": np.mean
    }).reset_index()

    avg_number_patients_day_df["ProviderID"] = avg_number_patients_day_df["ProviderID"].astype(str)
    avg_number_patients_day_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(avg_number_patients_day_df, how="left", on="ProviderID")
    return result_df


def get_avg_patient_week(df, result_df):
    needed_columns = ["ProviderID", "PatientID", "service_week_in_year"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["ProviderID", "service_week_in_year"])["PatientID"].nunique().reset_index(
        name="count_service_week_in_year")
    avg_number_patients_week_df = tmp_df.groupby(["ProviderID"])["count_service_week_in_year"].agg(**{
        "Avg_Number_patient_week": np.mean
    }).reset_index()

    avg_number_patients_week_df["ProviderID"] = avg_number_patients_week_df["ProviderID"].astype(str)
    avg_number_patients_week_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(avg_number_patients_week_df, how="left", on="ProviderID")
    return result_df


def get_avg_patient_month(df, result_df):
    needed_columns = ["ProviderID", "PatientID", "service_month"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["ProviderID", "service_month"])["PatientID"].nunique().reset_index(
        name="count_service_month_in_year")
    avg_number_patients_month_df = tmp_df.groupby(["ProviderID"])["count_service_month_in_year"].agg(**{
        "Avg_Number_patient_month": np.mean,
        "Total_Number_patient_month": np.sum,
    }).reset_index()

    avg_number_patients_month_df["ProviderID"] = avg_number_patients_month_df["ProviderID"].astype(str)
    avg_number_patients_month_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(avg_number_patients_month_df, how="left", on="ProviderID")
    return result_df


def get_number_patients_1st_weekend_month(df, result_df):
    needed_columns = ["ProviderID", "PatientID", "is_weekend", "service_week_in_month"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    mask = ((tmp_df["service_week_in_month"] == 1) & (tmp_df["is_weekend"] == 1))
    tmp_df = tmp_df[mask]
    number_patients_1st_weekend_month_df = tmp_df.groupby(["ProviderID"])["PatientID"].nunique().reset_index(
        name="count_patient_1St_WeekEnd_Month")

    number_patients_1st_weekend_month_df["ProviderID"] = number_patients_1st_weekend_month_df["ProviderID"].astype(str)
    number_patients_1st_weekend_month_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(number_patients_1st_weekend_month_df, how="left", on="ProviderID")
    return result_df


def get_number_patients_2nd_weekend_month(df, result_df):
    needed_columns = ["ProviderID", "PatientID", "is_weekend", "service_week_in_month"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    mask = ((tmp_df["service_week_in_month"] == 2) & (tmp_df["is_weekend"] == 1))
    tmp_df = tmp_df[mask]
    number_patients_2nd_weekend_month_df = tmp_df.groupby(["ProviderID"])["PatientID"].nunique().reset_index(
        name="count_patient_2nd_WeekEnd_Month")

    number_patients_2nd_weekend_month_df["ProviderID"] = number_patients_2nd_weekend_month_df["ProviderID"].astype(str)
    number_patients_2nd_weekend_month_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(number_patients_2nd_weekend_month_df, how="left", on="ProviderID")
    return result_df


def get_number_patients_3rd_weekend_month(df, result_df):
    needed_columns = ["ProviderID", "PatientID", "is_weekend", "service_week_in_month"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    mask = ((tmp_df["service_week_in_month"] == 3) & (tmp_df["is_weekend"] == 1))
    tmp_df = tmp_df[mask]
    number_patients_3rd_weekend_month_df = tmp_df.groupby(["ProviderID"])["PatientID"].nunique().reset_index(
        name="count_patient_3rd_WeekEnd_Month")

    number_patients_3rd_weekend_month_df["ProviderID"] = number_patients_3rd_weekend_month_df["ProviderID"].astype(str)
    number_patients_3rd_weekend_month_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(number_patients_3rd_weekend_month_df, how="left", on="ProviderID")
    return result_df


def get_number_patients_4th_weekend_month(df, result_df):
    needed_columns = ["ProviderID", "PatientID", "is_weekend", "service_week_in_month"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    mask = ((tmp_df["service_week_in_month"] == 4) & (tmp_df["is_weekend"] == 1))
    tmp_df = tmp_df[mask]
    number_patients_4th_weekend_month_df = tmp_df.groupby(["ProviderID"])["PatientID"].nunique().reset_index(
        name="count_patient_4th_WeekEnd_Month")

    number_patients_4th_weekend_month_df["ProviderID"] = number_patients_4th_weekend_month_df["ProviderID"].astype(str)
    number_patients_4th_weekend_month_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(number_patients_4th_weekend_month_df, how="left", on="ProviderID")
    return result_df


def get_number_patients_holiday(df, result_df):
    needed_columns = ["ProviderID", "PatientID", "is_holiday"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    mask = (tmp_df["is_holiday"] == 1)
    tmp_df = tmp_df[mask]
    number_patients_holiday_df = tmp_df.groupby(["ProviderID"])["PatientID"].nunique().reset_index(name="count_patient_holiday")

    number_patients_holiday_df["ProviderID"] = number_patients_holiday_df["ProviderID"].astype(str)
    number_patients_holiday_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(number_patients_holiday_df, how="left", on="ProviderID")
    return result_df


def get_number_revisit_24h_same_diagnosis(df, result_df):
    needed_columns = ["ProviderID", "ServiceStartDate", "PatientID", "PrimaryDiagnosisCodeID", "ClaimID"] # ,"service_month"]]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["ProviderID", "ServiceStartDate", "PatientID", "PrimaryDiagnosisCodeID"])[
        "ClaimID"].nunique().reset_index(name="size_revisit_24h_same_diagnosis")
    tmp_df = tmp_df[tmp_df["size_revisit_24h_same_diagnosis"] >= 2]

    number_revisit_24h_same_diagnosis_df = tmp_df.groupby(["ProviderID"])["size_revisit_24h_same_diagnosis"].sum().reset_index()
    number_revisit_24h_same_diagnosis_df["ProviderID"] = number_revisit_24h_same_diagnosis_df["ProviderID"].astype(str)
    number_revisit_24h_same_diagnosis_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(number_revisit_24h_same_diagnosis_df, how="left", on="ProviderID")
    return result_df


def get_number_revisit_48h_same_diagnosis(df, result_df):
    needed_columns = [
        "ProviderID",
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
        left_on=['ServiceStartDate', 'ProviderID', 'PatientID', 'PrimaryDiagnosisCodeID'],
        right_on=['ServiceStartDate_next_day', 'ProviderID', 'PatientID', 'PrimaryDiagnosisCodeID'],
        suffixes=('_left', '_right'),
        how='inner'
    )

    grouped = joined_df.groupby([
        'ProviderID',
        'ServiceStartDate_next_day_right',
        'ServiceStartDate_next_day_left',
        'PatientID',
        'PrimaryDiagnosisCodeID'
    ])['ClaimID_left'].nunique().reset_index()

    provider_agg = grouped.groupby('ProviderID')['ClaimID_left'].sum().reset_index()
    provider_agg = provider_agg.rename(columns={'ClaimID_left': 'size_revisit_48h_same_diagnosis'})

    provider_summary = provider_agg.compute()

    if len(provider_summary) == 0:
        result_df['size_revisit_48h_same_diagnosis'] = 0
        return result_df

    provider_summary['ProviderID'] = provider_summary['ProviderID'].astype(str)
    result_df['ProviderID'] = result_df['ProviderID'].astype(str)

    provider_summary = provider_summary.drop_duplicates(subset=['ProviderID'], keep='first')

    result_df = result_df.merge(
        provider_summary,
        how='left',
        on='ProviderID'
    )

    result_df['size_revisit_48h_same_diagnosis'] = result_df['size_revisit_48h_same_diagnosis'].fillna(0)

    return result_df


def get_dist_revisits_primary_diagnosis_doctor_other_facility(df, result_df):
    needed_columns = ["PatientID", "PrimaryDiagnosisCodeID", "ProviderID", "PhysicianID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df[tmp_df.duplicated(subset=["PatientID", "PrimaryDiagnosisCodeID", "PhysicianID"])]
    tmp_df = tmp_df[~tmp_df.duplicated(subset=["ProviderID"])]
    tmp_df = tmp_df.groupby(["PatientID", "ProviderID", "PhysicianID"])[
        "PrimaryDiagnosisCodeID"].count().reset_index(name="count")
    dist_revisits_primary_diagnosis_doctor_other_facility_df = tmp_df.groupby(["ProviderID"])["count"].agg(
        **{"max_Dist_ReVisits_Primary_Diagnosis_Doctor_Other_Facility": np.max,
           "min_Dist_ReVisits_Primary_Diagnosis_Doctor_Other_Facility": np.min,
           "count_Dist_ReVisits_Primary_Diagnosis_Doctor_Other_Facility": np.sum,
           "mean_Dist_ReVisits_Primary_Diagnosis_Doctor_Other_Facility": np.mean,
           "std_Dist_ReVisits_Primary_Diagnosis_Doctor_Other_Facility": np.std,
           "mode_Dist_ReVisits_Primary_Diagnosis_Doctor_Other_Facility": lambda x: pd.Series.mode(x)[0],
           "kutrosis_Dist_ReVisits_Primary_Diagnosis_Doctor_Other_Facility": pd.Series.kurtosis,
           "skew_Dist_ReVisits_Primary_Diagnosis_Doctor_Other_Facility": pd.Series.skew
           }).reset_index()

    dist_revisits_primary_diagnosis_doctor_other_facility_df["ProviderID"] = dist_revisits_primary_diagnosis_doctor_other_facility_df["ProviderID"].astype(str)
    dist_revisits_primary_diagnosis_doctor_other_facility_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(dist_revisits_primary_diagnosis_doctor_other_facility_df, how="left", on="ProviderID")
    return result_df


def get_dist_revisit_same_diagnosis_other_doctor_same_facility(df, result_df):
    needed_columns = ["PatientID", "PrimaryDiagnosisCodeID", "ProviderID", "PhysicianID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df[tmp_df.duplicated(subset=["PatientID", "PrimaryDiagnosisCodeID", "ProviderID"])]
    tmp_df = tmp_df[~tmp_df.duplicated(subset=["PhysicianID"])]

    tmp_df = tmp_df.groupby(["PatientID", "ProviderID", "PhysicianID"])[
        "PrimaryDiagnosisCodeID"].count().reset_index(name="count")
    dist_revisit_same_diagnosis_other_doctor_same_facility_df = tmp_df.groupby(["ProviderID"])["count"].agg(
        **{"max_Dist_Revisit_Same_Diagnosis_Other_Doctor_Same_Facility": np.max,
           "min_Dist_Revisit_Same_Diagnosis_Other_Doctor_Same_Facility": np.min,
           "count_Dist_Revisit_Same_Diagnosis_Other_Doctor_Same_Facility": np.sum,
           "mean_Dist_Revisit_Same_Diagnosis_Other_Doctor_Same_Facility": np.mean,
           "std_Dist_Revisit_Same_Diagnosis_Other_Doctor_Same_Facility": np.std,
           "mode_Dist_Revisit_Same_Diagnosis_Other_Doctor_Same_Facility": lambda x: pd.Series.mode(x)[0],
           "kutrosis_Dist_Revisit_Same_Diagnosis_Other_Doctor_Same_Facility": pd.Series.kurtosis,
           "skew_Dist_Revisit_Same_Diagnosis_Other_Doctor_Same_Facility": pd.Series.skew
           }).reset_index()

    dist_revisit_same_diagnosis_other_doctor_same_facility_df["ProviderID"] = dist_revisit_same_diagnosis_other_doctor_same_facility_df["ProviderID"].astype(str)
    dist_revisit_same_diagnosis_other_doctor_same_facility_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(dist_revisit_same_diagnosis_other_doctor_same_facility_df, how="left", on="ProviderID")
    return result_df


def get_dist_revisits_primary_diagnosis_other_doctor_other_facility(df, result_df):
    needed_columns = ["PatientID", "ClaimID", "PrimaryDiagnosisCodeID", "ProviderID", "PhysicianID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df[tmp_df.duplicated(subset=["PatientID", "PrimaryDiagnosisCodeID"])]
    tmp_df = tmp_df[~tmp_df.duplicated(subset=["ProviderID", "PhysicianID"])]

    tmp_df = tmp_df.groupby(["PatientID", "ClaimID", "ProviderID", "PhysicianID"])[
        "PrimaryDiagnosisCodeID"].count().reset_index(name="count")
    dist_revisits_primary_diagnosis_other_doctor_other_facility_df = tmp_df.groupby(["ProviderID"])["count"].agg(
        **{"max_Dist_ReVisits_Primary_Diagnosis_Other_Doctor_Other_Facility": np.max,
           "min_Dist_ReVisits_Primary_Diagnosis_Other_Doctor_Other_Facility": np.min,
           "count_Dist_ReVisits_Primary_Diagnosis_Other_Doctor_Other_Facility": np.sum,
           "mean_Dist_ReVisits_Primary_Diagnosis_Other_Doctor_Other_Facility": np.mean,
           "std_Dist_ReVisits_Primary_Diagnosis_Other_Doctor_Other_Facility": np.std,
           "mode_Dist_ReVisits_Primary_Diagnosis_Other_Doctor_Other_Facility": lambda x: pd.Series.mode(x)[0],
           "kutrosis_Dist_ReVisits_Primary_Diagnosis_Other_Doctor_Other_Facility": pd.Series.kurtosis,
           "skew_Dist_ReVisits_Primary_Diagnosis_Other_Doctor_Other_Facility": pd.Series.skew
           }).reset_index()

    dist_revisits_primary_diagnosis_other_doctor_other_facility_df["ProviderID"] = dist_revisits_primary_diagnosis_other_doctor_other_facility_df["ProviderID"].astype(str)
    dist_revisits_primary_diagnosis_other_doctor_other_facility_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(dist_revisits_primary_diagnosis_other_doctor_other_facility_df, how="left", on="ProviderID")
    return result_df


def get_percentage_provider_same_diagnosis(df, result_df):
    needed_columns = ["ProviderID", "PrimaryDiagnosisCodeID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["ProviderID", "PrimaryDiagnosisCodeID"]).size().reset_index(
        name="size_Provider_Same_Diagnosis")
    tmp_sum_df = tmp_df.groupby(["ProviderID"])["size_Provider_Same_Diagnosis"].sum().reset_index(
        name="sum_Provider_Same_Diagnosis")
    tmp_max_df = tmp_df.groupby(["ProviderID"])["size_Provider_Same_Diagnosis"].max().reset_index(
        name="max_Provider_Same_Diagnosis")
    tmp_df = tmp_sum_df.merge(tmp_max_df, how="inner", on="ProviderID")
    tmp_df["Percentage_Provider_Same_Diagnosis"] = tmp_df["max_Provider_Same_Diagnosis"] / tmp_df[
        "sum_Provider_Same_Diagnosis"]

    percentage_provider_same_diagnosis_df = tmp_df[["ProviderID", "Percentage_Provider_Same_Diagnosis"]]
    percentage_provider_same_diagnosis_df["ProviderID"] = percentage_provider_same_diagnosis_df["ProviderID"].astype(str)
    percentage_provider_same_diagnosis_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(percentage_provider_same_diagnosis_df, how="left", on="ProviderID")
    return result_df


def get_percentage_doctor_rare_primary_diagnosis(df, result_df):
    needed_columns = ["ProviderID", "PrimaryDiagnosisCodeID", "Rare_PrimaryDiagnosisCodeID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_sum_df = tmp_df[["ProviderID", "Rare_PrimaryDiagnosisCodeID"]].groupby(["ProviderID"])[
        "Rare_PrimaryDiagnosisCodeID"].sum().reset_index()
    tmp_df = tmp_df[["ProviderID", "PrimaryDiagnosisCodeID"]].groupby(["ProviderID"]).count().reset_index()
    tmp_sum_df["ProviderID"] = tmp_sum_df["ProviderID"].astype("str")
    tmp_df["ProviderID"] = tmp_df["ProviderID"].astype("str")
    percentage_doctor_rare_primary_diagnosis_df = tmp_sum_df.merge(tmp_df, how="inner", on="ProviderID")
    percentage_doctor_rare_primary_diagnosis_df["Percentage_Rare_PrimaryDiagnosisCodeID"] = percentage_doctor_rare_primary_diagnosis_df["Rare_PrimaryDiagnosisCodeID"] / \
                                                                                              percentage_doctor_rare_primary_diagnosis_df["PrimaryDiagnosisCodeID"].astype(int)
    percentage_doctor_rare_primary_diagnosis_df = percentage_doctor_rare_primary_diagnosis_df[["ProviderID", "Percentage_Rare_PrimaryDiagnosisCodeID"]]
    percentage_doctor_rare_primary_diagnosis_df["ProviderID"] = percentage_doctor_rare_primary_diagnosis_df["ProviderID"].astype(str)
    percentage_doctor_rare_primary_diagnosis_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(percentage_doctor_rare_primary_diagnosis_df, how="left", on="ProviderID")
    return result_df


def get_percentage_provider_same_secondary_diagnosis(df, result_df):
    needed_columns = ["ProviderID", "SecondaryDiagnosisID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["ProviderID", "SecondaryDiagnosisID"]).size().reset_index(
        name="size_Provider_Same_Diagnosis")
    tmp_sum_df = tmp_df.groupby(["ProviderID"])["size_Provider_Same_Diagnosis"].sum().reset_index(
        name="sum_Provider_Same_Secondry_Diagnosis")
    tmp_max_df = tmp_df.groupby(["ProviderID"])["size_Provider_Same_Diagnosis"].max().reset_index(
        name="max_Provider_Same_Secondry_Diagnosis")
    tmp_df = tmp_sum_df.merge(tmp_max_df, how="inner", on="ProviderID")
    tmp_df["Percentage_Provider_Same_Secondary_Diagnosis"] = tmp_df["max_Provider_Same_Secondry_Diagnosis"] / tmp_df[
        "sum_Provider_Same_Secondry_Diagnosis"]
    percentage_provider_same_secondary_diagnosis_df = tmp_df[
        ["ProviderID", "Percentage_Provider_Same_Secondary_Diagnosis"]]

    percentage_provider_same_secondary_diagnosis_df["ProviderID"] = percentage_provider_same_secondary_diagnosis_df["ProviderID"].astype(str)
    percentage_provider_same_secondary_diagnosis_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(percentage_provider_same_secondary_diagnosis_df, how="left", on="ProviderID")
    return result_df


def get_percentage_provider_same_medication(df, result_df):
    needed_columns = ["ProviderID", "ServiceID", "ServiceType"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = df[tmp_df["ServiceType"] == "medication"]
    tmp_df = tmp_df.groupby(["ProviderID", "ServiceID"]).size().reset_index(name="size_ServiceCode")
    tmp_sum_df = tmp_df.groupby(["ProviderID"])["size_ServiceCode"].sum().reset_index(
        name="sum_ServiceCode")
    tmp_max_df = tmp_df.groupby(["ProviderID"])["size_ServiceCode"].max().reset_index(
        name="max_ServiceCode")
    tmp_df = tmp_sum_df.merge(tmp_max_df, how="inner", on="ProviderID")

    tmp_df["Percentage_Provider_Same_medication"] = tmp_df["max_ServiceCode"] / tmp_df["sum_ServiceCode"]
    percentage_provider_same_medication_df = tmp_df[["ProviderID", "Percentage_Provider_Same_medication"]]

    percentage_provider_same_medication_df["ProviderID"] = percentage_provider_same_medication_df["ProviderID"].astype(str)
    percentage_provider_same_medication_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(percentage_provider_same_medication_df, how="left", on="ProviderID")
    return result_df


def get_percentage_provider_rare_medication(df, result_df):
    needed_columns = ["ProviderID", "ServiceID", "Rare_ServiceID", "ServiceType"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = df[tmp_df["ServiceType"] == "medication"]
    sum_df = tmp_df[["ProviderID", "Rare_ServiceID"]].groupby(["ProviderID"])[
        "Rare_ServiceID"].sum().reset_index(names="sum_Rare_ServiceID")
    tmp_df = tmp_df[["ProviderID", "ServiceID"]].groupby(
        ["ProviderID"]).count().reset_index(names="count_ServiceID")
    sum_df["ProviderID"] = sum_df["ProviderID"].astype("str")
    tmp_df["ProviderID"] = tmp_df["ProviderID"].astype("str")
    percentage_doctor_rare_service_code_df = sum_df.merge(tmp_df, how="inner", on="ProviderID")
    percentage_doctor_rare_service_code_df["Percentage_Rare_medication"] = \
        percentage_doctor_rare_service_code_df["sum_Rare_ServiceID"] / \
        percentage_doctor_rare_service_code_df["count_ServiceID"].astype(int)
    percentage_doctor_rare_procedure_code_df = percentage_doctor_rare_service_code_df[
        ["ProviderID", "Percentage_Rare_medication"]]

    percentage_doctor_rare_procedure_code_df["ProviderID"] = percentage_doctor_rare_procedure_code_df["ProviderID"].astype(str)
    percentage_doctor_rare_procedure_code_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(percentage_doctor_rare_procedure_code_df, how="left", on="ProviderID")
    return result_df


def get_percentage_provider_same_procedure_code(df, result_df):
    needed_columns = ["ProviderID", "ServiceID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["ProviderID", "ServiceID"]).size().reset_index(name="size_ServiceCode")
    tmp_sum_df = tmp_df.groupby(["ProviderID"])["size_ServiceCode"].sum().reset_index(
        name="sum_ServiceCode")
    tmp_max_df = tmp_df.groupby(["ProviderID"])["size_ServiceCode"].max().reset_index(
        name="max_ServiceCode")
    tmp_df = tmp_sum_df.merge(tmp_max_df, how="inner", on="ProviderID")

    tmp_df["Percentage_Provider_Same_procedure_code"] = tmp_df["max_ServiceCode"] / tmp_df[
        "sum_ServiceCode"]
    percentage_provider_same_procedure_code_df = tmp_df[["ProviderID", "Percentage_Provider_Same_procedure_code"]]

    percentage_provider_same_procedure_code_df["ProviderID"] = percentage_provider_same_procedure_code_df["ProviderID"].astype(str)
    percentage_provider_same_procedure_code_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(percentage_provider_same_procedure_code_df, how="left", on="ProviderID")
    return result_df


def get_percentage_provider_same_procedure_description(df, result_df):
    needed_columns = ["ProviderID", "ProcedureDescription"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["ProviderID", "ProcedureDescription"]).size().reset_index(
        name="size_ServiceCode_description")
    tmp_sum_df = tmp_df.groupby(["ProviderID"])["size_ServiceCode_description"].sum().reset_index(
        name="sum_ServiceCode_description")
    tmp_max_df = tmp_df.groupby(["ProviderID"])["size_ServiceCode_description"].max().reset_index(
        name="max_ServiceCode_description")
    tmp_df = tmp_sum_df.merge(tmp_max_df, how="inner", on="ProviderID")

    tmp_df["Percentage_Provider_Same_procedure_code_description"] = tmp_df["max_ServiceCode_description"] / \
                                                                 tmp_df["sum_ServiceCode_description"]
    percentage_provider_same_procedure_code_description_df = tmp_df[
        ["ProviderID", "Percentage_Provider_Same_procedure_code_description"]]

    percentage_provider_same_procedure_code_description_df["ProviderID"] = percentage_provider_same_procedure_code_description_df["ProviderID"].astype(str)
    percentage_provider_same_procedure_code_description_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(percentage_provider_same_procedure_code_description_df, how="left", on="ProviderID")
    return result_df


def get_dist_patient_length_stay(df, result_df):
    needed_columns = ["ProviderID", "PatientID", "ClaimID", "LengthofStay"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["ProviderID", "PatientID", "ClaimID"])[
        "LengthofStay"].max().reset_index(name="max_length_stay")

    dist_patient_length_stay_df = tmp_df.groupby(["ProviderID"])["max_length_stay"].agg(
        **{"min_length_stay": np.max,
           "max_length_stay": np.min,
           "average_length_stay": np.mean,
           "std_length_stay": np.std,
           }).reset_index()

    dist_patient_length_stay_df["ProviderID"] = dist_patient_length_stay_df["ProviderID"].astype(str)
    dist_patient_length_stay_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(dist_patient_length_stay_df, how="left", on="ProviderID")
    return result_df


def get_service_type_counts(df, result_df):
    needed_columns = ["ProviderID", "ServiceType"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["ProviderID", "ServiceType"])["ServiceType"].count().reset_index(name="Count")
    number_services = tmp_df.groupby(["ProviderID"])["ServiceType"].count().reset_index(name="Count")
    number_services.columns = ["ProviderID", "Count_Service"]

    number_services["ProviderID"] = number_services["ProviderID"].astype(str)
    number_services.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(number_services, how="left", on="ProviderID")

    del number_services

    ServiceType_list = np.unique(df["ServiceType"])
    for service in ServiceType_list:
        number_service_df = tmp_df[tmp_df["ServiceType"] == service][["ProviderID", "Count"]]
        number_service_df = number_service_df[["ProviderID", "Count"]]
        number_service_df.columns = ["ProviderID", f"{service}_Count"]

        number_service_df["ProviderID"] = number_service_df["ProviderID"].astype(str)
        number_service_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
        result_df = result_df.merge(number_service_df, how="left", on="ProviderID")

    return result_df


def get_number_costy_drug_services(df, result_df):
    needed_columns = ["ProviderID", "ServiceType", "outlier_unit_price"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df[tmp_df["ServiceType"] == "medication"]

    number_costy_services_drugs_df = tmp_df.groupby(["ProviderID", "ServiceType"])[
        "outlier_unit_price"].sum().reset_index(name="total_outlier_services_medication")

    number_costy_services_drugs_df = number_costy_services_drugs_df[["ProviderID", "total_outlier_services_medication"]]
    number_costy_services_drugs_df["ProviderID"] = number_costy_services_drugs_df["ProviderID"].astype(str)
    number_costy_services_drugs_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(number_costy_services_drugs_df, how="left", on="ProviderID")
    return result_df


def get_number_costy_non_drug_services(df, result_df):
    needed_columns = ["ProviderID", "ServiceType", "outlier_unit_price"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df[tmp_df["ServiceType"] != "medication"]

    number_costy_services_df = tmp_df.groupby(["ProviderID"])[
        "outlier_unit_price"].sum().reset_index(name="total_outlier_services")

    number_costy_services_df = number_costy_services_df[["ProviderID", "total_outlier_services"]]
    number_costy_services_df["ProviderID"] = number_costy_services_df["ProviderID"].astype(str)
    number_costy_services_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(number_costy_services_df, how="left", on="ProviderID")
    return result_df


def get_average_patient_services(df, result_df):
    needed_columns = ["ProviderID", "ServiceType", "PatientID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df[tmp_df["ServiceType"] != "medication"]

    tmp_df = tmp_df.groupby(["ProviderID", "PatientID"])["ServiceType"].count().reset_index(name="total_patient_services")
    avg_patient_services_df = tmp_df.groupby(["ProviderID"])["total_patient_services"].mean().reset_index(
        name="Avg_patient_services")

    avg_patient_services_df["ProviderID"] = avg_patient_services_df["ProviderID"].astype(str)
    avg_patient_services_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(avg_patient_services_df, how="left", on="ProviderID")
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
    needed_columns = ["ProviderID", "Cahpter_substr"]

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
        matched_computed['ProviderID'],
        matched_computed['ICD code range']
    ).reset_index()

    icd10_range_result['ProviderID'] = icd10_range_result['ProviderID'].astype(str)
    result_df['ProviderID'] = result_df['ProviderID'].astype(str)

    icd10_range_result = icd10_range_result.drop_duplicates(subset=['ProviderID'], keep='first')

    result_df = result_df.merge(
        icd10_range_result,
        how='left',
        on='ProviderID'
    )

    for col in icd10_range_result.columns:
        if col != 'ProviderID':
            result_df[col] = result_df[col].fillna(0)

    return result_df


def get_percentage_unlisted_codes(df, result_df):
    needed_columns = ["ProviderID", "is_unlisted_code"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["ProviderID", "is_unlisted_code"]).size()

    tmp_df = tmp_df.groupby(level=0, group_keys=False).apply(lambda x: x / float(x.sum())).reset_index(name="percentage_unlisted_code")
    percentage_unlisted_codes_df = tmp_df[tmp_df["is_unlisted_code"] == 1]
    percentage_unlisted_codes_df = percentage_unlisted_codes_df[["ProviderID", "percentage_unlisted_code"]]

    percentage_unlisted_codes_df["ProviderID"] = percentage_unlisted_codes_df["ProviderID"].astype("str")
    percentage_unlisted_codes_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(percentage_unlisted_codes_df, how="left", on="ProviderID")
    return result_df


def get_dist_claims_patient(df, result_df):
    needed_columns = ["ProviderID", "PatientID", "ClaimID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["ProviderID", "PatientID"])["ClaimID"].count().reset_index(
        name="count_claim_reference")
    dist_claims_patient_df = tmp_df.groupby(["ProviderID"])["count_claim_reference"].agg(
        **{"max_Dist_CLAIMS_PATIENT": np.max,
           "min_Dist_CLAIMS_PATIENT": np.min,
           "mean_Dist_CLAIMS_PATIENT": np.mean
           }).reset_index()

    dist_claims_patient_df["ProviderID"] = dist_claims_patient_df["ProviderID"].astype("str")
    dist_claims_patient_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(dist_claims_patient_df, how="left", on="ProviderID")
    return result_df


def get_dist_claims_diagnosis(df, result_df):
    needed_columns = ["ProviderID", "ClaimID", "Count_All_Diagnosis"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["ProviderID", "ClaimID"])["Count_All_Diagnosis"].max().reset_index(
        name="count_claim_reference")
    dist_claims_diagnosis_df = tmp_df.groupby(["ProviderID"])["count_claim_reference"].agg(
        **{"max_Dist_CLAIMS_DIAGNOSIS": np.max,
           "min_Dist_CLAIMS_DIAGNOSIS": np.min,
           "mean_Dist_CLAIMS_DIAGNOSIS": np.mean
           }).reset_index()

    dist_claims_diagnosis_df["ProviderID"] = dist_claims_diagnosis_df["ProviderID"].astype("str")
    dist_claims_diagnosis_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(dist_claims_diagnosis_df, how="left", on="ProviderID")
    return result_df


def get_dist_consultation_day(df, result_df):
    needed_columns = ["ProviderID", "ServiceType", "ServiceStartDate"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df[tmp_df["ServiceType"] != "consultation"]

    tmp_df = tmp_df.groupby(["ProviderID", "ServiceStartDate"])["ServiceType"].count().reset_index(name="count_services_day")
    dist_consultation_day_df = tmp_df.groupby(["ProviderID"])["count_services_day"].agg(
        **{"max_Dist_CONSULTATIONS_DAY": np.max,
           "min_Dist_CONSULTATIONS_DAY": np.min,
           "mean_Dist_CONSULTATIONS_DAY": np.mean
           }).reset_index()

    dist_consultation_day_df["ProviderID"] = dist_consultation_day_df["ProviderID"].astype("str")
    dist_consultation_day_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(dist_consultation_day_df, how="left", on="ProviderID")
    return result_df


def get_number_controlled_medicine(df, result_df):
    needed_columns = ["ProviderID", "Product Control"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df[tmp_df["Product Control"] == "Controlled"]

    tmp_df = tmp_df.groupby(["ProviderID", "Product Control"]).size().reset_index(name="num_controlled_drug")
    number_controlled_medicine_df = tmp_df[["ProviderID", "num_controlled_drug"]]

    number_controlled_medicine_df["ProviderID"] = number_controlled_medicine_df["ProviderID"].astype("str")
    number_controlled_medicine_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(number_controlled_medicine_df, how="left", on="ProviderID")
    return result_df


def get_drug_manufacturer(df, result_df):
    needed_columns = ["ProviderID", "MANUFACTURER"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["ProviderID", "MANUFACTURER"]).size().reset_index(name="num_drug_MANUFACTURER")
    drug_manufacturer_df_df = pd.pivot_table(tmp_df, values='num_drug_MANUFACTURER', index=['ProviderID'],
                                             columns=['MANUFACTURER'], aggfunc=np.sum, fill_value=0)

    drug_manufacturer_df_df.columns = [f"MANUFACTURER_{x}" for x in drug_manufacturer_df_df.columns]
    drug_columns = drug_manufacturer_df_df.columns
    drug_manufacturer_df_df = drug_manufacturer_df_df.reset_index()

    drug_manufacturer_df_df["max"] = drug_manufacturer_df_df[drug_columns].max(axis=1)
    drug_manufacturer_df_df["same_drug_MANUFACTURER_percent"] = drug_manufacturer_df_df[drug_columns].sum(axis=1)
    drug_manufacturer_df_df["same_drug_MANUFACTURER_percent"] = drug_manufacturer_df_df["max"] / \
                                                                drug_manufacturer_df_df[
                                                                    "same_drug_MANUFACTURER_percent"]
    drug_manufacturer_df_df = drug_manufacturer_df_df[["ProviderID", "same_drug_MANUFACTURER_percent"]]

    drug_manufacturer_df_df["ProviderID"] = drug_manufacturer_df_df["ProviderID"].astype(str)
    drug_manufacturer_df_df.drop_duplicates(subset=["ProviderID"], inplace=True, keep="first")
    result_df = result_df.merge(drug_manufacturer_df_df, how="left", on="ProviderID")
    return result_df

@profile
def generate_provider_features(df, output_directory):
    if "ProviderID" not in df.columns:
        return None, []

    result_df = pd.DataFrame(df["ProviderID"].drop_duplicates())
    result_df["ProviderID"] = result_df["ProviderID"].astype(str)

    result_df = get_number_number_activities(df, result_df)
    result_df = get_number_practitioner_license(df, result_df)
    result_df = get_avg_patient_day(df, result_df)
    result_df = get_avg_patient_week(df, result_df)
    result_df = get_avg_patient_month(df, result_df)
    result_df = get_number_patients_1st_weekend_month(df, result_df)
    result_df = get_number_patients_2nd_weekend_month(df, result_df)
    result_df = get_number_patients_3rd_weekend_month(df, result_df)
    result_df = get_number_patients_4th_weekend_month(df, result_df)
    result_df = get_number_patients_holiday(df, result_df)
    result_df = get_number_revisit_24h_same_diagnosis(df, result_df)
    result_df = get_number_revisit_48h_same_diagnosis(df, result_df)
    # result_df = get_dist_revisits_primary_diagnosis_doctor_other_facility(df, result_df)
    # result_df = get_dist_revisit_same_diagnosis_other_doctor_same_facility(df, result_df)
    # result_df = get_dist_revisits_primary_diagnosis_other_doctor_other_facility(df, result_df)
    result_df = get_percentage_provider_same_diagnosis(df, result_df)
    result_df = get_percentage_doctor_rare_primary_diagnosis(df, result_df)
    result_df = get_percentage_provider_same_secondary_diagnosis(df, result_df)
    result_df = get_percentage_provider_same_medication(df, result_df)
    result_df = get_percentage_provider_same_procedure_code(df, result_df)
    result_df = get_percentage_provider_same_procedure_description(df, result_df)
    result_df = get_dist_patient_length_stay(df, result_df)
    result_df = get_service_type_counts(df, result_df)
    result_df = get_number_costy_drug_services(df, result_df)
    result_df = get_number_costy_non_drug_services(df, result_df)
    result_df = get_average_patient_services(df, result_df)
    result_df = get_icd10_range(df, result_df)
    result_df = get_percentage_unlisted_codes(df, result_df)
    result_df = get_dist_claims_patient(df, result_df)
    result_df = get_dist_claims_diagnosis(df, result_df)
    result_df = get_dist_consultation_day(df, result_df)
    result_df = get_number_controlled_medicine(df, result_df)
    result_df = get_drug_manufacturer(df, result_df)

    result_df = result_df.fillna(0)

    feature_cols = list(result_df.columns)
    feature_cols.remove("ProviderID")
    result_df.drop(result_df[feature_cols].std()[(result_df[feature_cols].std() == 0)].index, axis=1, inplace=True)
    feature_cols = list(result_df.columns)
    feature_cols.remove("ProviderID")

    # result_df.to_parquet(os.path.join(output_directory, "provider_features.parquet"), index=False)

    return result_df, feature_cols
