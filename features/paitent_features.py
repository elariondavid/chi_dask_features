import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from src.utils.resources_utils import profile
import dask.dataframe as dd


def get_gender(df, result_df):
    needed_columns = ["PatientID", "Gender"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]
    tmp_df = tmp_df.groupby(["PatientID"])["Gender"].first().reset_index(name="Gender")
    gender_df = tmp_df[["PatientID", "Gender"]]

    gender_df["PatientID"] = gender_df["PatientID"].astype(str)
    gender_df.drop_duplicates(subset=["PatientID"], inplace=True, keep="first")
    result_df = result_df.merge(gender_df, how="left", on="PatientID")
    return result_df


def get_age(df, result_df):
    needed_columns = ["PatientID", "Age"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["PatientID"])["Age"].max().reset_index(name="Age")
    age_df = tmp_df[["PatientID", "Age"]]

    age_df["PatientID"] = age_df["PatientID"].astype(str)
    age_df.drop_duplicates(subset=["PatientID"], inplace=True, keep="first")
    result_df = result_df.merge(age_df, how="left", on="PatientID")
    return result_df


def get_dist_doctors_patient_visited_week(df, result_df):
    needed_columns = ["PatientID", "PhysicianID", "year_week_number"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df_size = tmp_df.groupby(["PatientID", "PhysicianID"])["year_week_number"].count().reset_index(
        name="count")
    dist_doctors_patient_visited_week_df = tmp_df_size.groupby(["PatientID"])["count"].agg(
        **{"max_Dist_Doctors_Patient_Visited_Week": np.max,
           "min_Dist_Doctors_Patient_Visited_Week": np.min,
           "count_Dist_Doctors_Patient_Visited_Week": np.sum,
           "mean_Dist_Doctors_Patient_Visited_Week": np.mean,
           "std_Dist_Doctors_Patient_Visited_Week": np.std,
           "mode_Dist_Doctors_Patient_Visited_Week": lambda x: pd.Series.mode(x)[0],
           "kutrosis_Dist_Doctors_Patient_Visited_Week": pd.Series.kurtosis,
           "skew_Dist_Doctors_Patient_Visited_Week": pd.Series.skew
           }).reset_index()

    dist_doctors_patient_visited_week_df["PatientID"] = dist_doctors_patient_visited_week_df["PatientID"].astype(str)
    dist_doctors_patient_visited_week_df.drop_duplicates(subset=["PatientID"], inplace=True, keep="first")
    result_df = result_df.merge(dist_doctors_patient_visited_week_df, how="left", on="PatientID")
    return result_df


def get_dist_doctors_patient_visited_month(df, result_df):
    needed_columns = ["PatientID", "PhysicianID", "service_month"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df_size = tmp_df.groupby(["PatientID", "PhysicianID"])["service_month"].count().reset_index(
        name="count")
    get_dist_doctors_patient_visited_month_df = tmp_df_size.groupby(["PatientID"])["count"].agg(
        **{"max_Dist_Doctors_Patient_Visited_Month": np.max,
           "min_Dist_Doctors_Patient_Visited_Month": np.min,
           "count_Dist_Doctors_Patient_Visited_Month": np.sum,
           "mean_Dist_Doctors_Patient_Visited_Month": np.mean,
           "std_Dist_Doctors_Patient_Visited_Month": np.std,
           "mode_Dist_Doctors_Patient_Visited_Month": lambda x: pd.Series.mode(x)[0],
           "kutrosis_Dist_Doctors_Patient_Visited_Month": pd.Series.kurtosis,
           "skew_Dist_Doctors_Patient_Visited_Month": pd.Series.skew
           }).reset_index()

    get_dist_doctors_patient_visited_month_df["PatientID"] = get_dist_doctors_patient_visited_month_df["PatientID"].astype(str)
    get_dist_doctors_patient_visited_month_df.drop_duplicates(subset=["PatientID"], inplace=True, keep="first")
    result_df = result_df.merge(get_dist_doctors_patient_visited_month_df, how="left", on="PatientID")
    return result_df


def get_number_patient_visit_weekend(df, result_df):
    needed_columns = ["PatientID", "is_weekend", "ClaimID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df[tmp_df["is_weekend"] == 1]
    number_patient_visit_weekend_df = tmp_df.groupby(["PatientID"])["ClaimID"].count().reset_index(
        name="Number_Patient_Visit_Weekend")

    number_patient_visit_weekend_df["PatientID"] = number_patient_visit_weekend_df["PatientID"].astype(str)
    number_patient_visit_weekend_df.drop_duplicates(subset=["PatientID"], inplace=True, keep="first")
    result_df = result_df.merge(number_patient_visit_weekend_df, how="left", on="PatientID")
    return result_df


def get_dist_revisits_primary_diagnosis(df, result_df):
    needed_columns = ["PatientID", "ClaimID", "PrimaryDiagnosisCodeID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df[tmp_df.duplicated(subset=["PatientID", "PrimaryDiagnosisCodeID"])]
    tmp_df = tmp_df.groupby(["PatientID", "ClaimID"])["PrimaryDiagnosisCodeID"].count().reset_index(
        name="count")
    dist_revisits_primary_diagnosis_df = tmp_df.groupby(["PatientID"])["count"].agg(
        **{"max_Dist_ReVisits_Primary_Diagnosis": np.max,
           "min_Dist_ReVisits_Primary_Diagnosis": np.min,
           "count_Dist_ReVisits_Primary_Diagnosis": np.sum,
           "mean_Dist_ReVisits_Primary_Diagnosis": np.mean,
           "std_Dist_ReVisits_Primary_Diagnosis": np.std,
           "mode_Dist_ReVisits_Primary_Diagnosis": lambda x: pd.Series.mode(x)[0],
           "kutrosis_Dist_ReVisits_Primary_Diagnosis": pd.Series.kurtosis,
           "skew_Dist_ReVisits_Primary_Diagnosis": pd.Series.skew
           }).reset_index()

    dist_revisits_primary_diagnosis_df["PatientID"] = dist_revisits_primary_diagnosis_df["PatientID"].astype(str)
    dist_revisits_primary_diagnosis_df.drop_duplicates(subset=["PatientID"], inplace=True, keep="first")
    result_df = result_df.merge(dist_revisits_primary_diagnosis_df, how="left", on="PatientID")
    return result_df


def get_dist_revisits_primary_diagnosis_same_doctor_same_facility(df, result_df):
    needed_columns = ["PatientID", "ClaimID", "PrimaryDiagnosisCodeID", "ProviderID", "PhysicianID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df[
        tmp_df.duplicated(subset=["PatientID", "PrimaryDiagnosisCodeID", "ProviderID", "PhysicianID"])]
    tmp_df = tmp_df.groupby(["PatientID", "ClaimID", "ProviderID", "PhysicianID"])[
        "PrimaryDiagnosisCodeID"].count().reset_index(name="count")
    dist_revisits_primary_diagnosis_same_doctor_same_facility_df = tmp_df.groupby(["PatientID"])["count"].agg(
        **{"max_Dist_ReVisits_Primary_Diagnosis_Same_Doctor_Same_Facility": np.max,
           "min_Dist_ReVisits_Primary_Diagnosis_Same_Doctor_Same_Facility": np.min,
           "count_Dist_ReVisits_Primary_Diagnosis_Same_Doctor_Same_Facility": np.sum,
           "mean_Dist_ReVisits_Primary_Diagnosis_Same_Doctor_Same_Facility": np.mean,
           "std_Dist_ReVisits_Primary_Diagnosis_Same_Doctor_Same_Facility": np.std,
           "mode_Dist_ReVisits_Primary_Diagnosis_Same_Doctor_Same_Facility": lambda x: pd.Series.mode(x)[0],
           "kutrosis_Dist_ReVisits_Primary_Diagnosis_Same_Doctor_Same_Facility": pd.Series.kurtosis,
           "skew_Dist_ReVisits_Primary_Diagnosis_Same_Doctor_Same_Facility": pd.Series.skew
           }).reset_index()

    dist_revisits_primary_diagnosis_same_doctor_same_facility_df["PatientID"] = dist_revisits_primary_diagnosis_same_doctor_same_facility_df["PatientID"].astype(str)
    dist_revisits_primary_diagnosis_same_doctor_same_facility_df.drop_duplicates(subset=["PatientID"], inplace=True, keep="first")
    result_df = result_df.merge(dist_revisits_primary_diagnosis_same_doctor_same_facility_df, how="left", on="PatientID")
    return result_df


def get_dist_revisits_primary_diagnosis_same_doctor_other_facility(df, result_df):
    needed_columns = ["PatientID", "ClaimID", "PrimaryDiagnosisCodeID", "ProviderID", "PhysicianID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df[tmp_df.duplicated(subset=["PatientID", "PrimaryDiagnosisCodeID", "PhysicianID"])]
    tmp_df = tmp_df[~tmp_df.duplicated(subset=["ProviderID"])]
    tmp_df = tmp_df.groupby(["PatientID", "ClaimID", "ProviderID", "PhysicianID"])[
        "PrimaryDiagnosisCodeID"].count().reset_index(name="count")
    dist_revisits_primary_diagnosis_same_doctor_other_facility_df = tmp_df.groupby(["PatientID"])["count"].agg(
        **{"max_Dist_ReVisits_Primary_Diagnosis_Same_Doctor_Other_Facility": np.max,
           "min_Dist_ReVisits_Primary_Diagnosis_Same_Doctor_Other_Facility": np.min,
           "count_Dist_ReVisits_Primary_Diagnosis_Same_Doctor_Other_Facility": np.sum,
           "mean_Dist_ReVisits_Primary_Diagnosis_Same_Doctor_Other_Facility": np.mean,
           "std_Dist_ReVisits_Primary_Diagnosis_Same_Doctor_Other_Facility": np.std,
           "mode_Dist_ReVisits_Primary_Diagnosis_Same_Doctor_Other_Facility": lambda x: pd.Series.mode(x)[0],
           "kutrosis_Dist_ReVisits_Primary_Diagnosis_Same_Doctor_Other_Facility": pd.Series.kurtosis,
           "skew_Dist_ReVisits_Primary_Diagnosis_Same_Doctor_Other_Facility": pd.Series.skew
           }).reset_index()

    dist_revisits_primary_diagnosis_same_doctor_other_facility_df["PatientID"] = dist_revisits_primary_diagnosis_same_doctor_other_facility_df["PatientID"].astype(str)
    dist_revisits_primary_diagnosis_same_doctor_other_facility_df.drop_duplicates(subset=["PatientID"], inplace=True, keep="first")
    result_df = result_df.merge(dist_revisits_primary_diagnosis_same_doctor_other_facility_df, how="left", on="PatientID")
    return result_df


def get_dist_revisits_primary_diagnosis_other_doctor_same_facility(df, result_df):
    needed_columns = ["PatientID", "ClaimID", "PrimaryDiagnosisCodeID", "ProviderID", "PhysicianID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df[tmp_df.duplicated(subset=["PatientID", "PrimaryDiagnosisCodeID", "ProviderID"])]
    tmp_df = tmp_df[~tmp_df.duplicated(subset=["PhysicianID"])]
    tmp_df = tmp_df.groupby(["PatientID", "ClaimID", "ProviderID", "PhysicianID"])[
        "PrimaryDiagnosisCodeID"].count().reset_index(name="count")
    dist_revisits_primary_diagnosis_other_doctor_same_facility_df = tmp_df.groupby(["PatientID"])["count"].agg(
        **{"max_Dist_ReVisits_Primary_Diagnosis_Other_Doctor_Same_Facility": np.max,
           "min_Dist_ReVisits_Primary_Diagnosis_Other_Doctor_Same_Facility": np.min,
           "count_Dist_ReVisits_Primary_Diagnosis_Other_Doctor_Same_Facility": np.sum,
           "mean_Dist_ReVisits_Primary_Diagnosis_Other_Doctor_Same_Facility": np.mean,
           "std_Dist_ReVisits_Primary_Diagnosis_Other_Doctor_Same_Facility": np.std,
           "mode_Dist_ReVisits_Primary_Diagnosis_Other_Doctor_Same_Facility": lambda x: pd.Series.mode(x)[0],
           "kutrosis_Dist_ReVisits_Primary_Diagnosis_Other_Doctor_Same_Facility": pd.Series.kurtosis,
           "skew_Dist_ReVisits_Primary_Diagnosis_Other_Doctor_Same_Facility": pd.Series.skew
           }).reset_index()

    dist_revisits_primary_diagnosis_other_doctor_same_facility_df["PatientID"] = dist_revisits_primary_diagnosis_other_doctor_same_facility_df["PatientID"].astype(str)
    dist_revisits_primary_diagnosis_other_doctor_same_facility_df.drop_duplicates(subset=["PatientID"], inplace=True, keep="first")
    result_df = result_df.merge(dist_revisits_primary_diagnosis_other_doctor_same_facility_df, how="left", on="PatientID")
    return result_df


def get_dist_revisits_primary_diagnosis_other_doctor_other_facility(df, result_df):
    needed_columns = ["PatientID", "ClaimID", "PrimaryDiagnosisCodeID", "ProviderID", "PhysicianID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df[tmp_df.duplicated(subset=["PatientID", "PrimaryDiagnosisCodeID"])]
    tmp_df = tmp_df[~tmp_df.duplicated(subset=["PhysicianID", "ProviderID"])]
    tmp_df = tmp_df.groupby(["PatientID", "ClaimID", "ProviderID", "PhysicianID"])[
        "PrimaryDiagnosisCodeID"].count().reset_index(name="count")
    dist_revisits_primary_diagnosis_other_doctor_other_facility_df = tmp_df.groupby(["PatientID"])["count"].agg(
        **{"max_Dist_ReVisits_Primary_Diagnosis_Other_Doctor_Other_Facility": np.max,
           "min_Dist_ReVisits_Primary_Diagnosis_Other_Doctor_Other_Facility": np.min,
           "count_Dist_ReVisits_Primary_Diagnosis_Other_Doctor_Other_Facility": np.sum,
           "mean_Dist_ReVisits_Primary_Diagnosis_Other_Doctor_Other_Facility": np.mean,
           "std_Dist_ReVisits_Primary_Diagnosis_Other_Doctor_Other_Facility": np.std,
           "mode_Dist_ReVisits_Primary_Diagnosis_Other_Doctor_Other_Facility": lambda x: pd.Series.mode(x)[0],
           "kutrosis_Dist_ReVisits_Primary_Diagnosis_Other_Doctor_Other_Facility": pd.Series.kurtosis,
           "skew_Dist_ReVisits_Primary_Diagnosis_Other_Doctor_Other_Facility": pd.Series.skew
           }).reset_index()

    dist_revisits_primary_diagnosis_other_doctor_other_facility_df["PatientID"] = dist_revisits_primary_diagnosis_other_doctor_other_facility_df["PatientID"].astype(str)
    dist_revisits_primary_diagnosis_other_doctor_other_facility_df.drop_duplicates(subset=["PatientID"], inplace=True, keep="first")
    result_df = result_df.merge(dist_revisits_primary_diagnosis_other_doctor_other_facility_df, how="left", on="PatientID")
    return result_df


def get_dist_providers_patient_visited_week(df, result_df):
    needed_columns = ["PatientID", "ProviderID", "year_week_number"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df_size = tmp_df.groupby(["PatientID", "ProviderID"])["year_week_number"].count().reset_index(name="count")
    dist_providers_patient_visited_week_df = tmp_df_size.groupby(["PatientID"])["count"].agg(
        **{"max_Dist_Providers_Patient_Visited_Week": np.max,
           "min_Dist_Providers_Patient_Visited_Week": np.min,
           "count_Dist_Providers_Patient_Visited_Week": np.sum,
           "mean_Dist_Providers_Patient_Visited_Week": np.mean,
           "std_Dist_Providers_Patient_Visited_Week": np.std,
           "mode_Dist_Providers_Patient_Visited_Week": lambda x: pd.Series.mode(x)[0],
           "kutrosis_Dist_Providers_Patient_Visited_Week": pd.Series.kurtosis,
           "skew_Dist_Providers_Patient_Visited_Week": pd.Series.skew
           }).reset_index()

    dist_providers_patient_visited_week_df["PatientID"] = dist_providers_patient_visited_week_df["PatientID"].astype(str)
    dist_providers_patient_visited_week_df.drop_duplicates(subset=["PatientID"], inplace=True, keep="first")
    result_df = result_df.merge(dist_providers_patient_visited_week_df, how="left", on="PatientID")
    return result_df


def get_dist_providers_patient_visited_month(df, result_df):
    needed_columns = ["PatientID", "ProviderID", "service_month"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df_size = tmp_df.groupby(["PatientID", "ProviderID"])["service_month"].count().reset_index(name="count")
    dist_providers_patient_visited_month_df = tmp_df_size.groupby(["PatientID"])["count"].agg(
        **{"max_Dist_Providers_Patient_Visited_Month": np.max,
           "min_Dist_Providers_Patient_Visited_Month": np.min,
           "count_Dist_Providers_Patient_Visited_Month": np.sum,
           "mean_Dist_Providers_Patient_Visited_Month": np.mean,
           "std_Dist_Providers_Patient_Visited_Month": np.std,
           "mode_Dist_Providers_Patient_Visited_Month": lambda x: pd.Series.mode(x)[0],
           "kutrosis_Dist_Providers_Patient_Visited_Month": pd.Series.kurtosis,
           "skew_Dist_Providers_Patient_Visited_Month": pd.Series.skew
           }).reset_index()

    dist_providers_patient_visited_month_df["PatientID"] = dist_providers_patient_visited_month_df["PatientID"].astype(str)
    dist_providers_patient_visited_month_df.drop_duplicates(subset=["PatientID"], inplace=True, keep="first")
    result_df = result_df.merge(dist_providers_patient_visited_month_df, how="left", on="PatientID")
    return result_df


def get_number_service_types(df, result_df):
    needed_columns = ["PatientID", "ServiceType"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["PatientID", "ServiceType"])["ServiceType"].count().reset_index(name="Count")
    number_services = tmp_df.groupby(["PatientID"])["ServiceType"].count().reset_index(name="Count")
    number_services.columns = ["PatientID", "Count_Service"]

    number_services["PatientID"] = number_services["PatientID"].astype(str)
    number_services.drop_duplicates(subset=["PatientID"], inplace=True, keep="first")
    result_df = result_df.merge(number_services, how="left", on="PatientID")

    del number_services

    ServiceType_list = np.unique(df["ServiceType"])
    for service in ServiceType_list:
        number_service_df = tmp_df[tmp_df["ServiceType"] == service][["PatientID", "Count"]]
        number_service_df = number_service_df[["PatientID", "Count"]]
        number_service_df.columns = ["PatientID", f"{service}_Count"]

        number_service_df["PatientID"] = number_service_df["PatientID"].astype(str)
        number_service_df.drop_duplicates(subset=["PatientID"], inplace=True, keep="first")
        result_df = result_df.merge(number_service_df, how="left", on="PatientID")

    return result_df


def get_number_unique_doctors_over_total_drugs(df, result_df):
    needed_columns = ["PatientID", "PhysicianID", "ServiceType"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df_1 = df[["PatientID", "PhysicianID"]]
    tmp_df_2 = df[["PatientID", "ServiceType"]]
    tmp_df_2 = tmp_df_2[tmp_df_2["ServiceType"] == "medication"]

    tmp_df_1 = tmp_df_1.groupby(["PatientID"])["PhysicianID"].nunique().reset_index(name="DOC_Count")

    tmp_df_2 = tmp_df_2.groupby(["PatientID", "ServiceType"]).size().reset_index(name="Count")
    tmp_df_2 = tmp_df_2.groupby(["PatientID"])["Count"].sum().reset_index(name="MDEQ_Count")

    tmp_df_1 = tmp_df_1.merge(tmp_df_2, how="left", on="PatientID")
    tmp_df_1["number_unique_doctors_over_total_drugs"] = tmp_df_1["DOC_Count"] / tmp_df_1["MDEQ_Count"]
    number_unique_doctors_over_total_drugs = tmp_df_1[["PatientID", "number_unique_doctors_over_total_drugs"]]

    number_unique_doctors_over_total_drugs["PatientID"] = number_unique_doctors_over_total_drugs["PatientID"].astype(str)
    number_unique_doctors_over_total_drugs.drop_duplicates(subset=["PatientID"], inplace=True, keep="first")
    result_df = result_df.merge(number_unique_doctors_over_total_drugs, how="left", on="PatientID")

    return result_df


def get_number_unique_provider_over_total_drugs(df, result_df):
    needed_columns = ["PatientID", "ProviderID", "ServiceType"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df_1 = df[["PatientID", "ProviderID"]]
    tmp_df_2 = df[["PatientID", "ServiceType"]]
    tmp_df_2 = tmp_df_2[tmp_df_2["ServiceType"] == "medication"]

    tmp_df_1 = tmp_df_1.groupby(["PatientID"])["ProviderID"].nunique().reset_index(name="Prov_Count")

    tmp_df_2 = tmp_df_2.groupby(["PatientID", "ServiceType"]).size().reset_index(name="Count")
    tmp_df_2 = tmp_df_2.groupby(["PatientID"])["Count"].sum().reset_index(name="MDEQ_Count")

    tmp_df_1 = tmp_df_1.merge(tmp_df_2, how="left", on="PatientID")
    tmp_df_1["number_unique_provider_over_total_drugs"] = tmp_df_1["Prov_Count"] / tmp_df_1["MDEQ_Count"]
    number_unique_provider_over_total_drugs_df = tmp_df_1[["PatientID", "number_unique_provider_over_total_drugs"]]

    number_unique_provider_over_total_drugs_df["PatientID"] = number_unique_provider_over_total_drugs_df["PatientID"].astype(str)
    number_unique_provider_over_total_drugs_df.drop_duplicates(subset=["PatientID"], inplace=True, keep="first")
    result_df = result_df.merge(number_unique_provider_over_total_drugs_df, how="left", on="PatientID")
    return result_df


def get_number_costy_services(df, result_df):
    needed_columns = ["PatientID", "outlier_unit_price", "ServiceType"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df[tmp_df["ServiceType"] != "medication"]

    number_costy_services_df = tmp_df.groupby(["PatientID"])["outlier_unit_price"].sum().reset_index(
        name="total_outlier_services")

    number_costy_services_df["PatientID"] = number_costy_services_df["PatientID"].astype(str)
    number_costy_services_df.drop_duplicates(subset=["PatientID"], inplace=True, keep="first")
    result_df = result_df.merge(number_costy_services_df, how="left", on="PatientID")
    return result_df


def get_number_costy_drugs(df, result_df):
    needed_columns = ["PatientID", "ServiceType", "outlier_unit_price"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df[tmp_df["ServiceType"] == "medication"]

    number_costy_services_drugs_df = tmp_df.groupby(["PatientID"])[
        "outlier_unit_price"].sum().reset_index(name="total_outlier_medication")

    number_costy_services_drugs_df["PatientID"] = number_costy_services_drugs_df["PatientID"].astype(str)
    number_costy_services_drugs_df.drop_duplicates(subset=["PatientID"], inplace=True, keep="first")
    result_df = result_df.merge(number_costy_services_drugs_df, how="left", on="PatientID")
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
    needed_columns = ["PatientID", "Cahpter_substr"]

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
        matched_computed['PatientID'],
        matched_computed['ICD code range']
    ).reset_index()

    icd10_range_result['PatientID'] = icd10_range_result['PatientID'].astype(str)
    result_df['PatientID'] = result_df['PatientID'].astype(str)

    icd10_range_result = icd10_range_result.drop_duplicates(subset=['PatientID'], keep='first')

    result_df = result_df.merge(
        icd10_range_result,
        how='left',
        on='PatientID'
    )

    for col in icd10_range_result.columns:
        if col != 'PatientID':
            result_df[col] = result_df[col].fillna(0)

    return result_df


def get_percentage_unlisted_codes(df, result_df):
    needed_columns = ["PatientID", "is_unlisted_code"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["PatientID", "is_unlisted_code"]).size()
    tmp_df = tmp_df.groupby(level=0, group_keys=False).apply(lambda x: x / float(x.sum())).reset_index(
        name="percentage_unlisted_code")
    percentage_unlisted_codes_df = tmp_df[tmp_df["is_unlisted_code"] == 1]
    percentage_unlisted_codes_df = percentage_unlisted_codes_df[["PatientID", "percentage_unlisted_code"]]
    percentage_unlisted_codes_df["PatientID"] = percentage_unlisted_codes_df["PatientID"].astype(str)
    percentage_unlisted_codes_df.drop_duplicates(subset=["PatientID"], inplace=True, keep="first")
    result_df = result_df.merge(percentage_unlisted_codes_df, how="left", on="PatientID")
    return result_df


def get_number_claims_patient(df, result_df):
    needed_columns = ["PatientID", "ClaimID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    number_claims_patient_df = tmp_df.groupby(["PatientID"])["ClaimID"].count().reset_index(
        name="Count_claim")
    number_claims_patient_df["PatientID"] = number_claims_patient_df["PatientID"].astype(str)
    number_claims_patient_df.drop_duplicates(subset=["PatientID"], inplace=True, keep="first")
    result_df = result_df.merge(number_claims_patient_df, how="left", on="PatientID")
    return result_df


def get_dist_diagnosis_claims(df, result_df):
    needed_columns = ["PatientID", "ClaimID", "PrimaryDiagnosisCodeID"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["PatientID", "ClaimID", "PrimaryDiagnosisCodeID"]).size().reset_index(
        name="count")
    dist_diagnosis_claims_df = tmp_df.groupby(["PatientID"])["count"].agg(**{"max_Dist_DIAGNOSES_CLAIM": np.max,
                                                                             "min_Dist_DIAGNOSES_CLAIM": np.min,
                                                                             "count_Dist_DIAGNOSES_CLAIM": np.sum,
                                                                             "mean_Dist_DIAGNOSES_CLAIM": np.mean,
                                                                             "std_Dist_DIAGNOSES_CLAIM": np.std,
                                                                             "mode_Dist_DIAGNOSES_CLAIM": lambda x: pd.Series.mode(x)[0],
                                                                             "kutrosis_Dist_DIAGNOSES_CLAIM": pd.Series.kurtosis,
                                                                             "skew_Dist_DIAGNOSES_CLAIM": pd.Series.skew
                                                                            }).reset_index()
    dist_diagnosis_claims_df["PatientID"] = dist_diagnosis_claims_df["PatientID"].astype(str)
    dist_diagnosis_claims_df.drop_duplicates(subset=["PatientID"], inplace=True, keep="first")
    result_df = result_df.merge(dist_diagnosis_claims_df, how="left", on="PatientID")
    return result_df


def get_dist_consultations_day(df, result_df):
    needed_columns = ["PatientID", "ServiceType", "ServiceStartDate"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df[tmp_df["ServiceType"] == "consultation"]

    tmp_df = tmp_df.groupby(["PatientID", "ServiceStartDate"]).size().reset_index(name="count")
    dist_consultations_day_df = tmp_df.groupby(["PatientID"])["count"].agg(**{"max_Dist_CONSULTATIONS_DAY": np.max,
                                                                              "min_Dist_CONSULTATIONS_DAY": np.min,
                                                                              "count_Dist_CONSULTATIONS_DAY": np.sum,
                                                                              "mean_Dist_CONSULTATIONS_DAY": np.mean,
                                                                              "std_Dist_CONSULTATIONS_DAY": np.std,
                                                                              "mode_Dist_CONSULTATIONS_DAY": lambda x:
                                                                              pd.Series.mode(x)[0],
                                                                              "kutrosis_Dist_CONSULTATIONS_DAY": pd.Series.kurtosis,
                                                                              "skew_Dist_CONSULTATIONS_DAY": pd.Series.skew
                                                                             }).reset_index()
    dist_consultations_day_df["PatientID"] = dist_consultations_day_df["PatientID"].astype(str)
    dist_consultations_day_df.drop_duplicates(subset=["PatientID"], inplace=True, keep="first")
    result_df = result_df.merge(dist_consultations_day_df, how="left", on="PatientID")
    return result_df


def get_number_controlled_medicine(df, result_df):
    needed_columns = ["PatientID", "Product Control"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df[tmp_df["Product Control"] == "Controlled"]
    tmp_df = tmp_df.groupby(["PatientID"]).size().reset_index(name="num_controlled_drug")
    number_controlled_medicine_df = tmp_df[["PatientID", "num_controlled_drug"]]

    number_controlled_medicine_df["PatientID"] = number_controlled_medicine_df["PatientID"].astype(str)
    number_controlled_medicine_df.drop_duplicates(subset=["PatientID"], inplace=True, keep="first")
    result_df = result_df.merge(number_controlled_medicine_df, how="left", on="PatientID")
    return result_df


def get_drug_manufacturer(df, result_df):
    needed_columns = ["PatientID", "MANUFACTURER"]
    if not all(item in list(df.columns) for item in needed_columns):
        return result_df

    tmp_df = df[needed_columns]

    tmp_df = tmp_df.groupby(["PatientID", "MANUFACTURER"]).size().reset_index(name="num_drug_MANUFACTURER")
    drug_manufacturer_df_df = pd.pivot_table(tmp_df, values='num_drug_MANUFACTURER', index=['PatientID'],
                                          columns=['MANUFACTURER'], aggfunc=np.sum, fill_value=0)

    drug_manufacturer_df_df.columns = [f"MANUFACTURER_{x}" for x in drug_manufacturer_df_df.columns]
    drug_columns = drug_manufacturer_df_df.columns
    drug_manufacturer_df_df = drug_manufacturer_df_df.reset_index()

    drug_manufacturer_df_df["max"] = drug_manufacturer_df_df[drug_columns].max(axis=1)
    drug_manufacturer_df_df["same_drug_MANUFACTURER_percent"] = drug_manufacturer_df_df[drug_columns].sum(axis=1)
    drug_manufacturer_df_df["same_drug_MANUFACTURER_percent"] = drug_manufacturer_df_df["max"] / drug_manufacturer_df_df[
        "same_drug_MANUFACTURER_percent"]
    drug_manufacturer_df_df = drug_manufacturer_df_df[["PatientID", "same_drug_MANUFACTURER_percent"]]

    drug_manufacturer_df_df["PatientID"] = drug_manufacturer_df_df["PatientID"].astype(str)
    drug_manufacturer_df_df.drop_duplicates(subset=["PatientID"], inplace=True, keep="first")
    result_df = result_df.merge(drug_manufacturer_df_df, how="left", on="PatientID")
    return result_df


def fit_categorical_label_encoder(categorical_label_df):
    label_encoder = LabelEncoder()
    label_encoder.fit(categorical_label_df)
    return label_encoder


def transform_categorical_label_encoder(label_encoder, categorical_label_df):
    return label_encoder.transform(categorical_label_df).reshape(-1, 1)

@profile
def generate_patient_features(df, output_directory):
    if "PatientID" not in df.columns:
        return None, []

    result_df = pd.DataFrame(df["PatientID"].drop_duplicates())
    result_df["PatientID"] = result_df["PatientID"].astype(str)

    result_df = get_gender(df, result_df)
    result_df = get_age(df, result_df)
    result_df = get_dist_doctors_patient_visited_week(df, result_df)
    result_df = get_dist_doctors_patient_visited_month(df, result_df)
    result_df = get_number_patient_visit_weekend(df, result_df)
    result_df = get_dist_revisits_primary_diagnosis(df, result_df)
    result_df = get_dist_revisits_primary_diagnosis_same_doctor_same_facility(df, result_df)
    result_df = get_dist_revisits_primary_diagnosis_same_doctor_other_facility(df, result_df)
    result_df = get_dist_revisits_primary_diagnosis_other_doctor_same_facility(df, result_df)
    result_df = get_dist_revisits_primary_diagnosis_other_doctor_other_facility(df, result_df)
    result_df = get_dist_providers_patient_visited_week(df, result_df)
    result_df = get_dist_providers_patient_visited_month(df, result_df)
    result_df = get_number_service_types(df, result_df)
    result_df = get_number_unique_doctors_over_total_drugs(df, result_df)
    result_df = get_number_unique_provider_over_total_drugs(df, result_df)
    result_df = get_number_costy_services(df, result_df)
    result_df = get_number_costy_drugs(df, result_df)
    result_df = get_icd10_range(df, result_df)
    result_df = get_percentage_unlisted_codes(df, result_df)
    result_df = get_number_claims_patient(df, result_df)
    result_df = get_dist_diagnosis_claims(df, result_df)
    result_df = get_dist_consultations_day(df, result_df)
    result_df = get_number_controlled_medicine(df, result_df)
    result_df = get_drug_manufacturer(df, result_df)

    label_encoder = fit_categorical_label_encoder(result_df[["Gender"]])
    result_df[["Gender"]] = transform_categorical_label_encoder(label_encoder, result_df[["Gender"]])

    result_df = result_df.fillna(0)

    feature_cols = list(result_df.columns)
    feature_cols.remove("PatientID")
    result_df.drop(result_df[feature_cols].std()[(result_df[feature_cols].std() == 0)].index, axis=1, inplace=True)
    feature_cols = list(result_df.columns)
    feature_cols.remove("PatientID")

    # result_df.to_parquet(os.path.join(output_directory, "patient_outpatient_features.parquet"), index=False)

    return result_df, feature_cols
