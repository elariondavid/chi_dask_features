import pandas as pd
from src.features.provider_features import generate_provider_features
from src.features.doctor_features import generate_doctor_features
from src.features.paitent_features import generate_patient_features


class DatasetFeaturesLevel:
    def __init__(self, processed_directory, npartitions, dataframe_path):
        self.processed_directory = processed_directory
        # self.df = pd.read_parquet(dataframe_path)
        self.df = pd.read_csv(dataframe_path)

        self.__npartitions = npartitions

        self.provider_result_df = None
        self.provider_feature_cols = None
        self.doctor_result_df = None
        self.doctor_feature_cols = None
        self.patient_result_df = None
        self.patient_feature_cols = None

    def generate_dataset_features_level(self, feature_tag):
        if feature_tag == "provider" or feature_tag is None:
            self.provider_result_df, self.provider_feature_cols = generate_provider_features(self.df,
                                                                                             self.processed_directory)

        elif feature_tag == "doctor" or feature_tag is None:
            self.doctor_result_df, self.doctor_feature_cols = generate_doctor_features(self.df,
                                                                                       self.processed_directory)

        elif feature_tag == "patient" or feature_tag is None:
            self.patient_result_df, self.patient_feature_cols = generate_patient_features(self.df,
                                                                                          self.processed_directory)
