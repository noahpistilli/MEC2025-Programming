import joblib
import pandas as pd
from model.pytorch_dataset import CropRankingModel
import torch
from crops import Crop
from current_data import CurrentData
from get_crop_data import predict_for_single_crop
from csv_data import load_crop_csv


def init_model() -> dict[CurrentData, list]:
    # Load model
    loaded_scaler = joblib.load('model/scaler.joblib')
    loaded_mappings = joblib.load("model/categorical_mappings.joblib")

    # Values must be the same as the model.
    embedding_dims = []
    for col in loaded_mappings.keys():
        cardinality = len(loaded_mappings[col])
        size = min(50, (cardinality + 1) // 2)
        embedding_dims.append((cardinality, size))

    N_CONTINUOUS = loaded_scaler.n_features_in_
    HIDDEN_LAYERS = [128, 64]
    DROPOUT = 0.3

    model = CropRankingModel(
        embedding_dims=embedding_dims,
        n_continuous_features=N_CONTINUOUS,
        hidden_layer_sizes=HIDDEN_LAYERS,
        dropout_rate=DROPOUT
    )
    model.load_state_dict(torch.load('model/crop_model_weights.pth'))

    # Load all fields
    current_conditions = pd.read_csv("datasets/current_conditions_data.csv")

    fields = []
    for _, row in current_conditions.iterrows():
        fields.append(CurrentData(row))

    # Load the crops
    crops = []
    crop_csv = load_crop_csv()
    for _, row in crop_csv.iterrows():
        crops.append(Crop(row))

    ret_data = {}
    for field in fields:
        ret_data[field.field_id] = []
        for crop in crops:
            results = predict_for_single_crop(
                field_obj=field,
                crop_obj=crop,
                model=model,
                scaler=loaded_scaler,
                cat_mappings=loaded_mappings
            )

            ret_data[field.field_id].append(results)

        # Finally sort
        ret_data[field.field_id] = sorted(ret_data[field.field_id], key=lambda k: k["final_score"], reverse=True)

    return ret_data
