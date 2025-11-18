import torch
import torch.nn as nn
import joblib
import pandas as pd
import numpy as np
from current_data import CurrentData
from crops import Crop



def predict_for_single_crop(field_obj: CurrentData, crop_obj: Crop, model, scaler, cat_mappings):
    model.eval()  # Set model to evaluation mode

    ideal_ph = (crop_obj.ph_min + crop_obj.ph_max) / 2
    ph_mismatch = abs(field_obj.soil_ph - ideal_ph)

    # Use the field's forecast and history
    total_water = field_obj.forecast_rain + field_obj.precip_history
    water_deficit = max(0.0, crop_obj.water_need - total_water)

    nitrogen_deficit = max(0.0, crop_obj.nitrogen_need - field_obj.nitrogen)
    phosphorus_deficit = max(0.0, crop_obj.phosphorus_need - field_obj.phosphorus)
    potassium_deficit = max(0.0, crop_obj.potassium_need - field_obj.potassium)

    soil_type_match = 1 if field_obj.soil_type in crop_obj.preferred_soil else 0

    # The order MUST be identical to the model
    continuous_features = [
        field_obj.soil_ph,
        field_obj.soil_moisture,
        field_obj.average_temperature,
        crop_obj.maturity_days,
        ph_mismatch,
        water_deficit,
        nitrogen_deficit,
        phosphorus_deficit,
        potassium_deficit,
        soil_type_match
    ]

    # Scale the continuous features
    # Note: .transform() expects a 2D array, so we wrap in a list
    conts_scaled = scaler.transform([continuous_features])
    x_cont = torch.tensor(conts_scaled, dtype=torch.float32)

    # We must use the mappings to get the correct integer index

    # We assume the *first* previous crop is the most relevant
    previous_crop_str = field_obj.previous_crops[0].title()

    # Handle cases where the 'previous_crop' wasn't in the model data.
    if previous_crop_str not in cat_mappings["previous_crop"]:
        prev_crop_idx = 0
    else:
        prev_crop_idx = cat_mappings['previous_crop'][previous_crop_str]

    try:
        categorical_indices = [
            cat_mappings['crop_name'][crop_obj.name],
            cat_mappings['soil_type'][field_obj.soil_type],
            cat_mappings['water_source'][field_obj.water_source],
            prev_crop_idx
        ]
    except KeyError:
        return {
            'crop': crop_obj.name,
            'field_id': field_obj.field_id,
            "yield": 0,
            "sustainability_score": 0,
            "final_score": 0,
        }

    x_cat = torch.tensor([categorical_indices], dtype=torch.long)

    # Get the predicted yield from our model.
    predicted_yield = 0.0
    with torch.no_grad():
        predicted_yield = model(x_cont, x_cat).item()

    water_efficiency = min(1.0,  crop_obj.water_need / total_water)

    n_score = min(1.0, field_obj.nitrogen / crop_obj.nitrogen_need)
    p_score = min(1.0, field_obj.phosphorus / crop_obj.phosphorus_need)
    k_score = min(1.0, field_obj.potassium / crop_obj.potassium_need)
    fertilizer_efficiency = (n_score + p_score + k_score) / 3.0

    sustainability_score = (fertilizer_efficiency+water_efficiency)/2

    return {
        'crop': crop_obj.name,
        'field_id': field_obj.field_id,
        "yield": predicted_yield,
        "sustainability_score": sustainability_score,
        "final_score":  (predicted_yield * 0.5) + (sustainability_score * 0.5),
    }