from crops import Crop
from historical_data import HistoricalData
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
import torch.nn as nn
import torch
import joblib
from csv_data import load_crop_csv
from model.pytorch_dataset import CropRankingModel, CropYieldDataset

# Open and parse the historical data
historical_data = pd.read_csv("datasets/field_historical_data.csv")
historical_data_list = []
for i, row in historical_data.iterrows():
    d = HistoricalData(row)
    if not d.is_bad:
        historical_data_list.append(d)

# Open and parse the crop data
crop_data = load_crop_csv()
crop_map = {}
crop_list = []
for i, row in crop_data.iterrows():
    crop = Crop(row)
    crop_list.append(crop)
    crop_map[crop.name] = crop

for _, crop in crop_map.items():
    Crop.fix_medium(crop_list, crop)

print(f"Loaded {len(crop_map)} crops.")
print(f"Loaded {len(historical_data_list)} historical field records.")

training_data = []
for hist in historical_data_list:
    # Skip if somehow we didn't filter out bad rows
    if hist.crop_planted not in crop_map:
        print(f"Skipping record: Crop '{hist.crop_planted}' not in profiles.")
        continue

    crop = crop_map[hist.crop_planted]

    # Calculate how far the ideal_ph is from the pH historically.
    ideal_ph = (crop.ph_min + crop.ph_max) / 2
    ph_mismatch = abs(hist.soil_ph - ideal_ph)

    # Total water (history + forecast) vs. crop need.
    total_water = hist.forecast_rain + hist.precip_history
    water_deficit = max(0.0, crop.water_need - total_water)

    # Ensure that a crop doesn't deplete all the nutrients.
    # Very unsustainable if it does.
    nitrogen_deficit = max(0.0, crop.nitrogen_need - hist.nitrogen)
    phosphorus_deficit = max(0.0, crop.phosphorus_need - hist.phosphorus)
    potassium_deficit = max(0.0, crop.potassium_need - hist.potassium)

    # Soil Type Match: 1 if the field's soil is in the crop's preferred list, 0 otherwise.
    soil_type_match = 1 if hist.soil_type in crop.preferred_soil else 0

    feature_dict = {
        # Categorical Features
        "crop_name": hist.crop_planted,
        "soil_type": hist.soil_type,
        "water_source": hist.water_source,
        "previous_crop": hist.previous_crop,

        # Continuous Features
        "soil_ph": hist.soil_ph,
        "soil_moisture": hist.soil_moisture,
        "avg_temp": hist.average_temperature,
        "maturity_days": crop.maturity_days,
        "ph_mismatch": ph_mismatch,
        "water_deficit": water_deficit,
        "nitrogen_deficit": nitrogen_deficit,
        "phosphorus_deficit": phosphorus_deficit,
        "potassium_deficit": potassium_deficit,
        "soil_type_match": soil_type_match,

        # Target variable.
        "yield_t_ha": hist.crop_yield
    }

    training_data.append(feature_dict)

training_df = pd.DataFrame(training_data)
# Remove any rows with bad values we may have missed.
training_df.dropna(inplace=True)
CATEGORICAL_COLS = ["crop_name", "soil_type", "water_source", "previous_crop"]
CONTINUOUS_COLS = [
    "soil_ph", "soil_moisture", "avg_temp", "maturity_days",
    "ph_mismatch", "water_deficit", "nitrogen_deficit",
    "phosphorus_deficit", "potassium_deficit", "soil_type_match"
]
TARGET_COL = "yield_t_ha"

embedding_dims = []
for col in CATEGORICAL_COLS:
    training_df[f'{col}_idx'] = training_df[col].astype('category').cat.codes

    # Get the number of unique values in our training
    cardinality = training_df[f'{col}_idx'].max() + 1

    # Embedding size
    size = min(50, (cardinality + 1) // 2)
    embedding_dims.append((cardinality, size))

    print(f"Encoded '{col}': {cardinality} unique values, embedding size {size}")

# These are the new index columns the PyTorch Dataset will use
CATEGORICAL_COLS_IDX = [f'{col}_idx' for col in CATEGORICAL_COLS]

# https://docs.pytorch.org/tutorials/beginner/introyt/introyt_index.html
# Model parameters
N_CONTINUOUS = len(CONTINUOUS_COLS)
HIDDEN_LAYERS = [128, 64]
DROPOUT = 0.3
BATCH_SIZE = 32
# Good margin, the higher we are the more skewed the data might be.
EPOCHS = 50
LEARNING_RATE = 0.001

# Init Dataset and DataLoader
dataset = CropYieldDataset(
    training_df,
    CONTINUOUS_COLS,
    CATEGORICAL_COLS_IDX,
    TARGET_COL
)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# Init Model, Loss, and Optimizer
model = CropRankingModel(
    embedding_dims=embedding_dims,
    n_continuous_features=N_CONTINUOUS,
    hidden_layer_sizes=HIDDEN_LAYERS,
    dropout_rate=DROPOUT
)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

print("\n--- Starting Training ---")
for epoch in range(EPOCHS):
    model.train()

    # Actually train the model!
    for x_cont, x_cat, y_batch in dataloader:
        y_pred = model(x_cont, x_cat)
        loss = criterion(y_pred.squeeze(), y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch + 1}/{EPOCHS}")

print("--- Training Complete ---")

torch.save(model.state_dict(), 'model/crop_model_weights.pth')

# Save the fitted scaler from the dataset (CropYieldDataset)
joblib.dump(dataset.scaler, 'model/scaler.joblib')

# Save the categorical mappings so we can pull from them later.
categorical_mappings = {}
for col in CATEGORICAL_COLS:
    cat_map = dict(enumerate(training_df[col].astype('category').cat.categories))
    # We need to invert it: {string: index}
    categorical_mappings[col] = {v: k for k, v in cat_map.items()}

# Save the mappings
joblib.dump(categorical_mappings, 'model/categorical_mappings.joblib')

print("Model, scaler, and mappings saved.")