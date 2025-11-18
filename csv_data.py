import pandas as pd

def load_crop_csv():
    crop_csv = pd.read_csv("datasets/crop_profiles_data.csv")

    # Some nitrogen fields are empty
    mean_nitrogen = crop_csv['nitrogen_need_kg_ha'].mean()
    crop_csv['nitrogen_need_kg_ha'] = crop_csv['nitrogen_need_kg_ha'].fillna(mean_nitrogen)
    crop_csv['preferred_soil_types'] = crop_csv['preferred_soil_types'].str.replace(';', ',')
    return crop_csv