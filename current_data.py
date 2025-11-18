import pandas as pd
from word2number import w2n

class CurrentData(object):
    field_id: str

    soil_ph: float
    soil_type: str

    # Percent
    soil_moisture: float

    # kilograms per hectare
    nitrogen: float

    phosphorus: float

    potassium: float

    # (mm) next 30 days
    forecast_rain: float

    # In Celsius for the next 30 days
    average_temperature: float

    # (mm) Past 90 days
    precip_history: float

    soil_type: str

    previous_crops: list[str]

    water_source: str

    def __init__(self, row: pd.Series):
        self.field_id = str(row["field_id"]).title()

        try:
            self.soil_ph = float(row["soil_ph"])
        except ValueError:
            self.soil_ph = w2n.word_to_num(row["soil_ph"])

        self.soil_type = str(row["soil_type"]).title()

        try:
            self.soil_moisture = float(row["soil_moisture_pct"])
        except ValueError:
            s = str(row["soil_moisture_pct"]).replace("%", "")
            self.soil_moisture = float(s)

        try:
            self.nitrogen = float(row["nitrogen_kg_ha"])
        except ValueError:
            self.nitrogen = w2n.word_to_num(row["nitrogen_kg_ha"])

        try:
            self.phosphorus = float(row["phosphorus_kg_ha"])
        except ValueError:
            self.phosphorus = w2n.word_to_num(row["phosphorus_kg_ha"])

        try:
            self.potassium = float(row["potassium_kg_ha"])
        except ValueError:
            self.potassium = w2n.word_to_num(row["potassium_kg_ha"])

        # Forecast rain can be a string in inches
        try:
            self.forecast_rain = float(row["forecast_rain_mm_next30d"])
        except ValueError:
            s = str(row["forecast_rain_mm_next30d"])
            if "in" in s:
                self.forecast_rain = self.in_to_mm(s)
            else:
                self.forecast_rain = w2n.word_to_num(s)

        try:
            self.average_temperature = float(row["avg_temp_next30d"])
        except ValueError:
            s = row["avg_temp_next30d"]
            if "F" in s:
                self.average_temperature = self.f_to_c(s)
            else:
                self.average_temperature = w2n.word_to_num(s)

        try:
            self.precip_history = float(row["precip_history_mm_past90d"])
        except ValueError:
            s = str(row["precip_history_mm_past90d"])
            if "in" in s:
                self.precip_history = self.in_to_mm(s)
            else:
                self.precip_history = w2n.word_to_num(s)

        # Possible for next 30 days precip to be 0.
        if self.forecast_rain == 0:
            # Divide by 3 to get an average of the last 90 days.
            self.forecast_rain = self.precip_history / 3

        self.previous_crops = []
        for s in row["previous_crops_last_3_years"].split(", "):
            self.previous_crops.append(s)

        self.water_source = str(row["water_source"]).title()

    @staticmethod
    def in_to_mm(num: str) -> float:
        clean = float(num.replace(" in", ""))

        # 1 inch = 25.4mm
        return clean * 25.4

    @staticmethod
    def f_to_c(f: str) -> float:
        clean = float(f.replace("F", ""))
        return (clean - 32) * 5 / 9
