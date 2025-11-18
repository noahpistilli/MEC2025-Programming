import pandas as pd
from word2number import w2n

class HistoricalData(object):
    field_id: str
    year: int
    soil_ph: float
    soil_type: str

    # Percent
    soil_moisture: float

    # kilograms per hectare
    nitrogen: float

    phosphorus: float

    potassium: float

    # (mm)
    forecast_rain: float

    # In Celsius
    average_temperature: float

    # (mm)
    precip_history: float

    previous_crop: str
    crop_planted: str

    # metric tons per hectare
    crop_yield: float

    water_source: str

    is_bad = False

    def __init__(self, row: pd.Series):
        self.field_id = str(row["field_id"])
        self.year = int(row["season_year"])

        try:
            self.soil_ph = float(row["soil_ph"])
        except ValueError:
            self.soil_ph = w2n.word_to_num(row["soil_ph"])

        if self.soil_ph <= 0:
            self.is_bad = True
            return

        self.soil_type = str(row["soil_type"]).title()

        try:
            self.soil_moisture = float(row["soil_moisture_pct"])
        except ValueError:
            self.soil_moisture = w2n.word_to_num(row["soil_moisture_pct"])

        if self.soil_moisture <= 0:
            self.is_bad = True
            return

        try:
            self.nitrogen = float(row["nitrogen_kg_ha"])
        except ValueError:
            self.nitrogen = w2n.word_to_num(row["nitrogen_kg_ha"])

        if self.nitrogen <= 0:
            self.is_bad = True
            return

        try:
            self.phosphorus = float(row["phosphorus_kg_ha"])
        except ValueError:
            self.phosphorus = w2n.word_to_num(row["phosphorus_kg_ha"])

        if self.phosphorus <= 0:
            self.is_bad = True
            return

        try:
            self.potassium = float(row["potassium_kg_ha"])
        except ValueError:
            self.potassium = w2n.word_to_num(row["potassium_kg_ha"])

        if self.potassium <= 0:
            self.is_bad = True
            return

        # Forecast rain can be a string in inches
        try:
            self.forecast_rain = float(row["forecast_rain_mm"])
        except ValueError:
            s = str(row["forecast_rain_mm"])
            if "in" in s:
                self.forecast_rain = self.in_to_mm(s)
            else:
                self.forecast_rain = w2n.word_to_num(s)

        if self.forecast_rain <= 0:
            self.is_bad = True
            return

        try:
            self.average_temperature = float(row["avg_temp"])
        except ValueError:
            s = row["avg_temp"]
            if "F" in s:
                self.average_temperature = self.f_to_c(s)
            else:
                self.average_temperature = w2n.word_to_num(s)

        if self.average_temperature <= 0:
            self.is_bad = True
            return

        try:
            self.precip_history = float(row["precip_history_mm"])
        except ValueError:
            self.precip_history = w2n.word_to_num(row["precip_history_mm"])

        if self.precip_history <= 0:
            self.is_bad = True
            return

        self.previous_crop = str(row["previous_crop"]).title()
        self.crop_planted = str(row["crop_planted"]).title()

        # Yield should not be anywhere near 20
        self.crop_yield = float(row["yield_t_ha"])
        if self.crop_yield >= 20 or self.crop_yield < 0:
            self.is_bad = True
            return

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
