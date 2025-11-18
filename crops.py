import pandas as pd

class Crop(object):
    name: str

    preferred_soil: list[str]

    ph_min: float
    ph_max: float

    # (mm)
    water_need: int

    # kilograms per hectare
    nitrogen_need: float
    phosphorus_need: float
    potassium_need: float

    maturity_days: int

    def __init__(self, row: pd.Series):
        self.name = str(row["crop"]).title()

        # Preferred soils is comma seperated.
        self.preferred_soil = []
        for s in row["preferred_soil_types"].split(","):
            self.preferred_soil.append(s.title().strip())

        self.ph_min = float(row["ph_min"])
        self.ph_max = float(row["ph_max"])

        # Some values of phMax are less than phMin
        if self.ph_max < self.ph_min:
            self.ph_min = self.ph_max
            self.ph_max = self.ph_min

        try:
            self.water_need = int(row["water_need_mm"])
        except ValueError:
            # Two errors, either suffixed with "mm" or called "medium"
            water = str(row["water_need_mm"])
            if water.endswith("mm"):
                self.water_need = int(str(row["water_need_mm"]).replace("mm", ""))
            else:
                # Will attempt to fix later.
                self.water_need = 0

        self.nitrogen_need = float(row["nitrogen_need_kg_ha"])
        self.phosphorus_need = float(row["phosphorus_need_kg_ha"])
        self.potassium_need = float(row["potassium_need_kg_ha"])
        self.maturity_days = int(row["maturity_days"])

    @staticmethod
    def fix_medium(all_crops, target):
        # We can't remove the crop so we will determine what medium is by taking the average
        # water needed in all crops.
        if target.water_need == 0:
            total_water = 0
            seen_crops = 0
            for crop in all_crops:
                if crop.water_need != 0:
                    total_water += crop.water_need
                    seen_crops += 1

            target.water_need = total_water / seen_crops