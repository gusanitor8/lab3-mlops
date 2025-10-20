from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float64, Int64
from datetime import timedelta
import os

# === Definir source de datos ===
# Supongamos que guardaste tus datos en un archivo Parquet en la carpeta "data"
data_file = os.path.join(os.path.dirname(__file__), "data", "california_housing.parquet")
california_source = FileSource(
    path=data_file,
    timestamp_field="event_timestamp",
)

# === Definir la entidad ===
house = Entity(
    name="house_id",
    description="ID de la vivienda",
    value_type=ValueType.INT64,
)

# === Crear FeatureView ===
california_features_view = FeatureView(
    name="california_housing_features",
    entities=[house],  # ✅ Pasar el objeto Entity, NO un string
    ttl=timedelta(days=365),
    schema=[
        Field(name="MedInc", dtype=Float64),
        Field(name="HouseAge", dtype=Float64),
        Field(name="AveRooms", dtype=Float64),
        Field(name="AveBedrms", dtype=Float64),
        Field(name="Population", dtype=Float64),
        Field(name="AveOccup", dtype=Float64),
        Field(name="Latitude", dtype=Float64),
        Field(name="Longitude", dtype=Float64),
        # Features derivadas
        Field(name="RoomsPerHousehold", dtype=Float64),
        Field(name="BedroomsPerRoom", dtype=Float64),
        Field(name="PopulationPerHousehold", dtype=Float64),
    ],
    source=california_source,
    tags={"team": "data-science"},
)