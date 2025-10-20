from feast import FeatureStore
import pandas as pd

# === Verificar datos en el parquet ===
print("="*60)
print("PASO 1: Verificar parquet")
print("="*60)
df_parquet = pd.read_parquet("california_feature_store/feature_repo/data/california_housing.parquet")
print(f"Shape: {df_parquet.shape}")
print(f"Tipo de event_timestamp: {df_parquet['event_timestamp'].dtype}")
print(f"\nPrimeras filas:")
print(df_parquet[['house_id', 'event_timestamp', 'MedInc']].head())

# === Inicializar Feast ===
store = FeatureStore(repo_path="california_feature_store/feature_repo")

# === Crear entity_df con los MISMOS timestamps del parquet ===
print("\n" + "="*60)
print("PASO 2: Crear entity_df")
print("="*60)

# Tomar los primeros 5 registros exactos del parquet
sample = df_parquet.head(5)[['house_id', 'event_timestamp']].copy()

# IMPORTANTE: Asegurarse de que event_timestamp sea datetime
sample['event_timestamp'] = pd.to_datetime(sample['event_timestamp'])

print("Entity DataFrame:")
print(sample)
print(f"Tipo de event_timestamp: {sample['event_timestamp'].dtype}")

# === Obtener features ===
print("\n" + "="*60)
print("PASO 3: Obtener features")
print("="*60)

training_df = store.get_historical_features(
    entity_df=sample,
    features=[
        "california_housing_features:MedInc",
        "california_housing_features:HouseAge",
        "california_housing_features:AveRooms",
        "california_housing_features:AveBedrms",
        "california_housing_features:Population",
        "california_housing_features:AveOccup",
        "california_housing_features:Latitude",
        "california_housing_features:Longitude",
        "california_housing_features:RoomsPerHousehold",
        "california_housing_features:BedroomsPerRoom",
        "california_housing_features:PopulationPerHousehold",
    ],
).to_df()

print(f"\n✅ Resultado:")
print(f"Shape: {training_df.shape}")
print(f"Columnas: {list(training_df.columns)}")
print(training_df)

if len(training_df) == 0:
    print("\n❌ PROBLEMA: No se obtuvieron features!")
    print("\n🔍 Debugging adicional:")
    
    # Verificar online store
    print("\n1. ¿Los datos están en el online store?")
    online_features = store.get_online_features(
        entity_rows=[{"house_id": 0}],
        features=[
            "california_housing_features:MedInc",
        ],
    ).to_dict()
    print(f"Features online para house_id=0: {online_features}")
else:
    print("\n✅ ¡Features obtenidas exitosamente!")