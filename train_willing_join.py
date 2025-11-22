# train_willing_join.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
import pickle
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# --------------- CONFIG ---------------
DATA_FILE = "Churn_Modelling.csv"       # your CSV
MODEL_FILE = "willing_join_model.h5"
GENDER_LE_PATH = "gender_label_encoder.pkl"
GEO_OHE_PATH = "geography_ohe.pkl"
SCALER_PATH = "scaler.pkl"

# --------------- LOAD DATA ---------------
df = pd.read_csv(DATA_FILE)
print("Loaded", df.shape, "rows")

# --------------- CREATE TARGET (if you don't have a ready label) ---------------
# If you already have 'WillingToJoin' column, skip this block.
if 'WillingToJoin' not in df.columns:
    # Option A: create a probabilistic synthetic label using features.
    # This produces reproducible labels that correlate with "good" customers:
    # higher credit score, active member, higher balance, fewer loans -> more likely to join.
    np.random.seed(42)
    score = (
        0.004 * df['CreditScore'].fillna(df['CreditScore'].mean()) +
        0.000005 * df['Balance'].fillna(df['Balance'].mean()) +
        0.2 * df['IsActiveMember'].fillna(0) -
        0.05 * df['NumOfProducts'].fillna(1)
    )
    # convert to 0/1 via sigmoid & threshold with randomness
    prob = 1 / (1 + np.exp(- (score - score.mean())))
    rnd = np.random.rand(len(df))
    df['WillingToJoin'] = (prob > 0.5) & (rnd < (0.9*prob + 0.1))
    df['WillingToJoin'] = df['WillingToJoin'].astype(int)
    print("Synthetic WillingToJoin column added (no original label found).")

# --------------- FEATURES & TARGET ---------------
target = 'WillingToJoin'
# select columns we will use
features = ['CreditScore','Geography','Gender','Age','Tenure','Balance','NumOfProducts','HasCrCard','IsActiveMember','EstimatedSalary']
X = df[features].copy()
y = df[target].astype(int)

# --------------- ENCODING ---------------
# Gender label encoding
gender_le = LabelEncoder()
X['Gender_enc'] = gender_le.fit_transform(X['Gender'].astype(str))
# Geography one-hot
geo_ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
geo_arr = geo_ohe.fit_transform(X[['Geography']].astype(str))
geo_cols = geo_ohe.get_feature_names_out(['Geography'])
geo_df = pd.DataFrame(geo_arr, columns=geo_cols, index=X.index)

# combine numeric + encodings
X_num = X[['CreditScore','Age','Tenure','Balance','NumOfProducts','HasCrCard','IsActiveMember','EstimatedSalary','Gender_enc']].copy()
X_pre = pd.concat([X_num, geo_df], axis=1)

# --------------- SCALE ---------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_pre)

# --------------- SAVE ENCODERS & SCALER ---------------
with open(GENDER_LE_PATH, 'wb') as f:
    pickle.dump(gender_le, f)
with open(GEO_OHE_PATH, 'wb') as f:
    pickle.dump(geo_ohe, f)
with open(SCALER_PATH, 'wb') as f:
    pickle.dump(scaler, f)
print("Saved encoders and scaler.")

# --------------- SPLIT ---------------
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
print("Train shape:", X_train.shape, "Test shape:", X_test.shape)

# --------------- BUILD MODEL ---------------
tf.keras.backend.clear_session()
model = Sequential([
    Dense(64, input_shape=(X_train.shape[1],), activation='relu'),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dropout(0.1),
    Dense(1, activation='sigmoid')
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

es = EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)

# --------------- TRAIN ---------------
history = model.fit(
    X_train, y_train,
    validation_split=0.15,
    epochs=100,
    batch_size=64,
    callbacks=[es],
    verbose=2
)

# --------------- EVALUATE ---------------
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test loss: {loss:.4f}, Test acc: {acc:.4f}")

# --------------- SAVE MODEL ---------------
model.save(MODEL_FILE)
print("Saved model to", MODEL_FILE)

# Optionally save a small CSV with sample input columns to use in Streamlit demo
X_pre_sample = X_pre.iloc[:20]
X_pre_sample.to_csv("sample_input_columns.csv", index=False)
print("Saved sample_input_columns.csv")
