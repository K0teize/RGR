"""Обучение шести регрессоров и сохранение файлов для Streamlit."""

import os
import pickle
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import lightgbm as lgb
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.ensemble import BaggingRegressor, GradientBoostingRegressor, RandomForestRegressor, StackingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
TARGET = "Process temperature [K]"
SEED = 42


def preprocessing():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler())


def save_pickle(filename, value):
    with (MODELS / filename).open("wb") as file:
        pickle.dump(value, file, protocol=4)


def train():
    MODELS.mkdir(exist_ok=True)
    data = pd.read_csv(ROOT / "data" / "ai4i_temperature.csv").astype(float)
    X, y = data.drop(columns=TARGET), data[TARGET]
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.25, random_state=SEED)

    # Конфигурации из сохранённых результатов подбора в Lab4.ipynb.
    stacking = StackingRegressor(
        estimators=[
            ("rf", make_pipeline(preprocessing(), RandomForestRegressor(
                n_estimators=50, max_depth=8, random_state=SEED, n_jobs=1
            ))),
            ("svr", make_pipeline(preprocessing(), SVR(kernel="rbf", C=1.0))),
            ("knn", make_pipeline(preprocessing(), KNeighborsRegressor(n_neighbors=7))),
        ],
        final_estimator=Ridge(alpha=0.01),
        cv=KFold(3, shuffle=True, random_state=SEED),
        n_jobs=1,
    )
    models = {
        "ML1": make_pipeline(preprocessing(), DecisionTreeRegressor(
            max_depth=7, min_samples_leaf=24, random_state=SEED
        )),
        "ML2": make_pipeline(preprocessing(), GradientBoostingRegressor(
            n_estimators=147, learning_rate=0.04717052037625178, max_depth=3, random_state=SEED
        )),
        "ML3": lgb.LGBMRegressor(
            n_estimators=60, num_leaves=15, min_child_samples=10, random_state=SEED, n_jobs=1, verbosity=-1
        ),
        "ML4": make_pipeline(preprocessing(), BaggingRegressor(
            estimator=DecisionTreeRegressor(max_depth=7, random_state=SEED),
            n_estimators=117, max_samples=0.7889926152363032, random_state=SEED, n_jobs=1
        )),
        "ML5": stacking,
    }

    rows = []

    def record(code, predict):
        prediction = predict(X_test)
        row = {
            "model": code,
            "validation_r2": r2_score(y_val, predict(X_val)),
            "test_r2": r2_score(y_test, prediction),
            "test_rmse_k": root_mean_squared_error(y_test, prediction),
            "test_mae_k": mean_absolute_error(y_test, prediction),
        }
        rows.append(row)
        print(code, {key: round(value, 4) for key, value in row.items() if key != "model"}, flush=True)

    for code, model in models.items():
        print(f"Обучение {code}", flush=True)
        if code == "ML3":
            transform = preprocessing().fit(X_train)
            model.fit(transform.transform(X_train), y_train)
            model.booster_.save_model(MODELS / "ml3.txt")
            save_pickle("ml3_preprocess.pkl", transform)

            def predict_lightgbm(frame):
                return model.booster_.predict(transform.transform(frame), num_threads=1)

            record(code, predict_lightgbm)
        else:
            model.fit(X_train, y_train)
            save_pickle(f"{code.lower()}.pkl", model)
            record(code, model.predict)

    print("Обучение ML6", flush=True)
    tf.keras.utils.set_random_seed(SEED)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    transform = preprocessing().fit(X_train)
    target_scale = StandardScaler().fit(y_train.to_numpy().reshape(-1, 1))
    inputs_train = transform.transform(X_train).astype("float32")
    inputs_val = transform.transform(X_val).astype("float32")
    targets_train = target_scale.transform(y_train.to_numpy().reshape(-1, 1)).astype("float32")
    targets_val = target_scale.transform(y_val.to_numpy().reshape(-1, 1)).astype("float32")

    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    train_batches = tf.data.Dataset.from_tensor_slices((inputs_train, targets_train))
    train_batches = train_batches.shuffle(len(X_train), seed=SEED).batch(64).with_options(options)
    val_batches = tf.data.Dataset.from_tensor_slices((inputs_val, targets_val)).batch(64).with_options(options)

    net = tf.keras.Sequential([
        tf.keras.Input(shape=(X_train.shape[1],)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    net.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss="mse")
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=12, restore_best_weights=True
    )
    history = net.fit(train_batches, validation_data=val_batches, epochs=120, callbacks=[early_stop],
                      shuffle=False, verbose=0)
    print(f"ML6: выполнено эпох: {len(history.history['val_loss'])}, лучшая: {early_stop.best_epoch + 1}")
    net.save(MODELS / "ml6.keras")
    save_pickle("ml6_preprocess.pkl", (transform, target_scale))

    def predict_neural(frame):
        scaled = net(transform.transform(frame).astype("float32"), training=False).numpy()
        return target_scale.inverse_transform(scaled).ravel()

    record("ML6", predict_neural)
    pd.DataFrame(rows).to_csv(MODELS / "metrics.csv", index=False)


if __name__ == "__main__":
    train()
