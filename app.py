import os
import pickle
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
TARGET = "Process temperature [K]"
FEATURES = ["Type", "Air temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
LABELS = {
    "Type": "Тип изделия",
    "Air temperature [K]": "Температура воздуха, К",
    "Rotational speed [rpm]": "Скорость вращения, об/мин",
    "Torque [Nm]": "Крутящий момент, Н·м",
    "Tool wear [min]": "Износ инструмента, мин",
}
TYPES = {"L": 0, "M": 1, "H": 2}
MODEL_NAMES = {
    "ML1": "Дерево решений",
    "ML2": "Градиентный бустинг sklearn",
    "ML3": "LightGBM",
    "ML4": "Bagging",
    "ML5": "Stacking",
    "ML6": "Полносвязная сеть Keras",
}
AUTHOR = "Селиневич Матвей Артёмович"
GROUP = "ФИТ-241"
TOPIC = "Разработка веб-приложения для инференса моделей ML и анализа данных"


@st.cache_data
def load_data():
    return pd.read_csv(ROOT / "data" / "ai4i_temperature.csv")


def load_pickle(filename):
    with (MODELS / filename).open("rb") as file:
        return pickle.load(file)


@st.cache_resource
def load_model(code):
    if code == "ML3":
        from lightgbm import Booster

        return Booster(model_file=str(MODELS / "ml3.txt")), load_pickle("ml3_preprocess.pkl")
    if code == "ML6":
        from tensorflow import keras

        return keras.models.load_model(MODELS / "ml6.keras", compile=False), load_pickle("ml6_preprocess.pkl")
    return load_pickle(f"{code.lower()}.pkl"), None


def validate_input(frame):
    if frame.empty:
        raise ValueError("Добавьте хотя бы одну строку данных.")
    missing = [column for column in FEATURES if column not in frame]
    if missing:
        raise ValueError("Отсутствуют столбцы: " + ", ".join(missing))
    if set(frame.columns) != set(FEATURES):
        raise ValueError("CSV должен содержать только пять столбцов признаков из примера.")

    ordered = frame[FEATURES].copy()
    ordered["Type"] = ordered["Type"].astype("string").str.strip().str.upper().replace(
        {label: str(code) for label, code in TYPES.items()}
    )
    numeric = ordered.apply(pd.to_numeric, errors="coerce").astype(float)
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Заполните все поля конечными числами. Для Type допустимы L, M, H или 0, 1, 2.")
    if not numeric["Type"].isin(TYPES.values()).all():
        raise ValueError("Для Type допустимы L, M, H или 0, 1, 2.")
    if (numeric[FEATURES[1:3]] <= 0).any().any():
        raise ValueError("Температура воздуха в кельвинах и скорость вращения должны быть больше нуля.")
    if (numeric[FEATURES[3:]] < 0).any().any():
        raise ValueError("Крутящий момент и износ инструмента должны быть неотрицательными.")
    return numeric


def predict(code, frame):
    model, preprocess = load_model(code)
    if code == "ML3":
        return model.predict(preprocess.transform(frame), num_threads=1)
    if code == "ML6":
        scale_x, scale_y = preprocess
        values = model(scale_x.transform(frame).astype("float32"), training=False).numpy()
        return scale_y.inverse_transform(values).ravel()
    return model.predict(frame)


def show_prediction(code, frame, batch=False):
    try:
        values = validate_input(frame)
    except ValueError as error:
        st.error(str(error))
        return

    data = load_data()[FEATURES[1:]]
    outside = values[FEATURES[1:]].lt(data.min()) | values[FEATURES[1:]].gt(data.max())
    if outside.any(axis=1).any():
        st.warning(f"Вне диапазона исходного набора: {outside.any(axis=1).sum()} строк. "
                   "Точность прогноза при таких значениях может быть ниже.")
    q1, q3 = data.quantile(0.25), data.quantile(0.75)
    iqr = q3 - q1
    unusual = values[FEATURES[1:]].lt(q1 - 1.5 * iqr) | values[FEATURES[1:]].gt(q3 + 1.5 * iqr)
    columns = [LABELS[column] for column in unusual if unusual[column].any()]
    if columns:
        st.warning(f"За границами типичного диапазона (1,5 IQR): {unusual.any(axis=1).sum()} строк. "
                   f"Признаки: {', '.join(columns)}.")

    try:
        temperatures = predict(code, values)
        if not np.isfinite(temperatures).all():
            raise ValueError("Non-finite prediction")
    except (ValueError, OverflowError):
        st.error("Модель не смогла рассчитать температуру. Проверьте величины и единицы измерения.")
        return
    if batch:
        result = frame[FEATURES].assign(**{"Прогноз температуры, К": temperatures.round(3)})
        st.success(f"Прогнозов получено: {len(result)}")
        st.dataframe(result, hide_index=True, width="stretch")
    else:
        st.metric("Прогноз температуры процесса", f"{temperatures[0]:.3f} К")


def author_page():
    st.title("О разработчике")
    info, photo = st.columns([3, 2])
    with info:
        st.subheader(AUTHOR)
        st.write(f"Учебная группа: {GROUP}")
        st.markdown("**Тема РГР**")
        st.write(TOPIC + ".")
        st.caption("Прогноз температуры технологического процесса по данным AI4I 2020.")
    with photo:
        image = ROOT / "photo.jpg"
        if not image.is_file():
            image = ROOT / "photo_placeholder.png"
        st.image(str(image), caption="Фото разработчика", width=260)


def dataset_page():
    st.title("Датасет AI4I 2020")
    st.write("В синтетическом наборе AI4I 2020 описаны рабочие режимы оборудования. "
             "В РГР предсказываем температуру технологического процесса в кельвинах.")
    data = load_data()
    row1, row2, row3 = st.columns(3)
    row1.metric("Наблюдений", f"{len(data):,}".replace(",", " "))
    row2.metric("Признаков", len(FEATURES))
    row3.metric("Температура процесса", f"{data[TARGET].min():.1f}-{data[TARGET].max():.1f} К")
    descriptions = ["Класс изделия L, M или H", "Воздух у оборудования", "Частота вращения",
                    "Момент на валу", "Наработка инструмента"]
    st.table(pd.DataFrame({"Столбец": FEATURES, "Признак": list(LABELS.values()), "Описание": descriptions}))
    st.subheader("Предобработка и разбиение")
    st.write("В первом ноутбуке удалены идентификаторы UDI и Product ID, а типы L, M, H "
             "закодированы как 0, 1, 2. Пропуски отсутствуют. Для прогноза взяты пять признаков "
             "из ЛР №4. Столбцы с признаками отказов и целевая температура не подаются на вход.")
    st.write("Train / Validation / Test: 6 000 / 2 000 / 2 000 строк при seed 42. "
             "Медианы и параметры масштабирования оцениваются на обучающих данных. "
             "Для стекинга предобработка встроена в каждую базовую модель. "
             "Нейросеть дополнительно масштабирует целевую температуру и переводит прогноз обратно в кельвины.")
    st.subheader("Что показал EDA")
    correlation = data[FEATURES[1]].corr(data[TARGET])
    st.write(f"Самая сильная линейная связь с целью у температуры воздуха (r = {correlation:.3f}). "
             "Медианы температуры процесса у типов L, M и H близки (310,1, 310,0 и 309,9 К). "
             "Редкие сочетания скорости вращения и момента оставлены в данных, чтобы сохранить наблюдения необычных режимов.")
    st.caption("Источник: [AI4I 2020 Predictive Maintenance Dataset, UCI](https://archive.ics.uci.edu/dataset/601/ai4i).")


def charts_page():
    st.title("Визуализация данных")
    data = load_data()
    left, right = st.columns(2)
    color = "#0e7f82"
    style = {"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.18}
    with plt.rc_context(style):
        with left:
            fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
            ax.hist(data[TARGET], bins=25, color=color, edgecolor="white")
            ax.set(title="Распределение температуры процесса", xlabel="Температура процесса, К", ylabel="Число наблюдений")
            st.pyplot(fig)
            plt.close(fig)
            st.caption("Медиана 310,1 К. Значения сосредоточены вблизи 310 К.")

            fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
            ax.boxplot([data.loc[data.Type == code, TARGET] for code in TYPES.values()],
                       tick_labels=list(TYPES), medianprops={"color": color, "linewidth": 2})
            ax.set(title="Температура по типу изделия", xlabel="Тип изделия", ylabel="Температура процесса, К")
            st.pyplot(fig)
            plt.close(fig)
            st.caption("Медианы и межквартильные размахи трёх групп близки.")
        with right:
            fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
            ax.scatter(data[FEATURES[1]], data[TARGET], s=6, alpha=0.16, color=color)
            ax.set(title="Температура воздуха и процесса", xlabel="Температура воздуха, К", ylabel="Температура процесса, К")
            st.pyplot(fig)
            plt.close(fig)
            st.caption("При более высокой температуре воздуха температура процесса обычно выше.")

            fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
            counts = data.Type.value_counts().reindex(TYPES.values())
            bars = ax.bar(list(TYPES), counts, color=["#126a76", "#26969a", "#69b9b5"])
            ax.bar_label(bars, padding=3)
            ax.margins(y=0.15)
            ax.set(title="Число наблюдений по типам изделия", xlabel="Тип изделия", ylabel="Число наблюдений")
            st.pyplot(fig)
            plt.close(fig)
            st.caption("Тип L составляет 60% набора. Примеры типа H встречаются реже всего.")

    st.subheader("Матрица корреляций")
    columns = [FEATURES[1], TARGET, *FEATURES[2:]]
    labels = ["Воздух", "Процесс", "Скорость", "Момент", "Износ"]
    corr = data[columns].corr()
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    palette = LinearSegmentedColormap.from_list(
        "correlation", ["#b42336", "#ffffff", "#00675b"]
    )
    heatmap = ax.imshow(corr, cmap=palette, vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), [LABELS[FEATURES[1]], "Температура процесса, К",
                                     *[LABELS[name] for name in FEATURES[2:]]])
    for (row, col), value in np.ndenumerate(corr.to_numpy()):
        ax.text(col, row, f"{value:.3f}", ha="center", va="center",
                color="white" if abs(value) > 0.6 else "black")
    fig.colorbar(heatmap, ax=ax, label="Коэффициент корреляции r")
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Температуры воздуха и процесса растут вместе (r = 0,876). "
               "При повышении скорости вращения крутящий момент обычно снижается (r = −0,875). "
               "Тип изделия исключён из матрицы, поскольку это категория.")


def prediction_page():
    st.title("Прогноз температуры процесса")
    st.caption("Введите параметры оборудования в указанных единицах или загрузите CSV.")
    code = st.selectbox("Модель", list(MODEL_NAMES), format_func=lambda key: f"{key}: {MODEL_NAMES[key]}")
    scores = pd.read_csv(MODELS / "metrics.csv").set_index("model").loc[code]
    st.caption(f"R² на Validation: {scores.validation_r2:.4f} · R² на Test: {scores.test_r2:.4f} · "
               f"RMSE на Test: {scores.test_rmse_k:.4f} К")

    manual, csv_tab = st.tabs(["Ручной ввод", "Загрузка CSV"])
    with manual, st.form("manual"):
        kind = st.selectbox("Тип изделия", list(TYPES))
        left, right = st.columns(2)
        air = left.number_input(LABELS[FEATURES[1]], value=300.1, step=0.1)
        rpm = right.number_input(LABELS[FEATURES[2]], value=1532.0, step=1.0)
        torque = left.number_input(LABELS[FEATURES[3]], value=39.8, step=0.1)
        wear = right.number_input(LABELS[FEATURES[4]], value=115.0, step=1.0)
        if st.form_submit_button("Рассчитать температуру", type="primary"):
            show_prediction(code, pd.DataFrame([[kind, air, rpm, torque, wear]], columns=FEATURES))

    with csv_tab:
        st.caption("Используйте UTF-8, запятую для разделения столбцов и точку для десятичной части. "
                   "Заголовки пяти столбцов должны совпадать с примером.")
        st.download_button("Скачать CSV с примерами", (ROOT / "data" / "examples.csv").read_bytes(),
                           file_name="examples.csv", mime="text/csv")
        with st.form("batch"):
            uploaded = st.file_uploader("Файл с признаками", type=["csv"])
            if st.form_submit_button("Рассчитать по CSV", type="primary"):
                if uploaded is None:
                    st.error("Выберите CSV-файл.")
                else:
                    try:
                        frame = pd.read_csv(uploaded, encoding="utf-8-sig")
                    except (UnicodeError, ValueError):
                        st.error("Не удалось прочитать CSV. Проверьте кодировку и разделитель.")
                    else:
                        show_prediction(code, frame, batch=True)


if __name__ == "__main__":
    st.set_page_config(page_title="Температура процесса · РГР", layout="wide")
    st.sidebar.caption("МАШИННОЕ ОБУЧЕНИЕ · РГР")
    page = st.navigation([
        st.Page(author_page, title="Разработчик", default=True),
        st.Page(dataset_page, title="Датасет", url_path="dataset"),
        st.Page(charts_page, title="Визуализация", url_path="charts"),
        st.Page(prediction_page, title="Предсказание", url_path="predict"),
    ])
    page.run()
