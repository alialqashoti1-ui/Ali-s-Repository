from datetime import date
from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
LOADED = joblib.load(BASE_DIR / "best_regressor.joblib")

if isinstance(LOADED, dict) and "model" in LOADED:
    MODEL = LOADED["model"]
    FEATURES = LOADED.get("feature_names") or list(MODEL.feature_names_in_)
else:
    MODEL = LOADED
    FEATURES = list(MODEL.feature_names_in_)
LOCATIONS = json.loads((BASE_DIR / 'location_options.json').read_text())

BASE_FEATURES = {"bedrooms", "bathrooms", "size", "furnished", "listed_date", "listed_year", "listed_month"}
PREFIXES = ("type_", "city_", "area_")

PROPERTY_TYPES = [name.removeprefix('type_') for name in FEATURES if name.startswith('type_')]
CITIES = LOCATIONS['cities']

# display name -> the model column(s) that hold it
AMENITY_COLUMNS = {}
for name in FEATURES:
    if name in BASE_FEATURES or name.startswith(PREFIXES):
        continue
    AMENITY_COLUMNS.setdefault(name.removeprefix("amenity_"), []).append(name)
AMENITIES = sorted(AMENITY_COLUMNS)

FURNISHING = {"Unfurnished": 0, "Partly furnished": 1, "Furnished": 2}

st.set_page_config(page_title='Qatar Property Price Estimator', page_icon='🏠', layout='centered')
st.title('Qatar Property Price Estimator')
st.write('Enter a property’s details to estimate its price.')

with st.container(border=True):
    st.subheader("Location")

    loc_col1, loc_col2 = st.columns(2)

    with loc_col1:
        city = st.selectbox("City", CITIES)

    with loc_col2:
        area_options = LOCATIONS["areas_by_city"].get(city, [])
        area = st.selectbox(
            "Area",
            ["Not specified"] + area_options,
            key=f"area_{city}",
        )

with st.form('property_form'):
    st.subheader('Property details')
    col1, col2 = st.columns(2)
    with col1:
        bedrooms = st.selectbox('Bedrooms', list(range(0, 8)), index=2)
        bathrooms = st.selectbox('Bathrooms', list(range(1, 8)), index=1)
        size = st.number_input('Size (m²)', min_value=14, max_value=30000, value=120, step=1)
        furnished_label = st.selectbox('Furnishing', list(FURNISHING), index=2)
    with col2:
        today = date.today()
        listed_year = st.selectbox('Listing year', [2024, 2025, 2026, 2027], index=min(max(today.year - 2024, 0), 3))
        listed_month = st.selectbox('Listing month', list(range(1, 13)), index=today.month - 1)
        property_type = st.selectbox('Property type', PROPERTY_TYPES)

    st.subheader('Amenities')
    selected_amenities = st.multiselect('Select available amenities', AMENITIES)
    submitted = st.form_submit_button('Predict price', type='primary', use_container_width=True)

if submitted:
    row = {feature: 0 for feature in FEATURES}
    row.update({
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'size': size,
        'furnished': FURNISHING[furnished_label],
        'listed_year': listed_year,
        'listed_month': listed_month,
        'listed_date': pd.Timestamp(year=listed_year, month=listed_month, day=15, tz="UTC").timestamp(),
    })
    for prefix, choice in [('type_', property_type), ('city_', city), ('area_', area)]:
        key = prefix + choice
        if key in row:
            row[key] = 1
    for name in selected_amenities:
        for key in AMENITY_COLUMNS[name]:
            row[key] = 1

    input_data = pd.DataFrame([[row[name] for name in FEATURES]], columns=FEATURES)
    prediction = float(MODEL.predict(input_data)[0])
    st.success('Estimated price')
    st.metric('Predicted value', f'QAR {prediction:,.0f}')
    st.caption('This is an estimate; actual listing prices can differ.')

