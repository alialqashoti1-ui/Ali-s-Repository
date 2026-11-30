import streamlit as st

from datetime import date
from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(__file__).resolve().parent / "best_regressor.joblib"
LOADED = joblib.load(BASE_DIR / "best_regressor.joblib")

if isinstance(LOADED, dict) and "model" in LOADED:
    MODEL = LOADED["model"]
    FEATURES = LOADED.get("feature_names") or list(MODEL.feature_names_in_)
else:
    MODEL = LOADED
    FEATURES = list(MODEL.feature_names_in_)
LOCATIONS = json.loads((BASE_DIR / 'location_options.json').read_text())

PROPERTY_TYPES = [name.removeprefix('type_') for name in FEATURES if name.startswith('type_')]
AMENITIES = [name.removeprefix('amenity_') for name in FEATURES if name.startswith('amenity_')]
CITIES = LOCATIONS['cities']

st.set_page_config(page_title='Qatar Property Price Estimator', page_icon='🏠', layout='centered')
st.title('Qatar Property Price Estimator')
st.write('Enter a property’s details to estimate its price.')
loc_col1, loc_col2 = st.columns(2)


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
        size = st.number_input('Size (m²)', min_value=1, max_value=30000, value=120, step=1)
        furnished = st.selectbox(
            'Furnish code', [0, 1, 2], index=2
        )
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
        'furnished': furnished,
        'listed_year': listed_year,
        'listed_month': listed_month,
    })
    for prefix, choice in [('type_', property_type), ('city_', city), ('area_', area)]:
        key = prefix + choice
        if key in row:
            row[key] = 1
    for name in selected_amenities:
        for key in (name, 'amenity_' + name):
            if key in row:
                row[key] = 1

    input_data = pd.DataFrame([[row[name] for name in FEATURES]], columns=FEATURES)
    prediction = float(MODEL.predict(input_data)[0])
    st.success('Estimated price')
    st.metric('Predicted value', f'{prediction:,.0f}')
    st.caption('This is an estimate; actual listing prices can differ.')

