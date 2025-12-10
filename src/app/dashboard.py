"""Streamlit dashboard that reads housing data from SQLite and shows quick insights."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

BASE_DIR = Path(__file__).resolve().parents[2]
DB_PATH = BASE_DIR / "housing.db"


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    if not DB_PATH.exists():
        st.error("Database not found. Run `python src/main.py` first to create it.")
        return pd.DataFrame()
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query("SELECT * FROM listings", conn)
    return df


def draw_map(df: pd.DataFrame) -> None:
    if df.empty:
        return
    layer = pdk.Layer(
        "HeatmapLayer",
        data=df,
        get_position="[longitude, latitude]",
        get_weight="price",
        radius_pixels=60,
    )
    view_state = pdk.ViewState(
        latitude=df["latitude"].mean(),
        longitude=df["longitude"].mean(),
        zoom=9,
        pitch=45,
    )
    deck = pdk.Deck(
        map_style="mapbox://styles/mapbox/light-v11",
        layers=[layer],
        initial_view_state=view_state,
    )
    st.pydeck_chart(deck)


def main() -> None:
    st.set_page_config(page_title="Housing Price Monitor", layout="wide")
    st.title("Housing Price Monitor")
    st.caption("Simple SQLite + ML demo for real-estate analytics")

    df = load_data()
    if df.empty:
        st.stop()

    city_filter = st.multiselect("בחרי עיר", options=sorted(df["city"].unique()), default=None)
    filtered = df[df["city"].isin(city_filter)] if city_filter else df

    col1, col2, col3 = st.columns(3)
    col1.metric("Listings", len(filtered))
    col2.metric("Avg price", f"₪{filtered['price'].mean():,.0f}")
    col3.metric("Avg price per sqm", f"₪{filtered['price_per_sqm'].mean():,.0f}")

    st.subheader("Heat map")
    draw_map(filtered)

    st.subheader("Average price by city")
    avg_city = (
        filtered.groupby("city")[["price"]].mean().round().astype(int).reset_index().rename(columns={"price": "avg_price"})
    )
    st.dataframe(avg_city, use_container_width=True)

    st.subheader("Raw data")
    st.dataframe(filtered, use_container_width=True)


if __name__ == "__main__":
    main()
