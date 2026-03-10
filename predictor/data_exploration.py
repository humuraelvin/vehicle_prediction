import json
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px


_GEOJSON_PATH = "dummy-data/rwanda_districts.geojson"


def dataset_exploration(df):
    return df.head().to_html(
        classes="table table-bordered table-striped table-sm",
        float_format="%.2f",
        justify="center",
        index=False,
    )


def data_exploration(df):
    return df.describe().to_html(
        classes="table table-bordered table-striped table-sm",
        float_format="%.2f",
        justify="center",
    )


def create_rwanda_map(df):
    """
    Create a professional choropleth map of Rwanda with actual district boundaries.
    Shows district names, client counts, and color gradient.
    """
    geojson = json.load(open(_GEOJSON_PATH))

    # Count clients per district
    counts = df.groupby("district").size().reset_index(name="clients")

    # Create choropleth map
    fig = px.choropleth(
        counts,
        geojson=geojson,
        locations="district",
        featureidkey="properties.NAME_2",
        color="clients",
        color_continuous_scale="RdYlBu_r",  # Red (high) to Blue (low) - better color gradient
        title="<b>Vehicle Clients per District — Rwanda</b>"
    )

    fig.update_geos(fitbounds="locations", visible=False)

    # Get district centroids for labels
    centroids = []
    for f in geojson["features"]:
        coords = f["geometry"]["coordinates"]
        coords = coords[0] if f["geometry"]["type"] == "Polygon" else coords[0][0]

        lon = sum(c[0] for c in coords) / len(coords)
        lat = sum(c[1] for c in coords) / len(coords)

        centroids.append({"district": f["properties"]["NAME_2"], "lon": lon, "lat": lat})

    centroids = pd.DataFrame(centroids).merge(counts, on="district", how="left").fillna(0)

    # Add district labels with names and client counts
    fig.add_trace(go.Scattergeo(
        lon=centroids.lon,
        lat=centroids.lat,
        text=centroids.apply(lambda r: f"<b>{r.district}</b><br>{int(r.clients)}", axis=1),
        mode="text",
        textfont=dict(size=10, color="black"),
        showlegend=False
    ))

    fig.update_layout(height=700, margin=dict(l=0, r=0, t=50, b=0))

    return fig.to_html(full_html=False, include_plotlyjs=True)


# Calculate coefficient of variation
def calculate_coefficient_of_variation(data):
    """
    Calculate the coefficient of variation (CV) for a dataset.
    CV = (Standard Deviation / Mean) * 100
    """
    import numpy as np
    mean = np.mean(data)
    std = np.std(data)
    if mean == 0:
        return 0
    cv = (std / abs(mean)) * 100
    return round(cv, 2)


# Calculate metrics for clustering evaluation
def get_clustering_metrics(silhouette_score, df, features):
    """
    Calculate clustering metrics including coefficient of variation.
    """
    cv = calculate_coefficient_of_variation(df[features[0]].values)
    
    return {
        'silhouette_score': silhouette_score,
        'coefficient_of_variation': cv
    }
