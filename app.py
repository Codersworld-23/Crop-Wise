import os
import requests
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
import plotly.express as px
from scripts.weather import get_weather
from scripts.geolocation import get_coordinates
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError
from PIL import Image
import torch
import torchvision.transforms as transforms
import torch.nn as nn
from datetime import datetime, timedelta
import statsmodels.api as sm

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ----- App Title -----
st.set_page_config(page_title="CropWise", layout="wide")
st.title("🌾 Welcome To CropWise")

load_dotenv()

def get_groq_setting(name, default=""):
    try:
        secret_value = st.secrets.get(name, "")
    except StreamlitSecretNotFoundError:
        secret_value = ""
    return str(secret_value or os.getenv(name, default)).strip()


# ----- Image Upload Section -----
uploaded_image = st.file_uploader("📷 Upload an image of the diseased crop", type=["jpg", "png"])

if uploaded_image:
    st.image(uploaded_image, caption="Uploaded Image", use_container_width=True)
    
    # Paths - UPDATED
    MODEL_PATH = "models/new_crop_disease_resnet18.pth"
    CROP_ENCODER_PATH = "models/new_crop_encoder.pkl"  # Changed filename
    DISEASE_ENCODER_PATH = "models/new_disease_encoder.pkl"  # Changed filename

    # Set device and verify GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    else:
        print("Warning: GPU not detected. Prediction will run on CPU, which is slower.")

    # Load encoders - USING PICKLE NOW
    import pickle
    with open(CROP_ENCODER_PATH, "rb") as f:
        crop_encoder = pickle.load(f)
    with open(DISEASE_ENCODER_PATH, "rb") as f:
        disease_encoder = pickle.load(f)

    # Define transform - UPDATED TO MATCH TRAINING (160x160)
    transform = transforms.Compose([
        transforms.Resize((160, 160)),  # Changed from 224 to 160
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                            [0.229, 0.224, 0.225])
    ])

    # NEW MODEL CLASS - Must match training script exactly
    class DualHeadResNet(nn.Module):
        def __init__(self, backbone="resnet18", num_crops=10, num_diseases=15):
            super().__init__()
            # Using timm like in training
            import timm
            self.base = timm.create_model(backbone, pretrained=False)  # No pretrained weights
            in_features = self.base.num_features
            self.base.reset_classifier(0)  # Remove default classifier

            self.crop_head = nn.Linear(in_features, num_crops)
            self.disease_head = nn.Linear(in_features, num_diseases)

        def forward(self, x):
            feats = self.base(x)
            return self.crop_head(feats), self.disease_head(feats)

    # Load model - UPDATED
    num_crops = len(crop_encoder.classes_)
    num_diseases = len(disease_encoder.classes_)
    
    model = DualHeadResNet(backbone="resnet18", num_crops=num_crops, num_diseases=num_diseases)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()

    # Image prediction - UPDATED OUTPUT FORMAT
    image = Image.open(uploaded_image).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device, non_blocking=True)

    with torch.no_grad():
        crop_output, disease_output = model(input_tensor)  # Returns tuple now, not dict
        
        # Get predictions
        pred_crop_idx = crop_output.argmax(1).item()
        pred_disease_idx = disease_output.argmax(1).item()

        predicted_crop = crop_encoder.inverse_transform([pred_crop_idx])[0]
        predicted_disease = disease_encoder.inverse_transform([pred_disease_idx])[0]

    # Adjust disease name if "none"
    if predicted_disease == "none":
        predicted_disease = "healthy"

    # Store in session state (optional if used elsewhere)
    st.session_state["predicted_crop"] = predicted_crop
    st.session_state["predicted_disease"] = predicted_disease

    # Display prediction
    st.markdown("### 🧠 ML Prediction")
    st.success(f"🟢 Crop: **{predicted_crop.title()}**")
    st.error(f"🔴 Disease: **{predicted_disease.title()}**")
    


    # ----- AI-Based Treatment Advisory -----
    st.markdown("### 💊 AI-Based Treatment Advisory")

    def fetch_treatment_advisory(crop, disease):
        prompt = f"""Provide concise, bullet-point treatment advice for {disease} in {crop} crops.
    Include:
    - Recommended pesticides/fungicides
    - Application dosage
    - Optimal timing
    - Cultural control methods
    - Resistance management tips"""

        api_key = get_groq_setting("GROQ_API_KEY")
        if not api_key:
            st.error("Groq API key is missing. Configure GROQ_API_KEY in Streamlit Cloud Secrets or your local .env file.")
            return None

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

        default_model = "openai/gpt-oss-20b"
        model_name = get_groq_setting("GROQ_MODEL", default_model) or default_model
        attempted_model = model_name

        try:
            def request_advisory(model):
                payload = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": "You are an expert agronomist."},
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": 0.7,
                    "max_tokens": 512,
                    "top_p": 1,
                    "stop": None
                }
                result = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=(5, 30)
                )
                result.raise_for_status()
                return result.json()["choices"][0]["message"]["content"]

            try:
                return request_advisory(model_name)
            except requests.exceptions.HTTPError as exc:
                if exc.response is None or exc.response.status_code != 404 or model_name == default_model:
                    raise
                try:
                    error_info = exc.response.json().get("error", {})
                except ValueError:
                    error_info = {}
                error_message = str(error_info.get("message", "")).lower()
                if error_info.get("code") not in {"model_not_found", "not_found"} and "model" not in error_message:
                    raise
                st.warning(f"Configured Groq model '{model_name}' is unavailable; retrying with {default_model}.")
                attempted_model = default_model
                return request_advisory(default_model)
        except requests.exceptions.HTTPError as exc:
            status_code = exc.response.status_code if exc.response is not None else None
            if status_code == 401:
                st.error(
                    "Groq rejected the API key (401). Replace GROQ_API_KEY in Streamlit Cloud "
                    "App settings → Secrets, then restart/redeploy the app. For local runs, "
                    "update the key in .env. Do not share the key in chat."
                )
            elif status_code == 429:
                st.error("Groq rate limit or quota reached. Check the Groq account limits and try again later.")
            elif status_code == 404:
                st.error(
                    f"Groq could not find or allow model '{attempted_model}'. Set GROQ_MODEL to a model "
                    "available to your account, or remove that setting to use openai/gpt-oss-20b."
                )
            else:
                st.error(f"Groq API returned HTTP {status_code}. Check the Groq model and account configuration.")
            return None
        except requests.exceptions.RequestException as exc:
            st.error(f"Groq request failed ({type(exc).__name__}). Check network access and try again.")
            return None
        except (ValueError, KeyError, IndexError, TypeError):
            st.error("Groq returned an unexpected response; no treatment advice was displayed.")
            return None



    if st.button("🔍 Get AI Treatment Advisory"):
        with st.spinner("Fetching treatment advice..."):
            advice = fetch_treatment_advisory(predicted_crop, predicted_disease)
            if advice:
                st.write(advice)
            else:
                st.warning("No treatment advice could be retrieved.")


# ----- Location Input -----
st.markdown("---")
st.subheader("📍 Enter your location to get relevant insights")
location = st.text_input("Enter a city/town name")

if location:
    lat, lng = get_coordinates(location)
    weather = get_weather(location)

    if lat and lng and weather:
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Latitude", lat)
        with col2:
            st.metric("Longitude", lng)

        st.success(f"🌤️ Weather Summary: {weather['weather'][0]['description'].title()}")

        # ----- Dynamic Weather-Based Disease Insights -----
        with st.expander(" ☁ Smart Weather Insights", expanded=True):
            condition = weather["weather"][0]["main"].lower()
            description = weather["weather"][0]["description"].lower()
            temp = weather["main"]["temp"]
            humidity = weather["main"]["humidity"]
            wind_speed = weather["wind"]["speed"]

            # 🌤️ Visual weather summary with icons
            condition_emoji = {
                "clear": "☀️", "clouds": "☁️", "rain": "🌧️", "drizzle": "🌦️", "thunderstorm": "⛈️",
                "snow": "❄️", "mist": "🌫️", "fog": "🌫️", "haze": "🌫️"
            }
            emoji = condition_emoji.get(condition, "🌡️")

            st.subheader(f"{emoji} Current Weather Conditions")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("🌡 Temperature", f"{temp} °C")
            with col2:
                st.metric("💧 Humidity", f"{humidity} %")
            with col3:
                st.metric("🌬 Wind Speed", f"{wind_speed} m/s")

            st.caption(f"**Condition:** {condition.title()} | **Description:** {description.title()}")

            # 💡 Weather-Based Insights
            st.markdown("### 🧠 General Weather Based Disease Risk Insights")

            insight_shown = False

            if humidity > 80:
                st.warning("⚠️ High humidity detected. Fungal diseases like leaf rust and mildew may be more prevalent.")
                insight_shown = True
            if humidity > 80 and ("rain" in condition or "drizzle" in condition):
                st.error("🚨 Prolngged humidity and rainfall can accelerate the spread of fungal infections in crops.")
                insight_shown = True
            if temp < 15 and humidity > 70:
                st.info("🧊 Cold and damp conditions may increase risk of soil-borne pathogens like root rot.")
                insight_shown = True
            if wind_speed > 10:
                st.warning("🌬️ High wind speeds may promote the spread of airborne diseases like rust or blight.")
                insight_shown = True
            if condition in ["fog", "mist", "haze"]:
                st.warning("🌫️ Foggy or misty conditions detected. Watch for moisture-loving diseases like powdery mildew.")
                insight_shown = True
            if "light rain" in description:
                st.info("☔ Light rain can lead to dew formation, creating favorable conditions for early-stage fungal growth.")
                insight_shown = True
            if temp > 35 and humidity < 40:
                st.warning("🔥 Hot and dry weather may attract pests like aphids and mites.")
                insight_shown = True
            if not insight_shown:
                st.info("✅ No concerning weather-based disease risks detected under current conditions.")
    else:
        st.error("❌ Could not fetch weather or geolocation data.")

# ----- Visual Dashboard Section -----
st.markdown("---")
st.subheader("📊 Analytics Dashboard")

selected_tab = st.sidebar.radio("📂 Choose a section", ["Live Disease Risk Map", "Weather Analytics", "Crop Market vs Geostatistics"])

#######################################################################################################################################

if selected_tab == "Live Disease Risk Map":
    st.markdown("### 🌍 Live Disease Risk Map")

    from streamlit import cache_data

    if st.button("📡 Generate Real-Time Disease Risk Map"):
        try:
            region_df = pd.read_csv("data/IndianCities.csv")
            st.success("🗺️ Loaded city dataset successfully.")

            @st.cache_data(ttl=3600)
            def get_cached_weather(city):
                return get_weather(city)

            st.info("📡 Fetching weather data and assigning disease risk levels...")
            progress = st.progress(0)

            results = []
            for i, (_, row) in enumerate(region_df.iterrows()):
                city = row["City"]
                state = row["State"]
                lat = row["Latitude"]
                lng = row["Longitude"]

                weather = get_cached_weather(city)

                if weather:
                    temp = weather["main"]["temp"]
                    humidity = weather["main"]["humidity"]
                    wind = weather["wind"]["speed"]
                    desc = weather["weather"][0]["description"].title()

                    # --- Enhanced logic ---
                    if humidity > 85 and temp > 30 and wind < 5:
                        risk = "Very High"
                    elif humidity > 80 and temp > 25:
                        risk = "High"
                    elif 60 < humidity <= 80 and 20 < temp <= 30:
                        if wind < 7:
                            risk = "Medium"
                        else:
                            risk = "Low"
                    elif humidity < 40 and temp > 35:
                        risk = "Dry Heat Risk"
                    elif wind >= 12 and humidity < 50:
                        risk = "Wind-Pest Risk"
                    else:
                        risk = "Low"

                    results.append({
                        "region": city,
                        "state": state,
                        "lat": lat,
                        "lng": lng,
                        "temp": temp,
                        "humidity": humidity,
                        "wind": wind,
                        "description": desc,
                        "risk": risk
                    })
                else:
                    results.append({
                        "region": city,
                        "state": state,
                        "lat": lat,
                        "lng": lng,
                        "temp": None,
                        "humidity": None,
                        "wind": None,
                        "description": "Unavailable",
                        "risk": "Unknown"
                    })

                progress.progress((i + 1) / len(region_df))

            progress.empty()

            weather_df = pd.DataFrame(results)

            color_map = {
                "Very High": "darkred",
                "High": "red",
                "Medium": "orange",
                "Low": "green",
                "Dry Heat Risk": "purple",
                "Wind-Pest Risk": "blue",
                "Unknown": "gray"
            }

            fig = px.scatter_map(
                weather_df,
                lat="lat",
                lon="lng",
                color="risk",
                color_discrete_map=color_map,
                hover_name="region",
                hover_data={
                    "state": True,
                    "temp": ":.1f°C",
                    "humidity": ":.1f%",
                    "wind": ":.1f km/h",
                    "description": True,
                    "risk": True,
                    "lat": False,
                    "lng": False
                },
                size=[10] * len(weather_df),
                size_max=10,
                zoom=5,
                height=600,
                title="<b>🌱 Real-Time Crop Disease Risk by Region</b>",
            )

            fig.update_traces(
                marker=dict(opacity=0.85, sizemode='diameter', size=16),
                selector=dict(mode='markers')
            )

            fig.update_traces(
                hovertemplate=(
                    "<b>%{hovertext}</b><br>"
                    "<b>%{customdata[0]}</b><br>"
                    "<b>Temp:</b> %{customdata[1]}<br>"
                    "<b>Humidity:</b> %{customdata[2]}<br>"
                    "<b>Wind:</b> %{customdata[3]}<br>"
                    "<b>Conditions:</b> %{customdata[4]}<br>"
                    "<b>Risk:</b> %{customdata[5]}<extra></extra>"
                )
            )

            fig.update_layout(
                mapbox_style="stamen-terrain",
                margin={"r": 0, "t": 60, "l": 0, "b": 0},
                hovermode="closest",
                legend_title_text="<b>Disease Risk</b>",
                plot_bgcolor="rgba(0,0,0,0)",
                mapbox=dict(
                    bearing=0,
                    pitch=0,
                    zoom=4,
                    center=dict(lat=20.5937, lon=78.9629)
                )
            )

            st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.error(f"❌ Failed to load or process map: {str(e)}")
    else:
        st.info("👆 Click the button above to generate the disease risk map.")

###########################################################################################################################################

elif selected_tab == "Weather Analytics":
    st.markdown("### 🌤️ Weather Trends & Insights")

    # Load city data
    try:
        city_coords = pd.read_csv("data/IndianCities.csv")
        city = st.selectbox("Select a Region to Analyze", 
                            options=sorted(city_coords["City"].unique()),
                            index=None,
                            placeholder="Choose a city...")

        if not city:
            st.info("Please select a city out of the agri prone cities available here to begin analysis")
            st.stop()

    except Exception as e:
        st.error("⚠️ Could not load city database. Please check the data file.")
        st.stop()

    # Get coordinates
    try:
        row = city_coords[city_coords["City"] == city].iloc[0]
        lat, lon = row["Latitude"], row["Longitude"]
        st.success(f"📍 Analyzing **{city}** (Lat: {lat:.4f}, Lon: {lon:.4f})")
    except Exception as e:
        st.error(f"🚨 Could not find coordinates for {city}")
        st.stop()

    # ===== WEATHER ANALYSIS =====
    st.subheader("⛅ Weather Conditions")

    def get_safe_weather(lat, lon, days=30):
        base_params = {
            "latitude": lat,
            "longitude": lon,
            "daily": ["temperature_2m_max", "temperature_2m_min", "precipitation_sum"],
            "past_days": days,
            "timezone": "auto"
        }

        try:
            response = requests.get("https://api.open-meteo.com/v1/forecast", params=base_params, timeout=10)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            st.error(f"Weather API error: {str(e)}")
            return None

    try:
        with st.spinner("Loading weather data..."):
            weather_data = get_safe_weather(lat, lon)

            if weather_data and "daily" in weather_data:
                weather_df = pd.DataFrame({
                    "date": pd.to_datetime(weather_data["daily"]["time"]),
                    "temp_max": weather_data["daily"]["temperature_2m_max"],
                    "temp_min": weather_data["daily"]["temperature_2m_min"],
                    "precipitation": weather_data["daily"].get("precipitation_sum", [0]*len(weather_data["daily"]["time"]))
                })

                # Temperature visualization
                st.subheader("🌡️ Temperature Trends")
                fig_temp = px.line(weather_df, x="date", y=["temp_max", "temp_min"],
                                   title=f"Temperature Trend in {city}",
                                   labels={"value": "Temperature (°C)", "date": "Date"})
                st.plotly_chart(fig_temp, use_container_width=True)

                # Precipitation visualization
                st.subheader("🌧️ Rainfall Patterns")
                fig_rain = px.bar(weather_df, x="date", y="precipitation",
                                  title=f"Daily Rainfall in {city} (mm)")
                st.plotly_chart(fig_rain, use_container_width=True)

                # Heatmap
                st.subheader("🌡️ Temperature vs Rainfall Heatmap")
                heatmap_df = weather_df.copy()
                heatmap_df["temp_avg"] = heatmap_df[["temp_max", "temp_min"]].mean(axis=1)
                fig_heatmap = px.density_heatmap(heatmap_df, x="temp_avg", y="precipitation",
                                                 nbinsx=30, nbinsy=30,
                                                 title="Heatmap: Avg Temp vs Precipitation",
                                                 labels={"temp_avg": "Average Temp (°C)", "precipitation": "Rainfall (mm)"})
                st.plotly_chart(fig_heatmap, use_container_width=True)


                # Summary Metrics
                st.subheader("📊 Summary Insights")
                cols = st.columns(3)
                metrics = [
                    ("🌡️ Avg Temp", f"{weather_df[['temp_max','temp_min']].mean().mean():.1f}°C"),
                    ("🔥 Max Temp", f"{weather_df['temp_max'].max():.1f}°C"),
                    ("🌧️ Total Rain", f"{weather_df['precipitation'].sum():.1f} mm")
                ]

                for col, (label, value) in zip(cols, metrics):
                    col.metric(label, value)

            else:
                st.warning("Weather data unavailable. Try again later.")

    except Exception as e:
        st.error(f"Weather data error: {str(e)}")

###########################################################################################################################################

# ===== CROP MARKET ANALYTICS =====
elif selected_tab == "Crop Market vs Geostatistics":

    # Load IndianCities.csv
    @st.cache_data
    def load_cities():
        cities_df = pd.read_csv("data/IndianCities.csv")
        # Standardize City names to title case and strip spaces
        cities_df["City"] = cities_df["City"].str.strip().str.title()
        return cities_df

    # Fetch states from CSV
    def get_states():
        cities_df = load_cities()
        return sorted(cities_df["State"].unique())

    # Fetch cities for a given state
    def get_cities(state):
        cities_df = load_cities()
        return sorted(cities_df[cities_df["State"] == state]["City"].tolist())

    def _market_matches_apmc(market_name, apmc_name):
        market = str(market_name).strip().lower().removesuffix(" apmc").strip()
        apmc = apmc_name.strip().lower()
        market_key = market.replace(" ", "")
        apmc_key = apmc.replace(" ", "")
        return market_key in {apmc_key, f"{apmc_key}city", f"{apmc_key}city({apmc_key})"}

    MANDI_API_URL = "https://api.dharun.dev/v1/mandi"

    def _mandi_api_get(params):
        try:
            resp = requests.get(MANDI_API_URL, params=params, timeout=(5, 15))
            resp.raise_for_status()
            payload = resp.json()
        except requests.exceptions.RequestException as exc:
            st.warning(f"Live mandi API request failed ({type(exc).__name__}).")
            return None
        except ValueError:
            st.warning("Live mandi API returned invalid JSON.")
            return None
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            st.warning("Live mandi API returned an unexpected response.")
            return None
        return payload["data"]

    def _fallback_market_df(state_name="", apmc_name="", commodity_name=""):
        rows = [
            {"state": "Haryana", "apmc": "Rohtak", "commodity": "Tomato", "min_price": 1450, "max_price": 1980, "modal_price": 1720, "commodity_arrivals": 280, "commodity_traded": 255, "Commodity_Uom": "Quintal", "created_at": "2025-04-10"},
            {"state": "Haryana", "apmc": "Rohtak", "commodity": "Wheat", "min_price": 2280, "max_price": 2510, "modal_price": 2400, "commodity_arrivals": 520, "commodity_traded": 490, "Commodity_Uom": "Quintal", "created_at": "2025-04-09"},
            {"state": "Haryana", "apmc": "Karnal", "commodity": "Rice", "min_price": 3100, "max_price": 3480, "modal_price": 3290, "commodity_arrivals": 460, "commodity_traded": 440, "Commodity_Uom": "Quintal", "created_at": "2025-04-10"},
            {"state": "Haryana", "apmc": "Hisar", "commodity": "Cotton", "min_price": 6850, "max_price": 7420, "modal_price": 7140, "commodity_arrivals": 350, "commodity_traded": 330, "Commodity_Uom": "Quintal", "created_at": "2025-04-10"},
            {"state": "Haryana", "apmc": "Hisar", "commodity": "Wheat", "min_price": 2260, "max_price": 2490, "modal_price": 2380, "commodity_arrivals": 610, "commodity_traded": 580, "Commodity_Uom": "Quintal", "created_at": "2025-04-09"},
            {"state": "Haryana", "apmc": "Ambala", "commodity": "Maize", "min_price": 2080, "max_price": 2350, "modal_price": 2210, "commodity_arrivals": 320, "commodity_traded": 305, "Commodity_Uom": "Quintal", "created_at": "2025-04-10"},
            {"state": "Haryana", "apmc": "Panipat", "commodity": "Paddy", "min_price": 2500, "max_price": 2820, "modal_price": 2680, "commodity_arrivals": 410, "commodity_traded": 390, "Commodity_Uom": "Quintal", "created_at": "2025-04-10"},
            {"state": "Uttar Pradesh", "apmc": "Lucknow", "commodity": "Wheat", "min_price": 2250, "max_price": 2480, "modal_price": 2360, "commodity_arrivals": 420, "commodity_traded": 395, "Commodity_Uom": "Quintal", "created_at": "2025-04-10"},
            {"state": "Uttar Pradesh", "apmc": "Kanpur", "commodity": "Potato", "min_price": 1100, "max_price": 1450, "modal_price": 1280, "commodity_arrivals": 610, "commodity_traded": 580, "Commodity_Uom": "Quintal", "created_at": "2025-04-10"},
            {"state": "Gujarat", "apmc": "Ahmedabad", "commodity": "Cotton", "min_price": 6800, "max_price": 7350, "modal_price": 7100, "commodity_arrivals": 310, "commodity_traded": 290, "Commodity_Uom": "Quintal", "created_at": "2025-04-10"},
            {"state": "Gujarat", "apmc": "Surat", "commodity": "Tomato", "min_price": 1400, "max_price": 1950, "modal_price": 1680, "commodity_arrivals": 275, "commodity_traded": 250, "Commodity_Uom": "Quintal", "created_at": "2025-04-10"},
            {"state": "Maharashtra", "apmc": "Pune", "commodity": "Onion", "min_price": 1550, "max_price": 2100, "modal_price": 1820, "commodity_arrivals": 540, "commodity_traded": 510, "Commodity_Uom": "Quintal", "created_at": "2025-04-10"},
            {"state": "Maharashtra", "apmc": "Nagpur", "commodity": "Cotton", "min_price": 6900, "max_price": 7400, "modal_price": 7150, "commodity_arrivals": 290, "commodity_traded": 270, "Commodity_Uom": "Quintal", "created_at": "2025-04-10"},
            {"state": "Punjab", "apmc": "Ludhiana", "commodity": "Wheat", "min_price": 2300, "max_price": 2520, "modal_price": 2410, "commodity_arrivals": 780, "commodity_traded": 740, "Commodity_Uom": "Quintal", "created_at": "2025-04-10"},
            {"state": "Andhra Pradesh", "apmc": "Kakinada", "commodity": "Rice", "min_price": 2950, "max_price": 3400, "modal_price": 3180, "commodity_arrivals": 460, "commodity_traded": 430, "Commodity_Uom": "Quintal", "created_at": "2025-04-10"},
            {"state": "Karnataka", "apmc": "Bengaluru", "commodity": "Tomato", "min_price": 1500, "max_price": 2050, "modal_price": 1780, "commodity_arrivals": 390, "commodity_traded": 365, "Commodity_Uom": "Quintal", "created_at": "2025-04-10"},
            {"state": "Rajasthan", "apmc": "Jaipur", "commodity": "Maize", "min_price": 2050, "max_price": 2320, "modal_price": 2190, "commodity_arrivals": 340, "commodity_traded": 320, "Commodity_Uom": "Quintal", "created_at": "2025-04-10"},
        ]
        df = pd.DataFrame(rows)
        if state_name and state_name != "All":
            df = df[df["state"].str.lower() == state_name.lower()]
        if apmc_name and apmc_name != "All":
            df = df[df["apmc"].str.lower() == apmc_name.lower()]
        if commodity_name and commodity_name != "All":
            df = df[df["commodity"].str.lower() == commodity_name.lower()]
        return df

    # Fetch commodity list based on filters
    def fetch_commodity_list(state_name, apmc_name):
        params = {"limit": 1000}
        if state_name and state_name != "All":
            params["state"] = state_name
        if apmc_name and apmc_name != "All":
            params["district"] = apmc_name
            params["market"] = apmc_name
        records = _mandi_api_get(params)
        if records is not None:
            if apmc_name and apmc_name != "All":
                records = [
                    record for record in records
                    if _market_matches_apmc(record.get("market", ""), apmc_name)
                ]
            commodities = sorted({r["commodity"] for r in records if r.get("commodity")})
            if commodities:
                return commodities
        return sorted(_fallback_market_df(state_name, apmc_name)["commodity"].unique().tolist())

    # Fetch trade data
    def fetch_trade_data(state_name, apmc_name, commodity_name, from_date, to_date):
        requested_days = pd.date_range(from_date, to_date, freq="D")
        if requested_days.empty:
            st.error("The start date must be on or before the end date.")
            return pd.DataFrame()

        base_params = {"limit": 1000}
        if state_name and state_name != "All":
            base_params["state"] = state_name
        if apmc_name and apmc_name != "All":
            base_params["district"] = apmc_name
            base_params["market"] = apmc_name
        if commodity_name and commodity_name != "All":
            base_params["commodity"] = commodity_name

        records = []
        api_failed = False
        for day in requested_days:
            params = {**base_params, "date": day.strftime("%Y-%m-%d")}
            day_records = _mandi_api_get(params)
            if day_records is None:
                api_failed = True
                break
            records.extend(day_records)

        if api_failed:
            st.info("Showing sample market data because the live API is unavailable.")
        elif not records:
            st.info("No live mandi records matched those filters and dates.")
            return pd.DataFrame()

        if records and not api_failed:
            df = pd.DataFrame(records).rename(columns={"market": "apmc", "date": "created_at"})
            if state_name and state_name != "All":
                df = df[df["state"].astype(str).str.strip().str.lower() == state_name.strip().lower()]
            if apmc_name and apmc_name != "All":
                if "district" in df.columns:
                    df = df[df["district"].astype(str).str.strip().str.lower() == apmc_name.strip().lower()]
                df = df[df["apmc"].apply(lambda market: _market_matches_apmc(market, apmc_name))]
            if commodity_name and commodity_name != "All":
                df = df[df["commodity"].astype(str).str.strip().str.lower() == commodity_name.strip().lower()]
            if df.empty:
                st.info("No live mandi records matched those exact filters and dates.")
                return pd.DataFrame()
            df["data_source"] = "Live Mandi API (Agmarknet data)"
            return df

        fallback_df = _fallback_market_df(state_name, apmc_name, commodity_name)
        if not fallback_df.empty:
            fallback_df["data_source"] = "Sample fallback"
            return fallback_df
        st.warning("No sample data is available for the selected state, city, and commodity.")
        return pd.DataFrame()


    # Format number with commas
    def number_format(num):
        try:
            num = str(int(float(num)))
            if len(num) == 4:
                return f"{num[:1]},{num[1:]}"
            elif len(num) == 5:
                return f"{num[:2]},{num[2:]}"
            elif len(num) == 6:
                return f"{num[:1]},{num[1:4]},{num[4:]}"
            elif len(num) == 7:
                return f"{num[:2]},{num[2:5]},{num[5:]}"
            elif len(num) == 8:
                return f"{num[:1]},{num[1:4]},{num[4:7]},{num[7:]}"
            return num
        except:
            return str(num)

    # Calculate confidence interval
    def calculate_confidence_interval(data, confidence=0.95):
        n = len(data)
        mean = np.mean(data)
        std_err = stats.sem(data)
        interval = std_err * stats.t.ppf((1 + confidence) / 2, n - 1)
        return mean, mean - interval, mean + interval

    # Clean APMC names by removing common suffixes
    def clean_apmc_name(apmc):
        if pd.isna(apmc):
            return apmc
        # Remove common suffixes (case-insensitive) and normalize
        cleaned = apmc.strip()
        cleaned = cleaned.replace(" APMC", "").replace(" Market", "").replace(" Agri Market", "").replace(" GRAIN", "").replace(" F AND V", "")
        # Convert to title case to match IndianCities.csv
        return cleaned.title().strip()

    # Function for the Crop Market vs Geostatistics tab
    def crop_market_geostatistics_tab():
        st.header("💰 Crop Market vs Geostatistics")
        
        # Load cities data
        cities_df = load_cities()
        
        # User inputs within the tab
        col1, col2 = st.columns(2)
        with col1:
            state = st.selectbox("Select State", ["All"] + get_states())
        with col2:
            if state != "All":
                cities = get_cities(state)
            else:
                cities = []
            city = st.selectbox("Select City (APMC)", ["All"] + cities)
        
        col3, col4 = st.columns(2)
        with col3:
            today = datetime.today().replace(hour=0, minute=0, second=0, microsecond=0)  # Current date
            min_from_date = today - timedelta(days=30)  # Allow 30 days back
            from_date = st.date_input("From Date", min_value=min_from_date, max_value=today, 
                                    value=today - timedelta(days=7))  # Default to 7 days ago
        with col4:
            to_date = st.date_input("To Date", min_value=min_from_date, max_value=today, 
                                    value=today)  # Default to today
        
        # Fetch commodities
        commodities = fetch_commodity_list(state if state != "All" else "", 
                                        city if city != "All" else "")
        commodity = st.selectbox("Select Commodity", ["All"] + commodities)
        st.caption("Live prices are sourced from Agmarknet via the Mandi API; historical records are available for the most recent 30 days.")
        
        # Fetch data button
        if st.button("Fetch Data"):
            trade_df = fetch_trade_data(state if state != "All" else "", 
                                    city if city != "All" else "", 
                                    commodity if commodity != "All" else "", 
                                    from_date.strftime("%Y-%m-%d"), 
                                    to_date.strftime("%Y-%m-%d"))
            
            if not trade_df.empty:
                st.session_state["trade_df"] = trade_df
                if trade_df["data_source"].iloc[0].startswith("Live Mandi API"):
                    st.success("Live market data fetched successfully from Agmarknet.")
                else:
                    st.warning("Sample data loaded; this is not live market data.")
            else:
                st.error("No data found for the selected filters.")
                st.session_state["trade_df"] = pd.DataFrame()
        
        # Display data if available
        if "trade_df" in st.session_state and not st.session_state["trade_df"].empty:
            trade_df = st.session_state["trade_df"]
            
            # Convert price columns to numeric
            for col in ["min_price", "modal_price", "max_price", "commodity_arrivals", "commodity_traded"]:
                if col in trade_df.columns:
                    trade_df[col] = pd.to_numeric(trade_df[col], errors="coerce")
            
            # Clean APMC names
            trade_df["cleaned_apmc"] = trade_df["apmc"].apply(clean_apmc_name)
            
            # Warn about cleaned APMC names not in IndianCities.csv
            unmatched_apmcs = trade_df[~trade_df["cleaned_apmc"].isin(cities_df["City"])]["cleaned_apmc"].unique()
            if len(unmatched_apmcs) > 0:
                st.warning(f"Cleaned APMC names not found in IndianCities.csv: {', '.join(unmatched_apmcs)}. These will not appear in geospatial visualizations. Consider adding them to the CSV.")
            
            
            # Display raw data
            st.subheader("Trade Data")
            display_cols = [c for c in ["state", "apmc", "commodity", "min_price", "modal_price",
                                        "max_price", "commodity_arrivals", "commodity_traded", "Commodity_Uom",
                                        "created_at", "data_source"]
                            if c in trade_df.columns]
            st.dataframe(trade_df[display_cols])
            
            # Visualizations
            st.subheader("Visualizations")
            
            # Line Chart: Price trends over time
            if "created_at" in trade_df.columns and "modal_price" in trade_df.columns:
                trade_df["created_at"] = pd.to_datetime(trade_df["created_at"])
                fig = px.line(trade_df, x="created_at", y=["min_price", "modal_price", "max_price"], 
                            color="commodity", title="Price Trends Over Time",
                            labels={"created_at": "Date", "value": "Price (Rs.)", "variable": "Price Type"})
                st.plotly_chart(fig)
                
            # Area Chart: Modal price over time
            fig = px.area(trade_df, x="created_at", y="modal_price",
              title=f"Modal Price Area Chart for {commodity}",
              labels={"created_at": "Date", "modal_price": "Modal Price (Rs.)"})
            st.plotly_chart(fig)

            # Heatmap: Correlation between numerical variables
            st.subheader("Correlation Heatmap")
            numeric_cols = [c for c in ["min_price", "modal_price", "max_price", "commodity_arrivals", "commodity_traded"] if c in trade_df.columns]
            if len(numeric_cols) >= 2 and len(trade_df) > 1:
                corr_matrix = trade_df[numeric_cols].corr()
                fig, ax = plt.subplots()
                sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
                ax.set_title("Correlation Heatmap of Trade Metrics")
                st.pyplot(fig)
            else:
                st.info("Not enough data or numeric columns to compute a correlation heatmap.")
            
            # Box Plot: Modal price distribution
            if "modal_price" in trade_df.columns:
                st.subheader("Box Plot: Modal Price Distribution")
                if commodity == "All" and "commodity" in trade_df.columns:
                    fig = px.box(trade_df, x="commodity", y="modal_price", 
                                title="Modal Price Distribution by Commodity",
                                labels={"modal_price": "Modal Price (Rs.)", "commodity": "Commodity"})
                else:
                    fig = px.box(trade_df, x="created_at", y="modal_price", 
                                title="Modal Price Distribution by Date",
                                labels={"modal_price": "Modal Price (Rs.)", "created_at": "Date"})
                st.plotly_chart(fig)

            
            # 3D Scatter Plot: Modal price, arrivals, and traded
            if all(col in trade_df.columns for col in ["modal_price", "commodity_arrivals", "commodity_traded", "commodity"]):
                st.subheader("3D Scatter Plot: Price, Arrivals, and Traded Volume")
                fig = px.scatter_3d(trade_df, x="commodity_arrivals", y="commodity_traded", z="modal_price", 
                                    color="commodity", title="3D Scatter: Arrivals, Traded, and Modal Price",
                                    labels={"commodity_arrivals": "Arrivals", "commodity_traded": "Traded", 
                                            "modal_price": "Modal Price (Rs.)"})
                st.plotly_chart(fig)
            
            
            # Calendar Heatmap: Modal Prices
            import calplot
            st.subheader("Calendar Heatmap: Modal Prices")
            trade_df["created_at"] = pd.to_datetime(trade_df["created_at"])
            daily_avg = trade_df.groupby(trade_df["created_at"].dt.date)["modal_price"].mean()
            daily_avg.index = pd.to_datetime(daily_avg.index)
            fig, ax = calplot.calplot(daily_avg)
            st.pyplot(fig)


            # Parallel Coordinates Plot: Multivariate analysis
            st.subheader("Parallel Coordinates Plot (Multivariate Analysis)")
            if all(col in trade_df.columns for col in ["min_price", "modal_price", "max_price", "commodity_arrivals", "commodity_traded"]):
                plot_df = trade_df[["min_price", "modal_price", "max_price", "commodity_arrivals", "commodity_traded", "commodity"]].dropna()
                if len(plot_df) > 1:
                    for col in numeric_cols:
                        plot_df[col] = (plot_df[col] - plot_df[col].min()) / (plot_df[col].max() - plot_df[col].min())
                    fig = px.parallel_coordinates(plot_df, color="modal_price",
                                                labels={"min_price": "Min Price", "modal_price": "Modal Price",
                                                        "max_price": "Max Price", "commodity_arrivals": "Arrivals",
                                                        "commodity_traded": "Traded"},
                                                title="Parallel Coordinates: Trade Metrics")
                    st.plotly_chart(fig)
                else:
                    st.warning("Not enough data to plot parallel coordinates. Requires at least 2 complete rows.")


            # Statistical Analysis
            st.subheader("Statistical Analysis")
            
            # Linear Regression
            if "commodity_arrivals" in trade_df.columns and "modal_price" in trade_df.columns:
                X = trade_df["commodity_arrivals"].dropna()
                y = trade_df["modal_price"].dropna()
                if len(X) > 1 and len(y) > 1:
                    X = sm.add_constant(X)
                    model = sm.OLS(y, X).fit()
                    st.write("### Linear Regression: Commodity Arrivals vs. Modal Price")
                    st.write(model.summary())

                    fig, ax = plt.subplots()
                    sns.regplot(x="commodity_arrivals", y="modal_price", data=trade_df, ax=ax)
                    ax.set_title("Regression: Arrivals vs. Modal Price")
                    ax.set_xlabel("Commodity Arrivals")
                    ax.set_ylabel("Modal Price (Rs.)")
                    st.pyplot(fig)
                else:
                    st.warning("Insufficient data for linear regression. At least 2 observations are required.")

                    
            # T-Test: Between Time Periods
            if "created_at" in trade_df.columns and "modal_price" in trade_df.columns:
                trade_df["created_at"] = pd.to_datetime(trade_df["created_at"])
                unique_dates = sorted(trade_df["created_at"].dt.date.unique())
                
                if len(unique_dates) >= 4:
                    # Midpoint selection for splitting
                    default_split_date = unique_dates[len(unique_dates) // 2]
                    split_date = st.date_input("Select date to split periods for T-Test", value=default_split_date)

                    group1 = trade_df[trade_df["created_at"].dt.date <= split_date]["modal_price"].dropna()
                    group2 = trade_df[trade_df["created_at"].dt.date > split_date]["modal_price"].dropna()

                    st.write("### T-Test: Modal Prices Between Selected Time Periods")
                    st.write(f"Comparing dates up to and including **{split_date}** vs. after **{split_date}**")

                    if len(group1) > 1 and len(group2) > 1:
                        t_stat, p_value = stats.ttest_ind(group1, group2)
                        st.write(f"T-Statistic: `{t_stat:.4f}`, P-Value: `{p_value:.4f}`")
                        if p_value < 0.05:
                            st.success("✅ Significant difference in modal prices between the two time periods (p < 0.05).")
                        else:
                            st.info("ℹ️ No significant difference in modal prices between the two time periods (p ≥ 0.05).")
                    else:
                        st.warning("⚠️ Not enough data in one or both groups to perform T-Test (at least 2 entries each required).")
                else:
                    st.warning("⚠️ Not enough distinct dates to split into two periods for T-Test.")



            # Confidence Intervals
            if "modal_price" in trade_df.columns:
                st.write("### Confidence Intervals: Modal Price")
                if commodity == "All" and "commodity" in trade_df.columns:
                    for comm in trade_df["commodity"].unique():
                        prices = trade_df[trade_df["commodity"] == comm]["modal_price"].dropna()
                        if len(prices) > 1:
                            mean, ci_lower, ci_upper = calculate_confidence_interval(prices)
                            st.write(f"{comm}: Mean = {mean:.2f} Rs., 95% CI = [{ci_lower:.2f}, {ci_upper:.2f}] Rs.")
                        elif len(prices) == 1:
                            st.info(f"{comm}: Only one price value available. Cannot compute confidence interval.")
                elif city == "All" and "apmc" in trade_df.columns:
                    for apmc in trade_df["apmc"].unique():
                        prices = trade_df[trade_df["apmc"] == apmc]["modal_price"].dropna()
                        if len(prices) > 1:
                            mean, ci_lower, ci_upper = calculate_confidence_interval(prices)
                            st.write(f"{apmc}: Mean = {mean:.2f} Rs., 95% CI = [{ci_lower:.2f}, {ci_upper:.2f}] Rs.")
                        elif len(prices) == 1:
                            st.info(f"{apmc}: Only one price value available. Cannot compute confidence interval.")
                else:
                    prices = trade_df["modal_price"].dropna()
                    if len(prices) > 1:
                        mean, ci_lower, ci_upper = calculate_confidence_interval(prices)
                        st.write(f"Selected Data: Mean = {mean:.2f} Rs., 95% CI = [{ci_lower:.2f}, {ci_upper:.2f}] Rs.")
                    elif len(prices) == 1:
                        st.info("Only one modal price value available. Confidence interval cannot be calculated.")

    crop_market_geostatistics_tab()

# ----- Footer -----
st.markdown("---")
st.caption("© 2025 Crop Disease Analytics | Built with Streamlit")
