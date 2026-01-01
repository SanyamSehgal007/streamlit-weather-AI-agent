import streamlit as st
import requests
import nest_asyncio
import os

from pydantic import BaseModel
from pydantic_ai import Agent, RunContext, ModelSettings
from dotenv import load_dotenv

load_dotenv()

nest_asyncio.apply()

# -----------------------------------
# Output schema
# -----------------------------------
class WeatherForecast(BaseModel):
    location: str
    description: str
    temperature_celsius: float


# -----------------------------------
# Create AI Agent
# -----------------------------------
weather_agent = Agent(
    model="groq:llama-3.1-8b-instant",
    model_settings=ModelSettings(temperature=0.2),
    output_type=str,
    system_prompt=(
        "You are a helpful weather assistant. "
        "Use the 'get_weather_forecast' tool to fetch real weather data. "
        "Respond clearly and politely."
    )
)


# -----------------------------------
# Tool: Weather API
# -----------------------------------
@weather_agent.tool
def get_weather_forecast(ctx: RunContext, city: str) -> WeatherForecast:
    url = "https://api.openweathermap.org/data/2.5/weather"
    api_key = st.secrets.get("OPENWEATHER_API_KEY") or os.getenv("OPENWEATHER_API_KEY")

    params = {
        "q": city,
        "appid": api_key,
        "units": "metric"
    }

    response = requests.get(url, params=params)
    result = response.json()

    return WeatherForecast(
        location=result["name"],
        description=result["weather"][0]["description"].capitalize(),
        temperature_celsius=result["main"]["temp"]
    )


# -----------------------------------
# Streamlit UI
# -----------------------------------
st.set_page_config(page_title="Weather AI Assistant", page_icon="🌤")

st.title("🌤 AI Weather Assistant")
st.write("Ask about the weather in any city.")

city = st.text_input("Enter city name")

if st.button("Get Weather"):
    if city.strip() == "":
        st.warning("Please enter a city name.")
    else:
        with st.spinner("Fetching weather..."):
            try:
                result = weather_agent.run_sync(city)
                st.success("Weather fetched successfully!")
                st.markdown(f"### 📍 {result.output}")
            except Exception as e:
                st.error(f"Error: {str(e)}")
