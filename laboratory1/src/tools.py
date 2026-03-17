from typing import Literal
from pydantic import BaseModel, Field
from langchain.tools import tool

class WeatherInput(BaseModel):
    units: Literal["celsius", "fahrenheit"] = Field(
        default="celsius",
        description="Temperature unit preference"
    )
    temperature: int = Field(
        description="Temperature value"
    )

class WeatherComparisonInput(BaseModel):
    city1_weather: WeatherInput = Field(
        description="Weather information for the first city"
    )
    city2_weather: WeatherInput = Field(
        description="Weather information for the second city"
    )

@tool("weather_difference", description="Calculate the difference in temperature between two cities.", args_schema=WeatherComparisonInput)
def weather_difference(city1_weather: WeatherInput, city2_weather: WeatherInput) -> str:
    temp1 = int(city1_weather.temperature)
    temp2 = int(city2_weather.temperature)
    difference = abs(temp1 - temp2)

    return f"The temperature difference between the two cities is {difference} degrees."