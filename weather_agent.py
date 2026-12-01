"""
A minimal Claude agent with three custom tools:
  get_weather     (now/today)        - defined here
  get_forecast    (tomorrow onward)  - defined here
  get_air_quality (pollution/haze)   - defined in air_quality.py
Their jobs sit side by side on purpose, so you can test how the agent picks
between neighbouring tools (see tool_choice_eval.py).
Weather data comes from Open-Meteo (https://open-meteo.com) - free, no API key.
"""

import datetime
import json
import sys

import anthropic

from air_quality import AIR_QUALITY_TOOL, get_air_quality
from common import ToolError, geocode, http_get_json, place_label

MODEL = "claude-opus-5-5"

# ---------------------------------------------------------------------------
# 1. THE TOOL DEFINITION - this is everything Claude knows about the tool.
#    Name, description (what + WHEN + what it returns), and a JSON Schema.
# ---------------------------------------------------------------------------
WEATHER_TOOL = {
    "name": "get_weather",
    "description": (
        "Get the current weather and today's forecast for a place. "
        "Call this when the user asks about weather right now, tonight, or later today - "
        "temperature, rain, wind, or what to wear or bring today. Do not guess weather from memory. "
        "Accepts a city name (optionally with country, e.g. 'Paris, France'). "
        "Returns JSON with the resolved location name (check it matches what the "
        "user meant), current conditions, and today's high/low and rain chance. "
        "Covers today only: for tomorrow or any later day use get_forecast instead. "
        "For haze, pollution, or air quality use get_air_quality. "
        "Neither weather tool has historical weather."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": "City name, optionally with country or region, e.g. 'Seattle' or 'Sydney, Australia'.",
            },
            "units": {
                "type": "string",
                "enum": ["celsius", "fahrenheit"],
                "description": "Temperature units. Default 'celsius'; use 'fahrenheit' for US users or if asked.",
            },
        },
        "required": ["location"],
        "additionalProperties": False,
    },
    "strict": True,  # guarantees Claude's input matches the schema exactly
}

FORECAST_TOOL = {
    "name": "get_forecast",
    "description": (
        "Get a day-by-day weather forecast for a place, starting TOMORROW, up to 14 days ahead. "
        "Call this when the user asks about tomorrow, a specific future date or weekday, "
        "'this weekend', 'next week', or what to pack for an upcoming trip. "
        "Does NOT include today or current conditions - use get_weather for those "
        "(call both if the user asks about today and later days). "
        "Cannot see further than 14 days ahead and has no historical weather. "
        "Returns JSON with the resolved location name and one entry per day: date, weekday, "
        "conditions, high/low, rain chance, and expected rainfall."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": "City name, optionally with country or region, e.g. 'Penang' or 'Kyoto, Japan'.",
            },
            "days": {
                "type": "integer",
                "description": (
                    "How many days to return, starting tomorrow, from 1 to 14. "
                    "Use 1 for 'tomorrow'; use enough days to reach the latest date the user mentions."
                ),
            },
            "units": {
                "type": "string",
                "enum": ["celsius", "fahrenheit"],
                "description": "Temperature units. Default 'celsius'; use 'fahrenheit' for US users or if asked.",
            },
        },
        "required": ["location", "days"],
        "additionalProperties": False,
    },
    "strict": True,
}

# Everything the model is offered. AIR_QUALITY_TOOL comes from air_quality.py.
TOOLS = [WEATHER_TOOL, FORECAST_TOOL, AIR_QUALITY_TOOL]

SYSTEM_PROMPT = (
    "You are a helpful weather and air-quality assistant. Use the tools for any weather "
    "or air-quality question rather than relying on memory. If a tool resolves a location that "
    "doesn't seem to match what the user meant, say so. Keep answers short and practical."
)


# ---------------------------------------------------------------------------
# 2. THE TOOL IMPLEMENTATION - ordinary Python. Claude never runs this;
#    our loop does, when Claude asks.
# ---------------------------------------------------------------------------
# Shared helpers (ToolError, geocode, http_get_json, place_label) live in common.py.

# WMO weather codes -> readable text (subset covering all codes Open-Meteo returns)
WMO_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "freezing fog", 51: "light drizzle", 53: "drizzle",
    55: "heavy drizzle", 56: "freezing drizzle", 57: "heavy freezing drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain",
    67: "heavy freezing rain", 71: "light snow", 73: "snow", 75: "heavy snow",
    77: "snow grains", 80: "light showers", 81: "showers", 82: "violent showers",
    85: "snow showers", 86: "heavy snow showers", 95: "thunderstorm",
    96: "thunderstorm with hail", 99: "severe thunderstorm with hail",
}


def get_weather(location: str, units: str = "celsius") -> dict:
    # Step 1: turn the place name into coordinates.
    place = geocode(location)

    # Step 2: fetch current conditions + today's forecast.
    data = http_get_json(
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,"
                       "weather_code,wind_speed_10m",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            "forecast_days": 1,
            "timezone": "auto",
            "temperature_unit": units,
            "wind_speed_unit": "mph" if units == "fahrenheit" else "kmh",
        },
    )
    cur, day = data["current"], data["daily"]
    deg = "°F" if units == "fahrenheit" else "°C"
    wind = "mph" if units == "fahrenheit" else "km/h"

    # Step 3: return ONLY what the model needs - readable, compact, with units.
    return {
        "location": place_label(place),
        "local_time": cur["time"],
        "conditions": WMO_CODES.get(cur["weather_code"], f"code {cur['weather_code']}"),
        "temperature": f"{cur['temperature_2m']}{deg}",
        "feels_like": f"{cur['apparent_temperature']}{deg}",
        "humidity": f"{cur['relative_humidity_2m']}%",
        "wind": f"{cur['wind_speed_10m']} {wind}",
        "today_high": f"{day['temperature_2m_max'][0]}{deg}",
        "today_low": f"{day['temperature_2m_min'][0]}{deg}",
        "rain_chance_today": f"{day['precipitation_probability_max'][0]}%",
    }


def get_forecast(location: str, days: int, units: str = "celsius") -> dict:
    # The schema can't enforce 1-14 under strict mode, so validate here and
    # tell the model exactly how to fix the call.
    if not 1 <= days <= 14:
        raise ToolError(
            f"days must be between 1 and 14 (got {days}). The forecast cannot see "
            "further than 14 days ahead; tell the user that if they asked for later dates."
        )
    place = geocode(location)
    data = http_get_json(
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,"
                     "precipitation_probability_max,precipitation_sum",
            "forecast_days": days + 1,  # +1 because index 0 is today, which we skip
            "timezone": "auto",
            "temperature_unit": units,
        },
    )
    d = data["daily"]
    deg = "°F" if units == "fahrenheit" else "°C"
    forecast = []
    for i in range(1, len(d["time"])):  # start at 1 = tomorrow
        date = d["time"][i]
        forecast.append({
            "date": date,
            "weekday": datetime.date.fromisoformat(date).strftime("%A"),
            "conditions": WMO_CODES.get(d["weather_code"][i], f"code {d['weather_code'][i]}"),
            "high": f"{d['temperature_2m_max'][i]}{deg}",
            "low": f"{d['temperature_2m_min'][i]}{deg}",
            "rain_chance": f"{d['precipitation_probability_max'][i]}%",
            "rain_mm": d["precipitation_sum"][i],
        })
    return {"location": place_label(place), "days": forecast}


# Dispatch table: tool name -> Python function. Add more tools here.
TOOL_FUNCTIONS = {
    "get_weather": get_weather,
    "get_forecast": get_forecast,
    "get_air_quality": get_air_quality,  # from air_quality.py
}


def run_tool(name: str, tool_input: dict) -> tuple[str, bool]:
    """Run one tool call. Returns (content, is_error)."""
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return f"Unknown tool '{name}'.", True
    try:
        return json.dumps(func(**tool_input)), False
    except ToolError as e:
        return str(e), True  # actionable message for Claude
    except Exception as e:
        return f"Unexpected error in {name}: {e}", True


# ---------------------------------------------------------------------------
# 3. THE AGENT LOOP - request -> tool_use -> run tool -> tool_result -> repeat
# ---------------------------------------------------------------------------
def ask(question: str, max_turns: int = 10) -> str:
    client = anthropic.Anthropic()
    messages = [{"role": "user", "content": question}]

    for _ in range(max_turns):
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
            # If a safety classifier declines, let the API retry on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )

        # Always keep the FULL content (it holds the tool_use blocks).
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "refusal":
            return "[Claude declined this request.]"
        if response.stop_reason == "max_tokens":
            return "[Response was cut off - raise max_tokens.]"
        if response.stop_reason != "tool_use":
            # end_turn: Claude is done - return its text.
            return "".join(b.text for b in response.content if b.type == "text")

        # Claude may ask for several tools at once - run them all...
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                print(f"  [tool] {block.name}({json.dumps(block.input)})", file=sys.stderr)
                content, is_error = run_tool(block.name, block.input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,  # must match the request
                    "content": content,
                    "is_error": is_error,
                })
        # ...and return ALL results in ONE user message.
        messages.append({"role": "user", "content": tool_results})

    return "[Stopped: too many tool-call rounds.]"


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What's the weather like in Tokyo and in London right now?"
    print(ask(q))
