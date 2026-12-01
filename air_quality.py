from common import ToolError, geocode, http_get_json, place_label

# DEFINITION - what the model knows about this tool
AIR_QUALITY_TOOL = {
    # [T1] Name: snake_case, verb_noun, says exactly what comes back.
    #      Matches its neighbours' pattern (get_weather, get_forecast).
    "name": "get_air_quality",
    "description": (
        # [T2] One-sentence summary of what it does.
        "Get current air quality and the worst air quality expected for the rest of today for a place. "
        # [T3] WHEN to call it - concrete triggers in the user's own words.
        "Call this when the user asks about air quality, pollution, haze, smog, "
        "or whether it is safe to exercise, jog, or let children play outside because of the air. "
        # [T4] When NOT to call it, and which tool to use instead.
        "It does not cover rain, temperature, or wind - use get_weather for those "
        "(call both if the user's decision depends on weather and air, e.g. 'can I go for a run?'). "
        # [T5] Limits and quirks the model must know to answer honestly.
        "Covers today only. Scores use the US EPA AQI scale (0-500, higher is worse), "
        "which is not the same as Malaysia's API index or other national scales - "
        "say which scale you are quoting. Values are modelled estimates, not station readings. "
        # [T6] What it returns, so the model knows what it can promise before calling.
        "Returns the resolved location (check it matches what the user meant), the AQI with a "
        "plain-language category and health advice, the main pollutant, and the peak AQI and hour "
        "for the rest of today."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                # [T7] Every parameter has a description WITH an example value.
                "description": "City name, optionally with country or region, e.g. 'Kuala Lumpur' or 'Delhi, India'.",
            },
            "detail": {
                "type": "string",
                # [T8] enum for a fixed set of choices - the model can't and shall not invent values.
                "enum": ["summary", "full"],
                # [T9] Optional parameter with its default stated, and guidance on choosing.
                # [T10] Lets the model control how much output (token cost) it gets back.
                "description": (
                    "How much detail to return. 'summary' (default): AQI, category, advice, main pollutant, "
                    "and the peak for the rest of today. 'full': also per-pollutant concentrations in µg/m³. "
                    "Use 'full' only if the user asks about specific pollutants such as PM2.5 or ozone."
                ),
            },
        },
        # [T11] Only truly required inputs are required; everything else has a default.
        "required": ["location"],
        # [T12] Strict schema: no extra or misspelled fields, inputs always validate.
        "additionalProperties": False,
    },
    "strict": True,
}
# Should be following this checklist when making a tool:
#  T1 clear verb_noun name     T5 limits & quirks          T9  optional + stated default
#  T2 one-line summary         T6 describes the output     T10 output-size control
#  T3 when to call (triggers)  T7 param descriptions+eg    T11 minimal 'required'
#  T4 when NOT to call         T8 enums for fixed choices  T12 strict, no extra fields
# The implementation below adds T13-T16: readable output, units in field names,
# interpreted values, and actionable errors.


# IMPLEMENTATION - ur regular logic here

# US EPA AQI bands: (upper bound, category, advice). Interpreting the number
# inside the tool means the model doesn't have to remember the scale. [T15]
AQI_BANDS = [
    (50, "good", "Air quality is fine for everyone."),
    (100, "moderate", "Acceptable; unusually sensitive people should limit long or intense outdoor exertion."),
    (150, "unhealthy for sensitive groups",
     "Children, older adults, and people with asthma or heart/lung conditions should reduce outdoor exertion."),
    (200, "unhealthy", "Everyone should reduce prolonged outdoor exertion; sensitive groups should avoid it."),
    (300, "very unhealthy", "Everyone should avoid prolonged outdoor exertion; consider staying indoors."),
    (10_000, "hazardous", "Health warning: everyone should avoid outdoor activity and stay indoors."),
]

# Open-Meteo field's readable pollutant name.
POLLUTANTS = {
    "pm2_5": "PM2.5 (fine particles)",
    "pm10": "PM10 (coarse particles)",
    "ozone": "ozone",
    "nitrogen_dioxide": "nitrogen dioxide",
    "sulphur_dioxide": "sulphur dioxide",
    "carbon_monoxide": "carbon monoxide",
}


def _aqi_band(aqi: float) -> tuple[str, str]:
    for upper, category, advice in AQI_BANDS:
        if aqi <= upper:
            return category, advice
    return AQI_BANDS[-1][1], AQI_BANDS[-1][2]


def get_air_quality(location: str, detail: str = "summary") -> dict:
    place = geocode(location)
    data = http_get_json(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        {
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": ",".join(
                ["us_aqi"] + [f"us_aqi_{p}" for p in POLLUTANTS] + list(POLLUTANTS)
            ),
            "hourly": "us_aqi",
            "forecast_days": 1,
            "timezone": "auto",
        },
    )
    cur = data["current"]
    if cur.get("us_aqi") is None:
        # [T16] Actionable error: says what happened and what the model can do next.
        raise ToolError(
            f"No air-quality data available for {place_label(place)} right now. "
            "Tell the user it's unavailable; try a nearby larger city if they agree."
        )

    aqi = cur["us_aqi"]
    category, advice = _aqi_band(aqi)
    main = max(POLLUTANTS, key=lambda p: cur.get(f"us_aqi_{p}") or -1)

    # Worst AQI still ahead today: skip past hours (ISO strings compare correctly)
    # and missing values. A peak that already happened isn't useful for planning.
    this_hour = cur["time"][:13]  # e.g. "2026-11-30T12"
    hours = [
        (t, v) for t, v in zip(data["hourly"]["time"], data["hourly"]["us_aqi"])
        if v is not None and t[:13] >= this_hour
    ]
    peak_time, peak_aqi = max(hours, key=lambda h: h[1]) if hours else (None, None)

    # [T13] Readable output: names not codes, stable field names, only what's needed.
    result = {
        "location": place_label(place),
        "local_time": cur["time"],
        "scale": "US EPA AQI (0-500, higher is worse)",
        "aqi": aqi,
        "category": category,                    # [T15] interpreted, not just a number
        "health_advice": advice,
        "main_pollutant": POLLUTANTS[main],
        "rest_of_today_peak_aqi": peak_aqi,
        "rest_of_today_peak_time": peak_time,
        "rest_of_today_peak_category": _aqi_band(peak_aqi)[0] if peak_aqi is not None else None,
    }
    if detail == "full":
        # [T14] Units in the field names, so values can't be misread.
        result["concentrations_ugm3"] = {
            POLLUTANTS[p]: cur.get(p) for p in POLLUTANTS if cur.get(p) is not None
        }
    return result


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(get_air_quality(" ".join(sys.argv[1:]) or "Kuala Lumpur"), indent=2, ensure_ascii=False))
