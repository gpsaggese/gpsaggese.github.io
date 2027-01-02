# Prediction API Service

## Core Idea

- Create a "Prediction API service": given a model, make it an API service

## Existing code

- [`tutorial_forecast_as_service/`](/tutorials/tutorial_forecast_as_service/):
  FastAPI service that takes a CSV upload and returns a forecast
  - It imports a `tutorial_prophet` model module that is not in this repo
- [`fastapi/`](/tutorials/fastapi/): how to build an API with FastAPI
