# RobustSTGNN_GDP_Predictor

A robust spatiotemporal graph neural network (STGNN) for GDP prediction using dynamic trade data.

## Overview

This project implements a robust spatiotemporal graph neural network (STGNN) designed to predict GDP based on dynamic trade data. The model leverages graph neural networks to capture complex spatial and temporal relationships in trade data, providing accurate GDP forecasts.

## Features

- **Robust STGNN Architecture**: The model is designed to handle noisy and incomplete data, ensuring robust performance.
- **Dynamic Trade Data**: Utilizes dynamic trade data over multiple time steps to capture evolving economic relationships.
- **GDP Prediction**: Predicts GDP values for countries based on historical trade data.
- **Visualization Tools**: Includes tools for visualizing training history and gradient monitoring.

## Data Sources

To build this model, we rely on two primary data sources:

1. **BACI (Base des Archives des Changements Internationaux)**:
   - **Source**: [CEPII (Centre d'Études Prospectives et d'Informations Internationales)](https://www.cepii.fr/)
   - **Description**: BACI is a project by CEPII that records bilateral trade flows between all countries since 1995. This dataset is comprehensive and detailed, as it includes product-level information for all country pairs.
   - **Usage**: We use BACI data to construct the dynamic trade graphs that capture the trade relationships between countries over time.

2. **World Bank**:
   - **Source**: [World Bank](https://www.worldbank.org/)
   - **Description**: As an international institution dedicated to development, the World Bank collects national-level statistics for countries worldwide.
   - **Usage**: We use data from the World Bank for our target variable (GDP) and for three node-level features added to our model: employment level, inflation rate, and population.

## Data Preprocessing

Before training the model, we need to preprocess the data to create graph snapshots for each year. This involves the following steps:

1. **Load Macro Data**: Load macroeconomic data from the World Bank and filter out countries with incomplete data.
2. **Filter Trade Active Countries**: Filter countries that have complete import and export data for all years.
3. **Determine Fixed Base**: Determine the base year (2000) trade statistics for exports and imports.
4. **Create Snapshot Graphs**: Generate graph snapshots for each year, including node features and edge features.
5. **Create Graph Index**: Generate an index file for all graph snapshots.

### Node and Edge Features

- **Node Features (6 dimensions)**:
  - **Export Ratio**: The ratio of the current year's export value to the base year (2000) export value.
  - **Import Ratio**: The ratio of the current year's import value to the base year (2000) import value.
  - **Population**: The population of the country in the current year.
  - **GDP**: The GDP of the country in the current year.
  - **Unemployment Rate**: The unemployment rate of the country in the current year.
  - **Inflation Rate**: The inflation rate of the country in the current year.

- **Edge Features (22 dimensions)**:
  - **Export Value**: The value of exports from the source node to the target node.
  - **HS Trade Categories (21 dimensions)**: The value of trade for each of the 21 HS (Harmonized System) trade categories.

### Data Normalization

All node and edge features are normalized to ensure the model's robustness and performance. The normalization process involves scaling the data to have zero mean and unit variance.
