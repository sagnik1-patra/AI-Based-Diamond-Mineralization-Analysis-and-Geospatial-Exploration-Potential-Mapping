# AI-Based Diamond Mineralization Analysis and Geospatial Exploration Potential Mapping 

## Project Overview

The AI-Based Diamond Mineralization Analysis and Geospatial Exploration Potential Mapping project is an intelligent geological data analysis framework designed to study diamond mineralization patterns, classify geological formations, identify spatial clusters, and support preliminary mineral exploration.

The system integrates Machine Learning (ML), Deep Learning (DL), Artificial Immune System (AIS), Particle Swarm Optimization (PSO), and geospatial analysis techniques to analyze geological and geographical characteristics associated with recorded diamond occurrences.

The project uses historical geological data to identify relationships between host rocks, geological formations, geographical locations, and diamond mineralization patterns.

The framework also provides automated feature selection, hyperparameter optimization, geological classification, anomaly detection, spatial visualization, and comparative performance evaluation.

---

## Project Badges

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Enabled-green)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-TensorFlow-orange)
![AIS](https://img.shields.io/badge/Optimization-AIS-purple)
![PSO](https://img.shields.io/badge/Optimization-PSO-red)
![Geospatial](https://img.shields.io/badge/Geospatial-Analysis-brightgreen)
![Domain](https://img.shields.io/badge/Domain-Mineral%20Exploration-brown)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)

---

## Abstract

Diamond mineral exploration is a complex process involving geological surveys, mineralogical investigations, geographical analysis, and interpretation of geological formations.

Traditional exploration techniques often require significant time, computational resources, and domain expertise. Artificial Intelligence can assist geological researchers by identifying hidden relationships and spatial patterns within historical mineral occurrence datasets.

This project proposes an integrated AI-based framework for diamond mineralization analysis using conventional machine learning, Artificial Neural Networks, Artificial Immune System optimization, and Particle Swarm Optimization.

The framework processes geological attributes such as latitude, longitude, state, host rock, geological formation, metallogenesis, and morphogenesis.

AIS and PSO are employed to optimize model configurations and improve geological feature selection. DBSCAN-based spatial clustering is used to identify geographical concentrations of recorded mineral occurrences.

The system generates trained models, evaluation reports, prediction datasets, correlation heatmaps, optimization convergence graphs, and geospatial visualizations.

The proposed framework serves as a preliminary geological decision-support system rather than a replacement for field-based mineral exploration.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Abstract](#abstract)
- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Key Features](#key-features)
- [Dataset Description](#dataset-description)
- [System Architecture](#system-architecture)
- [Project Workflow](#project-workflow)
- [Machine Learning Models](#machine-learning-models)
- [Artificial Immune System](#artificial-immune-system-ais)
- [Particle Swarm Optimization](#particle-swarm-optimization-pso)
- [Geospatial Analysis](#geospatial-analysis)
- [Mathematical Formulation](#mathematical-formulation)
- [Evaluation Metrics](#evaluation-metrics)
- [Results and Visualization](#results-and-visualization)
- [Model Comparison](#model-comparison)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [Model Serialization](#model-serialization)
- [Load Trained Models](#load-trained-models)
- [Applications](#applications)
- [Research Contributions](#research-contributions)
- [Limitations](#limitations)
- [Future Enhancements](#future-enhancements)
- [Technologies Used](#technologies-used)
- [Author](#author)

---

## Problem Statement

Traditional diamond mineral exploration involves extensive geological surveys, remote sensing, geochemical analysis, geophysical investigations, and manual interpretation of geological data.

Major challenges include:

- High mineral exploration costs.
- Limited availability of verified geological samples.
- Complex relationships between geological formations.
- Difficulty identifying spatial mineralization patterns.
- High computational requirements.
- Geological data inconsistencies.
- Missing and incomplete geographical information.
- Difficulty selecting relevant geological features.
- Limited automation in geological classification.
- Uncertainty in identifying unexplored mineralization zones.

This project addresses these challenges through an integrated artificial intelligence and optimization-based geological analysis framework.

---

## Project Objectives

The primary objectives of this project are:

1. Analyze historical diamond mineralization records.
2. Identify relationships between geological attributes.
3. Perform automated geological data preprocessing.
4. Convert geographical coordinates into decimal format.
5. Develop machine learning models for geological classification.
6. Implement Artificial Neural Networks for geological pattern learning.
7. Apply Artificial Immune System optimization.
8. Apply Particle Swarm Optimization.
9. Optimize geological feature selection.
10. Optimize machine learning hyperparameters.
11. Identify spatial mineralization clusters.
12. Generate geological anomaly scores when labelled data is insufficient.
13. Compare traditional ML, AIS, and PSO models.
14. Generate automated evaluation reports.
15. Visualize geological patterns using geospatial graphs.
16. Support preliminary mineral exploration decision-making.

---

## Key Features

| Feature | Description |
|---|---|
| Geological Data Analysis | Analysis of historical diamond occurrence records |
| Automated Preprocessing | Missing value handling and duplicate removal |
| Coordinate Conversion | Conversion of geographical coordinates into decimal degrees |
| Machine Learning | Geological host rock classification |
| Deep Learning | Neural network-based geological pattern recognition |
| AIS Optimization | Immune-inspired feature and parameter optimization |
| PSO Optimization | Swarm intelligence-based optimization |
| Feature Selection | Identification of relevant geological attributes |
| Hyperparameter Tuning | Automated model configuration search |
| Spatial Clustering | DBSCAN-based geographical clustering |
| Anomaly Detection | Autoencoder-based geological anomaly analysis |
| Geospatial Visualization | Spatial distribution and prediction maps |
| Model Comparison | Baseline ML versus AIS versus PSO |
| Performance Evaluation | Accuracy, precision, recall, F1-score and reconstruction errors |
| Model Serialization | H5, PKL, YAML and JSON formats |
| Automated Reporting | CSV reports and graphical visualizations |
| Reproducibility | Configurable random seeds and model parameters |

---

## Dataset Description

### Dataset File

```text
Diamond_1.xls
```

The dataset contains geological and geographical information associated with recorded diamond mineralization occurrences.

### Dataset Attributes

| Attribute | Description |
|---|---|
| LOCALITY | Name of the geological locality |
| STATE | State associated with the mineral occurrence |
| TOPOSHEET | Geological or geographical survey sheet reference |
| LATITUDE | Latitude of the geological location |
| LONGITUDE | Longitude of the geological location |
| COMMODITY | Mineral commodity information |
| HOSTROCK | Rock type associated with mineralization |
| FORMATION | Geological formation information |
| METALLOGENESIS | Mineral deposit formation characteristics |
| MORPHOGENESIS | Morphological development characteristics |

### Geological Regions

Examples of geological regions represented in the dataset include:

- Bastar Kimberlite Field
- South Raipur Kimberlite Belt
- Chelima-Zangamarajupalle Belt
- Krishna Lamproite Field
- Maddur-Kotakonda Region
- Panna-Majhgawan-Hinota Region
- Wajrakarur-Lattavaram-Chigicherla Belt

### Engineered Attributes

| Attribute | Description |
|---|---|
| LATITUDE_DECIMAL | Latitude converted into decimal degrees |
| LONGITUDE_DECIMAL | Longitude converted into decimal degrees |
| RECORD_ID | Unique geological record identifier |
| GEOLOGICAL_CLUSTER | DBSCAN-generated spatial cluster |
| PREDICTED_HOSTROCK | Predicted geological host rock category |
| CONFIDENCE_SCORE | Model classification confidence |
| RECONSTRUCTION_ERROR | Autoencoder reconstruction error |
| ANOMALY_SCORE | Relative geological anomaly score |
| DATA_SPLIT | Training or testing record designation |

### Target Variable

```text
HOSTROCK
```

The primary supervised learning objective is to classify geological host rock categories using available geological and geographical attributes.

When sufficient repeated host rock labels are unavailable, the framework uses an unsupervised autoencoder for geological pattern and anomaly analysis.

The dataset represents recorded mineral occurrences. Classification confidence and anomaly scores must not be interpreted as verified diamond discovery probabilities.

---

## System Architecture

```mermaid
flowchart TD

    A[Diamond Mineralization Dataset] --> B[Data Collection]
    B --> C[Data Cleaning]
    C --> D[Coordinate Conversion]
    D --> E[Exploratory Data Analysis]
    E --> F[Feature Engineering]
    F --> G[Training and Testing Split]

    G --> H[Traditional Machine Learning]
    G --> I[Artificial Immune System]
    G --> J[Particle Swarm Optimization]

    H --> K[Baseline ML Models]
    I --> L[AIS Optimized Models]
    J --> M[PSO Optimized Models]

    K --> N[Performance Evaluation]
    L --> N
    M --> N

    F --> O[DBSCAN Spatial Clustering]

    N --> P[Model Comparison]
    O --> Q[Geospatial Analysis]

    P --> R[Geological Predictions]
    Q --> R

    R --> S[Exploration Decision Support]
    R --> T[Graphs and CSV Reports]
    R --> U[H5 PKL YAML JSON Models]
```

---

## Project Workflow

### Phase 1: Data Collection

- Import the Diamond_1.xls dataset.
- Identify geological attributes.
- Extract geographical coordinates.
- Inspect dataset dimensions and data types.

### Phase 2: Data Preprocessing

- Remove duplicate records.
- Handle missing geological information.
- Standardize categorical values.
- Convert latitude and longitude into decimal degrees.
- Validate geographical coordinates.
- Encode categorical attributes.
- Normalize numerical features.

### Phase 3: Exploratory Data Analysis

- Analyze state-wise mineral occurrences.
- Examine host rock distribution.
- Analyze geological formations.
- Generate correlation heatmaps.
- Identify spatial mineralization patterns.
- Visualize geographical concentrations.

### Phase 4: Baseline Model Development

- Train Random Forest models.
- Train Decision Tree models.
- Develop Artificial Neural Networks.
- Use autoencoders when supervised learning is not feasible.
- Evaluate models using independent testing data.

### Phase 5: AIS Optimization

- Generate an initial antibody population.
- Evaluate antibody affinity.
- Select high-affinity antibodies.
- Perform cloning and mutation.
- Identify optimized geological features.
- Identify suitable model hyperparameters.

### Phase 6: PSO Optimization

- Initialize particle positions.
- Initialize particle velocities.
- Evaluate particle fitness.
- Update personal best positions.
- Update global best positions.
- Update particle velocities and positions.
- Identify optimized model configurations.

### Phase 7: Geospatial Analysis

- Perform DBSCAN clustering.
- Identify geographical concentrations.
- Generate mineralization density heatmaps.
- Visualize geological prediction scores.

### Phase 8: Evaluation and Reporting

- Calculate evaluation metrics.
- Compare baseline, AIS and PSO models.
- Generate prediction datasets.
- Save trained models.
- Export CSV, YAML and JSON reports.
- Generate graphical visualizations.

---

## Machine Learning Models

### 1. Random Forest Classifier

Random Forest is an ensemble learning algorithm that combines multiple decision trees to improve classification performance and reduce model variance.

Applications in this project:

- Host rock classification.
- Geological feature importance analysis.
- Geological pattern recognition.
- Classification confidence estimation.

Advantages:

- Handles nonlinear relationships.
- Supports multiclass classification.
- Provides feature importance scores.
- Can handle heterogeneous geological attributes after preprocessing.

### 2. Decision Tree Classifier

Decision Tree classification uses hierarchical decision rules to classify geological records.

Applications:

- Geological classification.
- Interpretable decision-making.
- Baseline performance evaluation.

### 3. Artificial Neural Network

Artificial Neural Networks learn complex nonlinear relationships between geological and geographical attributes.

Example architecture:

```text
Input Geological Features
          |
          v
Dense Layer - 32 Neurons
          |
          v
ReLU Activation
          |
          v
Dropout Layer - 20%
          |
          v
Dense Layer - 16 Neurons
          |
          v
ReLU Activation
          |
          v
Softmax Output Layer
          |
          v
Predicted Host Rock Category
```

### ANN Configuration

| Parameter | Configuration |
|---|---|
| Hidden Layer 1 | 32 neurons |
| Hidden Layer 2 | 16 neurons |
| Activation | ReLU |
| Output Activation | Softmax |
| Dropout | 0.20 |
| Optimizer | Adam |
| Loss Function | Sparse Categorical Crossentropy |
| Maximum Epochs | 150 |
| Early Stopping | Enabled |

### 4. Autoencoder

An autoencoder is an unsupervised neural network that learns compressed representations of geological data.

It is used when the dataset does not contain sufficient labelled geological samples for reliable supervised classification.

```text
Input Geological Features
          |
          v
Encoder
          |
          v
Latent Geological Representation
          |
          v
Decoder
          |
          v
Reconstructed Geological Features
          |
          v
Reconstruction Error
          |
          v
Relative Anomaly Score
```

Higher reconstruction errors indicate records that are less consistent with the patterns learned by the autoencoder.

These anomalies require further geological investigation and do not independently establish mineralization potential.

---

## Artificial Immune System (AIS)

Artificial Immune System is a nature-inspired computational optimization technique based on the adaptive mechanisms of the biological immune system.

The AIS implementation uses immune-inspired search to identify suitable geological features and machine learning configurations.

### AIS Components

| Component | Description |
|---|---|
| Antibody | Candidate feature and parameter configuration |
| Antigen | Geological optimization problem |
| Affinity | Candidate solution quality |
| Clonal Selection | Selection and cloning of suitable antibodies |
| Mutation | Modification of candidate solutions |
| Memory | Preservation of high-quality solutions |
| Population Diversity | Exploration of alternative configurations |

### AIS Workflow

```mermaid
flowchart TD

    A[Initialize Antibody Population] --> B[Decode Candidate Solutions]
    B --> C[Evaluate Affinity]
    C --> D[Select High Affinity Antibodies]
    D --> E[Clonal Selection]
    E --> F[Hypermutation]
    F --> G[Evaluate New Antibodies]
    G --> H[Update Memory Population]
    H --> I{Stopping Condition Met?}
    I -- No --> C
    I -- Yes --> J[Best Antibody]
    J --> K[Optimized Geological Features]
    J --> L[Optimized Model Parameters]
    K --> M[AIS Model Training]
    L --> M
    M --> N[Evaluation and Reporting]
```

### AIS Optimization Objectives

- Maximize cross-validation performance.
- Minimize unnecessary geological features.
- Identify suitable hyperparameters.
- Improve geological classification.
- Maintain population diversity.
- Reduce reconstruction error in unsupervised mode.

### AIS Output Prefix

All AIS-specific output files use:

```text
ais_
```

Examples:

```text
ais_model.h5
ais_model.pkl
ais_model.yaml
ais_model.json
ais_accuracy_graph.png
ais_heatmap.png
ais_comparison_graph.png
ais_results.csv
ais_results_graph.png
ais_predictions.csv
ais_predictions_graph.png
ais_convergence_graph.png
```

---

## Particle Swarm Optimization (PSO)

Particle Swarm Optimization is a population-based optimization algorithm inspired by the collective movement of bird flocks and fish schools.

Each particle represents a candidate solution containing geological feature selections and machine learning hyperparameters.

Particles improve their solutions by considering their own previous experience and the best solution discovered by the swarm.

### PSO Components

| Component | Description |
|---|---|
| Particle | Candidate optimization solution |
| Position | Current feature and parameter configuration |
| Velocity | Direction and magnitude of search movement |
| Personal Best | Best solution discovered by a particle |
| Global Best | Best solution discovered by the swarm |
| Inertia Weight | Controls exploration and exploitation |
| Cognitive Component | Individual particle learning |
| Social Component | Collective swarm learning |
| Fitness Function | Measures candidate solution quality |

### PSO Workflow

```mermaid
flowchart TD

    A[Initialize Particle Swarm] --> B[Initialize Positions and Velocities]
    B --> C[Decode Particle Configuration]
    C --> D[Evaluate Fitness]
    D --> E[Update Personal Best]
    E --> F[Update Global Best]
    F --> G[Update Particle Velocity]
    G --> H[Update Particle Position]
    H --> I{Maximum Iterations Reached?}
    I -- No --> C
    I -- Yes --> J[Global Best Solution]
    J --> K[Optimal Geological Features]
    J --> L[Optimal Hyperparameters]
    K --> M[PSO Optimized Model]
    L --> M
    M --> N[Evaluation and Prediction]
```

### PSO Configuration

| Parameter | Value |
|---|---:|
| Swarm Size | 15 |
| Maximum Iterations | 20 |
| Maximum Inertia Weight | 0.9 |
| Minimum Inertia Weight | 0.4 |
| Cognitive Coefficient | 1.5 |
| Social Coefficient | 1.5 |
| Feature Penalty | 0.02 |
| Random Forest Estimators | 30-250 |
| Random Forest Maximum Depth | 2-15 |
| Minimum Samples Split | 2-8 |
| Minimum Samples Leaf | 1-5 |
| Maximum Cross-Validation Folds | 3 |
| Random Seed | 42 |

### PSO Output Prefix

All PSO-specific output files use:

```text
pso_
```

Examples:

```text
pso_model.h5
pso_model.pkl
pso_model.yaml
pso_model.json
pso_accuracy_graph.png
pso_heatmap.png
pso_comparison_graph.png
pso_results.csv
pso_results_graph.png
pso_predictions.csv
pso_predictions_graph.png
pso_convergence_graph.png
pso_best_particle.json
pso_final_swarm.csv
```

---

## Geospatial Analysis

The framework incorporates geographical analysis to identify spatial patterns in recorded diamond mineralization.

### DBSCAN Clustering

Density-Based Spatial Clustering of Applications with Noise (DBSCAN) groups geographically nearby geological records based on spatial density.

Unlike traditional clustering algorithms, DBSCAN does not require a predefined number of clusters.

### DBSCAN Configuration

| Parameter | Value |
|---|---|
| Clustering Algorithm | DBSCAN |
| Distance Metric | Haversine |
| Earth Radius | 6371.0088 km |
| Neighborhood Radius | 100 km |
| Minimum Samples | 2 |
| Noise Label | -1 |

### Geospatial Analysis Capabilities

- Identification of geographical occurrence clusters.
- Detection of isolated geological records.
- Spatial distribution analysis.
- State-wise mineralization analysis.
- Mineralization density visualization.
- Geological anomaly visualization.
- Host rock classification confidence mapping.

### Geospatial Workflow

```mermaid
flowchart LR

    A[Geological Coordinates] --> B[Decimal Conversion]
    B --> C[Coordinate Validation]
    C --> D[Haversine Distance]
    D --> E[DBSCAN Clustering]
    E --> F[Spatial Clusters]
    E --> G[Isolated Records]
    F --> H[Geospatial Visualization]
    G --> H
    H --> I[Exploration Decision Support]
```

---

## Mathematical Formulation

### 1. Geographical Coordinate Conversion

Decimal degree conversion:

$$
DD = D + \frac{M}{60} + \frac{S}{3600}
$$

Where:

- D represents degrees.
- M represents minutes.
- S represents seconds.

For southern and western coordinates, the decimal value is negative.

### 2. Standardization

$$
z = \frac{x-\mu}{\sigma}
$$

Where:

- x represents the original feature value.
- μ represents the training feature mean.
- σ represents the training feature standard deviation.
- z represents the standardized value.

### 3. AIS Affinity Function

A feature-penalized classification objective can be represented as:

$$
Affinity = F1_{CV} - \lambda\frac{|S|}{D}
$$

Where:

- F1CV represents cross-validation F1-score.
- λ represents the feature penalty.
- S represents the selected feature subset.
- D represents the total number of candidate features.

The objective is to maximize antibody affinity.

### 4. PSO Velocity Update

$$
v_i^{t+1} =
wv_i^t +
c_1r_1(p_i-x_i^t) +
c_2r_2(g-x_i^t)
$$

Where:

- v represents particle velocity.
- w represents inertia weight.
- c1 represents the cognitive coefficient.
- c2 represents the social coefficient.
- r1 and r2 represent random values.
- p represents personal best position.
- g represents global best position.
- x represents current particle position.

### 5. PSO Position Update

$$
x_i^{t+1}=x_i^t+v_i^{t+1}
$$

### 6. Adaptive Inertia Weight

$$
w_t=w_{max}-
(w_{max}-w_{min})\frac{t}{T-1}
$$

The inertia weight gradually decreases during optimization to balance exploration and exploitation.

### 7. PSO Classification Fitness

$$
Fitness = F1_{CV} -
\lambda\frac{|S|}{D}
$$

### 8. Autoencoder Reconstruction Error

$$
MSE = \frac{1}{n}
\sum_{i=1}^{n}(x_i-\hat{x}_i)^2
$$

Where:

- x represents the original feature value.
- x̂ represents the reconstructed feature value.
- n represents the number of evaluated values.

### 9. Autoencoder Optimization Fitness

$$
Fitness = \frac{1}{1+MSE_{validation}}
$$

Maximizing this fitness minimizes validation reconstruction error.

### 10. Haversine Distance

$$
a =
\sin^2\left(\frac{\Delta\phi}{2}\right)
+
\cos(\phi_1)\cos(\phi_2)
\sin^2\left(\frac{\Delta\lambda}{2}\right)
$$

$$
d = 2R\arcsin(\sqrt{a})
$$

Where:

- R represents Earth's radius.
- φ represents latitude in radians.
- λ represents longitude in radians.
- d represents geographical distance.

---

## Evaluation Metrics

### Classification Metrics

#### Accuracy

$$
Accuracy = \frac{TP+TN}{TP+TN+FP+FN}
$$

Accuracy measures the proportion of correctly classified records.

#### Precision

$$
Precision = \frac{TP}{TP+FP}
$$

Precision measures the proportion of positive predictions that are correct.

#### Recall

$$
Recall = \frac{TP}{TP+FN}
$$

Recall measures the proportion of actual positive samples correctly identified.

#### F1-Score

$$
F1 = 2 \times
\frac{Precision \times Recall}
{Precision+Recall}
$$

F1-score provides a balance between precision and recall.

For multiclass geological classification, precision, recall, and F1-score are calculated using weighted averaging.

### Unsupervised Learning Metrics

#### Mean Squared Error

$$
MSE = \frac{1}{n}
\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
$$

#### Mean Absolute Error

$$
MAE = \frac{1}{n}
\sum_{i=1}^{n}|y_i-\hat{y}_i|
$$

### Evaluation Summary

| Metric | Objective |
|---|---|
| Accuracy | Maximize |
| Precision | Maximize |
| Recall | Maximize |
| F1-Score | Maximize |
| Reconstruction MSE | Minimize |
| Reconstruction MAE | Minimize |
| Optimization Fitness | Maximize |
| Selected Feature Count | Minimize unnecessary features |

---

## Results and Visualization

The project automatically generates performance graphs and evaluation reports for geological analysis.

### Baseline Model Accuracy Visualization

![Diamond Mineralization Model Accuracy](accuracy_graph.png)

The above graph represents the baseline model's training performance.

When supervised classification is available, the graph displays classification accuracy.

When the autoencoder fallback is used, the graph represents reconstruction performance rather than classification accuracy.

### AIS Model Accuracy Visualization

![AIS Model Accuracy](ais_accuracy_graph.png)

The AIS visualization represents the performance of the immune-inspired optimization-based model.

### PSO Model Accuracy Visualization

![PSO Model Accuracy](pso_accuracy_graph.png)

The PSO visualization represents the performance of the swarm intelligence-based geological model.

### Correlation Heatmap

![Geological Correlation Heatmap](heatmap.png)

The correlation heatmap illustrates relationships between numerical geographical attributes and available model-generated scores.

### AIS Correlation Heatmap

![AIS Correlation Heatmap](ais_heatmap.png)

### PSO Correlation Heatmap

![PSO Correlation Heatmap](pso_heatmap.png)

### Baseline Model Comparison

![Model Comparison](comparison_graph.png)

The comparison graph evaluates the performance of available baseline machine learning models.

### AIS Model Comparison

![AIS Model Comparison](ais_comparison_graph.png)

### PSO Model Comparison

![PSO Model Comparison](pso_comparison_graph.png)

### Final Evaluation Results

![Final Results](results_graph.png)

### AIS Evaluation Results

![AIS Results](ais_results_graph.png)

### PSO Evaluation Results

![PSO Results](pso_results_graph.png)

### Geological Prediction Visualization

![Geological Predictions](predictions_graph.png)

The prediction graph represents model-generated geological classification confidence or relative anomaly scores.

### AIS Prediction Visualization

![AIS Predictions](ais_predictions_graph.png)

### PSO Prediction Visualization

![PSO Predictions](pso_predictions_graph.png)

### AIS Optimization Convergence

![AIS Convergence](ais_convergence_graph.png)

The convergence graph illustrates changes in antibody affinity during optimization.

### PSO Optimization Convergence

![PSO Convergence](pso_convergence_graph.png)

The convergence graph illustrates global best fitness, average swarm fitness, and worst particle fitness across optimization iterations.

### PSO Adaptive Inertia Weight

![PSO Inertia Weight](pso_inertia_weight_graph.png)

### PSO Feature Selection

![PSO Feature Selection](pso_feature_selection.png)

### Geospatial Mineralization Map

![Geospatial Mineralization Map](pso_geospatial_map.png)

### Mineralization Density Heatmap

![Mineralization Density Heatmap](pso_mineralization_heatmap.png)

### Geospatial Prediction Map

![Geospatial Prediction Map](pso_geospatial_prediction_map.png)

### State-Wise Mineralization Distribution

![State Distribution](pso_state_distribution.png)

### Host Rock Distribution

![Host Rock Distribution](pso_hostrock_distribution.png)

---

## Model Comparison

The framework supports comparative evaluation of conventional machine learning, AIS-optimized models, and PSO-optimized models.

| Characteristic | Traditional ML | AIS | PSO |
|---|---|---|---|
| Optimization | Fixed configuration | Immune-inspired | Swarm intelligence |
| Feature Selection | Predefined | Adaptive | Adaptive |
| Hyperparameter Search | Limited | Population-based | Population-based |
| Search Mechanism | Conventional training | Cloning and mutation | Velocity and position updates |
| Candidate Solution | Model configuration | Antibody | Particle |
| Fitness Evaluation | Model metrics | Affinity function | Fitness function |
| Adaptive Search | No | Yes | Yes |
| Convergence Tracking | Not applicable | Supported | Supported |
| Geological Classification | Supported | Supported | Supported |
| Anomaly Detection | Supported | Supported | Supported |
| Geospatial Analysis | Supported | Supported | Supported |
| Model Serialization | Supported | Supported | Supported |

### Classification Performance Table

Actual performance values are generated after executing the training notebooks.

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Decision Tree | See results.csv | See results.csv | See results.csv | See results.csv |
| Random Forest | See results.csv | See results.csv | See results.csv | See results.csv |
| ANN | See results.csv | See results.csv | See results.csv | See results.csv |
| AIS Optimized Model | See ais_results.csv | See ais_results.csv | See ais_results.csv | See ais_results.csv |
| PSO Optimized Model | See pso_results.csv | See pso_results.csv | See pso_results.csv | See pso_results.csv |

For unsupervised experiments, compare reconstruction MSE and MAE instead of classification accuracy.

### Performance Improvement

Classification accuracy improvement:

$$
Improvement_{pp} =
(Accuracy_{optimized}-Accuracy_{baseline})\times100
$$

Reconstruction error reduction:

$$
ErrorReduction =
\frac{MSE_{baseline}-MSE_{optimized}}
{MSE_{baseline}}\times100
$$

AIS and PSO do not guarantee improvement over baseline models. Performance must be established experimentally using consistent evaluation conditions.

---

## Project Structure

The recommended repository structure is:

```text
AI-Based-Diamond-Mineralization-Analysis/
│
├── Diamond_1.xls
├── README.md
├── requirements.txt
│
├── baseline_model.ipynb
├── ais_optimization.ipynb
├── pso_optimization.ipynb
│
├── cleaned_dataset.csv
│
├── model.h5
├── model.pkl
├── model.yaml
├── model.json
│
├── accuracy_graph.png
├── heatmap.png
├── comparison_graph.png
├── results.csv
├── results_graph.png
├── predictions.csv
├── predictions_graph.png
│
├── ais_model.h5
├── ais_model.pkl
├── ais_model.yaml
├── ais_model.json
├── ais_accuracy_graph.png
├── ais_heatmap.png
├── ais_comparison_graph.png
├── ais_results.csv
├── ais_results_graph.png
├── ais_predictions.csv
├── ais_predictions_graph.png
├── ais_convergence_graph.png
│
├── pso_model.h5
├── pso_model.pkl
├── pso_model.yaml
├── pso_model.json
├── pso_model_architecture.json
├── pso_accuracy_graph.png
├── pso_heatmap.png
├── pso_comparison_graph.png
├── pso_results.csv
├── pso_results_graph.png
├── pso_predictions.csv
├── pso_predictions_graph.png
├── pso_convergence_graph.png
├── pso_optimization_history.csv
├── pso_training_history.csv
├── pso_best_particle.json
├── pso_final_swarm.csv
├── pso_inertia_weight_graph.png
├── pso_swarm_fitness_graph.png
├── pso_feature_selection.csv
├── pso_feature_selection.png
├── pso_feature_importance.csv
├── pso_feature_importance.png
├── pso_confusion_matrix.csv
├── pso_confusion_matrix.png
├── pso_classification_report.csv
├── pso_geospatial_map.png
├── pso_mineralization_heatmap.png
├── pso_geospatial_prediction_map.png
├── pso_state_distribution.csv
├── pso_state_distribution.png
├── pso_hostrock_distribution.csv
├── pso_hostrock_distribution.png
├── pso_actual_vs_predicted.csv
├── pso_actual_vs_predicted.png
├── pso_performance_improvement.json
├── pso_summary.json
└── pso_summary.yaml
```

Some output files are generated conditionally depending on whether supervised classification or unsupervised learning is selected.

---

## Installation

### Prerequisites

- Python 3.x compatible with TensorFlow
- Jupyter Notebook or JupyterLab
- Windows, Linux, or macOS
- Sufficient RAM for model training
- Geological dataset in XLS format

### Step 1: Clone the Repository

```bash
git clone <your-repository-url>
```

### Step 2: Navigate to the Project Directory

```bash
cd AI-Based-Diamond-Mineralization-Analysis
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

Linux or macOS:

```bash
source venv/bin/activate
```

### Step 5: Install Required Libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow h5py joblib pyyaml xlrd notebook ipykernel
```

Alternatively:

```bash
pip install -r requirements.txt
```

### Requirements File

Create a file named `requirements.txt` containing:

```text
numpy
pandas
matplotlib
seaborn
scikit-learn>=1.2
tensorflow
h5py
joblib
pyyaml
xlrd
notebook
ipykernel
```

The xlrd library is required to read the legacy XLS dataset format.

---

## How to Run

### Step 1: Configure the Project Directory

```python
import os

PROJECT_DIR = (
    r"C:\Users\sagni\Downloads"
    r"\AI-Based Diamond Mineralization Analysis and "
    r"Geospatial Exploration Potential Mapping"
)

DATASET_PATH = os.path.join(
    PROJECT_DIR,
    "Diamond_1.xls"
)

print(DATASET_PATH)
```

### Step 2: Launch Jupyter Notebook

```bash
jupyter notebook
```

### Step 3: Execute Baseline Machine Learning

Open:

```text
baseline_model.ipynb
```

Execute all cells to:

- Load the geological dataset.
- Perform data preprocessing.
- Train baseline models.
- Generate cleaned_dataset.csv.
- Save model files.
- Generate accuracy and evaluation graphs.
- Generate geological prediction reports.

### Step 4: Execute AIS Optimization

Open:

```text
ais_optimization.ipynb
```

Execute all cells to:

- Initialize the antibody population.
- Evaluate candidate solutions.
- Perform clonal selection and mutation.
- Identify optimized features.
- Train AIS-based models.
- Generate AIS evaluation reports.

All AIS output files use the `ais_` prefix.

### Step 5: Execute PSO Optimization

Open:

```text
pso_optimization.ipynb
```

Execute all cells to:

- Initialize the particle swarm.
- Evaluate particle fitness.
- Update personal and global best solutions.
- Optimize geological features and hyperparameters.
- Train PSO-based models.
- Generate geospatial visualizations.
- Export PSO evaluation reports.

All PSO output files use the `pso_` prefix.

### Execution Order

```mermaid
flowchart LR

    A[Diamond_1.xls] --> B[Baseline Notebook]
    B --> C[cleaned_dataset.csv]
    C --> D[AIS Notebook]
    C --> E[PSO Notebook]
    D --> F[AIS Results]
    E --> G[PSO Results]
    B --> H[Baseline Results]
    F --> I[Comparative Evaluation]
    G --> I
    H --> I
```

---

## Model Serialization

The project supports multiple model serialization formats.

| Format | Purpose |
|---|---|
| H5 | Trained TensorFlow/Keras neural network |
| PKL | Machine learning model and preprocessing bundle |
| YAML | Human-readable model configuration |
| JSON | Structured model metadata and evaluation results |
| CSV | Prediction datasets and evaluation reports |
| PNG | Graphical visualizations |

### H5 Model Files

```text
model.h5
ais_model.h5
pso_model.h5
```

### PKL Model Files

```text
model.pkl
ais_model.pkl
pso_model.pkl
```

### YAML Configuration Files

```text
model.yaml
ais_model.yaml
pso_model.yaml
```

### JSON Metadata Files

```text
model.json
ais_model.json
pso_model.json
```

---

## Load Trained Models

### Load Neural Network Models

```python
from tensorflow.keras.models import load_model

baseline_model = load_model(
    "model.h5",
    compile=False
)

ais_model = load_model(
    "ais_model.h5",
    compile=False
)

pso_model = load_model(
    "pso_model.h5",
    compile=False
)

print("All neural network models loaded successfully.")
```

### Load Machine Learning Model Bundles

```python
import joblib

baseline_bundle = joblib.load(
    "model.pkl"
)

ais_bundle = joblib.load(
    "ais_model.pkl"
)

pso_bundle = joblib.load(
    "pso_model.pkl"
)

print("All model bundles loaded successfully.")
```

Only load PKL files from trusted sources.

### Load JSON Configuration

```python
import json

with open(
    "pso_model.json",
    "r",
    encoding="utf-8"
) as file:

    configuration = json.load(file)

print(
    json.dumps(
        configuration,
        indent=4
    )
)
```

### Load YAML Configuration

```python
import yaml

with open(
    "pso_model.yaml",
    "r",
    encoding="utf-8"
) as file:

    configuration = yaml.safe_load(file)

print(configuration)
```

### Generate Geological Predictions

```python
import joblib
import pandas as pd
import numpy as np

from tensorflow.keras.models import load_model

bundle = joblib.load(
    "pso_model.pkl"
)

model = load_model(
    "pso_model.h5",
    compile=False
)

data = pd.read_csv(
    "pso_cleaned_dataset.csv"
)

selected_features = bundle[
    "selected_features"
]

preprocessor = bundle[
    "preprocessor"
]

processed_data = np.asarray(
    preprocessor.transform(
        data[selected_features]
    ),
    dtype=np.float32
)

if bundle["model_mode"] == "supervised_classification":

    probabilities = model.predict(
        processed_data,
        verbose=0
    )

    predicted_classes = np.argmax(
        probabilities,
        axis=1
    )

    label_encoder = bundle[
        "label_encoder"
    ]

    data["PREDICTED_HOSTROCK"] = (
        label_encoder.inverse_transform(
            predicted_classes
        )
    )

    data["CLASSIFICATION_CONFIDENCE"] = (
        np.max(
            probabilities,
            axis=1
        )
    )

else:

    reconstructed = model.predict(
        processed_data,
        verbose=0
    )

    data["RECONSTRUCTION_ERROR"] = np.mean(
        (
            processed_data - reconstructed
        ) ** 2,
        axis=1
    )

print(data.head())

data.to_csv(
    "pso_new_predictions.csv",
    index=False
)
```

---

## Generated Output Reports

### Baseline Reports

| File | Description |
|---|---|
| results.csv | Baseline model evaluation |
| predictions.csv | Geological predictions |
| accuracy_graph.png | Training performance |
| heatmap.png | Correlation visualization |
| comparison_graph.png | Model comparison |
| results_graph.png | Evaluation results |
| predictions_graph.png | Geological prediction visualization |

### AIS Reports

| File | Description |
|---|---|
| ais_results.csv | AIS model evaluation |
| ais_predictions.csv | AIS geological predictions |
| ais_accuracy_graph.png | AIS training performance |
| ais_heatmap.png | AIS correlation analysis |
| ais_comparison_graph.png | AIS model comparison |
| ais_results_graph.png | AIS evaluation visualization |
| ais_predictions_graph.png | AIS prediction visualization |
| ais_convergence_graph.png | AIS optimization convergence |

### PSO Reports

| File | Description |
|---|---|
| pso_results.csv | PSO model evaluation |
| pso_predictions.csv | PSO geological predictions |
| pso_accuracy_graph.png | PSO training performance |
| pso_heatmap.png | PSO correlation analysis |
| pso_comparison_graph.png | PSO model comparison |
| pso_results_graph.png | PSO evaluation visualization |
| pso_predictions_graph.png | PSO prediction visualization |
| pso_convergence_graph.png | PSO convergence analysis |
| pso_best_particle.json | Best particle configuration |
| pso_final_swarm.csv | Final swarm information |
| pso_optimization_history.csv | Iteration-wise optimization results |
| pso_feature_selection.csv | Selected geological features |
| pso_geospatial_map.png | Spatial clustering visualization |
| pso_mineralization_heatmap.png | Spatial occurrence density |
| pso_geospatial_prediction_map.png | Spatial prediction visualization |
| pso_summary.json | Complete experiment summary |

---

## Applications

The proposed framework can support several geological and mineral exploration applications.

### 1. Mineral Exploration

- Preliminary geological screening.
- Historical mineral occurrence analysis.
- Identification of spatial occurrence concentrations.
- Prioritization of records for further investigation.

### 2. Geological Classification

- Host rock classification.
- Geological pattern recognition.
- Formation relationship analysis.

### 3. Mining Industry

- Preliminary exploration planning.
- Geological information management.
- Data-driven decision support.

### 4. Geospatial Intelligence

- Spatial cluster identification.
- Mineral occurrence density mapping.
- Geographical anomaly visualization.

### 5. Government Geological Surveys

- Geological database analysis.
- Regional mineral resource studies.
- Historical occurrence visualization.

### 6. Academic Research

- Nature-inspired optimization research.
- Comparative machine learning analysis.
- Geological data mining.
- Spatial intelligence research.
- Deep learning-based anomaly detection.

---

## Research Contributions

The project demonstrates the following research-oriented contributions:

1. Integration of geological data analysis with artificial intelligence.
2. Comparative implementation of conventional ML, AIS and PSO.
3. Immune-inspired geological feature optimization.
4. Swarm intelligence-based hyperparameter optimization.
5. Feature-penalized optimization fitness functions.
6. Adaptive PSO inertia weight scheduling.
7. Conditional supervised and unsupervised learning architecture.
8. Haversine distance-based spatial clustering.
9. Automated geological prediction and reporting.
10. Integration of geological classification and spatial analysis.
11. Reproducible model serialization and evaluation.
12. Comparative analysis of nature-inspired optimization techniques.

These contributions describe the implemented framework and do not independently establish scientific novelty over existing published research.

---

## Advantages

- Automated geological data processing.
- Reduced manual feature selection effort.
- Support for heterogeneous geological attributes.
- Nature-inspired optimization.
- Flexible supervised and unsupervised learning.
- Interpretable geological visualizations.
- Automated model evaluation.
- Reusable trained models.
- Reproducible experimental configurations.
- Potential support for preliminary exploration decisions.

---

## Limitations

- The dataset may contain a limited number of geological records.
- Historical records may contain missing or inconsistent values.
- Some geographical coordinates may represent approximate locations.
- Known mineral occurrences do not provide verified negative samples.
- Classification confidence is not a calibrated diamond discovery probability.
- Autoencoder anomaly scores do not establish mineralization potential.
- AIS and PSO require additional computational resources.
- Optimization algorithms do not guarantee improved test performance.
- Random train-test splitting may overestimate spatial generalization.
- Full-dataset predictions may include records used during training.
- DBSCAN results depend on neighborhood radius and density parameters.
- Geological formation information may be unavailable at unexplored locations.
- Independent geological validation is necessary before practical deployment.

The framework should be considered an exploratory geological decision-support system.

---

## Future Enhancements

Future versions of the project can incorporate:

- Satellite imagery analysis.
- Remote sensing data integration.
- Geographic Information System integration.
- Geochemical and geophysical datasets.
- Geological raster data.
- Verified non-mineralized background samples.
- Positive-unlabelled learning.
- Mineral prospectivity mapping.
- Spatial cross-validation.
- Geological uncertainty quantification.
- Explainable Artificial Intelligence using SHAP.
- Genetic Algorithm optimization.
- Ant Colony Optimization.
- Grey Wolf Optimization.
- Hybrid AIS-PSO optimization.
- Multi-objective optimization.
- CNN-based satellite image classification.
- Graph Neural Networks for geological relationships.
- Transformer-based geological data analysis.
- Interactive Streamlit dashboard.
- REST API deployment using FastAPI.
- Interactive Folium and Plotly maps.
- Cloud-based geological analysis.
- Integration with QGIS and ArcGIS.
- Independent field survey validation.

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| NumPy | Numerical computation |
| Pandas | Geological data processing |
| Scikit-learn | Machine learning and clustering |
| TensorFlow | Deep learning |
| Keras | Neural network development |
| Matplotlib | Graphical visualization |
| Seaborn | Statistical visualization |
| Joblib | Machine learning model serialization |
| H5py | HDF5 model storage |
| PyYAML | Configuration management |
| JSON | Structured metadata |
| XLRD | Legacy Excel dataset processing |
| Jupyter Notebook | Interactive experimentation |
| AIS | Immune-inspired optimization |
| PSO | Swarm intelligence optimization |
| DBSCAN | Spatial density clustering |

---

## Reproducibility

The framework uses a configurable random seed:

```python
SEED = 42
```

To improve reproducibility:

- Use the same cleaned geological dataset.
- Maintain consistent training and testing partitions.
- Use the same evaluation metrics.
- Fit preprocessing transformations using training data only.
- Perform optimization without using independent test data.
- Record all hyperparameter configurations.
- Preserve software dependency versions.
- Compare models using identical evaluation conditions.

Software versions and hardware differences may affect numerical reproducibility.

---

## Author

### Sagnik Patra

Assistant Professor  
Department of Computer Science and Engineering  
KIET Group of Institutions  
Ghaziabad, Delhi NCR, Uttar Pradesh, India

### Research Interests

- Artificial Intelligence
- Machine Learning
- Deep Learning
- Artificial Immune Systems
- Particle Swarm Optimization
- Nature-Inspired Computing
- Geospatial Intelligence
- Data Science
- Intelligent Optimization Systems
- Mineral Exploration Analytics

---

## Acknowledgements

This project acknowledges the contributions of researchers and institutions working in:

- Artificial Intelligence
- Geological Sciences
- Mineral Exploration
- Geospatial Analytics
- Machine Learning
- Nature-Inspired Optimization
- Open-Source Software Development

Special acknowledgement is given to the developers and contributors of Python, TensorFlow, Scikit-learn, Pandas, NumPy, Matplotlib, and other open-source technologies used in this project.

---

## References

1. Kennedy, J., and Eberhart, R. (1995). Particle Swarm Optimization. Proceedings of the IEEE International Conference on Neural Networks.

2. de Castro, L. N., and Von Zuben, F. J. (2002). Learning and Optimization Using the Clonal Selection Principle. IEEE Transactions on Evolutionary Computation.

3. Breiman, L. (2001). Random Forests. Machine Learning, 45, 5-32.

4. Ester, M., Kriegel, H. P., Sander, J., and Xu, X. (1996). A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise. Proceedings of KDD.

5. Goodfellow, I., Bengio, Y., and Courville, A. (2016). Deep Learning. MIT Press.

6. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research.

7. TensorFlow Documentation: https://www.tensorflow.org/

8. Scikit-learn Documentation: https://scikit-learn.org/

9. Pandas Documentation: https://pandas.pydata.org/

10. NumPy Documentation: https://numpy.org/

---

## Disclaimer

This project is developed for academic, educational, and research purposes.

The geological predictions, classification confidence scores, spatial clusters, and anomaly scores generated by the system are exploratory analytical outputs.

They should not be considered verified evidence of diamond deposits, commercial mineral reserves, or economically viable mining locations.

Professional geological surveys, geophysical investigations, geochemical analysis, and field validation are required before making practical mineral exploration or investment decisions.

---

## Conclusion

The AI-Based Diamond Mineralization Analysis and Geospatial Exploration Potential Mapping project presents an integrated computational framework combining machine learning, deep learning, Artificial Immune System optimization, Particle Swarm Optimization, and geospatial intelligence.

The framework enables automated geological data preprocessing, geological classification, feature optimization, spatial clustering, anomaly analysis, and comparative performance evaluation.

By integrating conventional machine learning with nature-inspired optimization algorithms, the project provides a flexible foundation for intelligent geological data analysis and future mineral prospectivity research.

The generated models, graphical visualizations, prediction datasets, and evaluation reports support reproducible research and further development of AI-assisted mineral exploration systems.

---

## Support

If you find this project useful:

- Star the repository.
- Fork the repository.
- Contribute to the project.
- Report issues.
- Suggest improvements.
- Explore additional research applications.

---

### Artificial Intelligence + Geological Science + Nature-Inspired Optimization

**Transforming Geological Data into Intelligent Exploration Insights.**
