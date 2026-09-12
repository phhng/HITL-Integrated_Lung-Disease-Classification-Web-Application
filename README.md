# Lightweight Multi-Scale CNN with a Simulated Human-in-the-Loop Framework

This repository contains the source code, experimental implementation, and web application for a lightweight multi-scale CNN framework for lung disease classification with a simulated Human-in-the-Loop (HITL) refinement process.

The project supports both **binary pneumonia classification** and **multi-class lung disease classification**. It also includes an experimental simulation of iterative feedback-based model refinement and explainable AI (XAI) methods.

> **Note:** The HITL component in this study is a controlled simulation. No clinical professionals participated in the experiments. Validation ground-truth labels were used as surrogate expert annotations.

## Project Overview

The framework consists of:

* Lightweight multi-scale CNN architecture
* Binary and multi-class lung disease classification
* Iterative hard-sample refinement
* Simulated Human-in-the-Loop feedback
* Explainable AI (XAI) analysis
* Web-based application for model inference

## Dataset
The datasets used in this study are available in the Kaggle repository 
Rahman: https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database 
Kermany: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia. 

## Reproducibility

The complete source code, experimental configurations, and application are publicly available in this repository.

The experiments can be reproduced in a GPU-enabled **Kaggle** environment using **TensorFlow** and **Keras**.

The repository contains the implementation required to reproduce the reported experiments and run the application.

## Application

The project includes a web application for lung disease prediction.

The application supports model inference and provides prediction results with confidence information. The project also includes functionality related to the simulated feedback workflow.

## Requirements

* Python 3.11
* TensorFlow
* Keras
* Required Python packages listed in `requirements.txt`

## How to Run the Application

### 1. Create a Python 3.11 Virtual Environment

```bash
py -3.11 -m venv myenv
```

### 2. Activate the Virtual Environment

On Windows:

```bash
.\myenv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
py -m app.app
```
