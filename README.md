# IVPF-WISP Decision Support System

A Streamlit-based Decision Support System (DSS) that implements the **Interval-Valued Pythagorean Fuzzy Weighted Integrated Simple Product (IVPF-WISP)** method for multi-criteria decision-making (MCDM).

The application helps users evaluate and rank alternatives based on multiple criteria while accounting for uncertainty through interval-valued Pythagorean fuzzy numbers.

## Team Project

This project was developed as part of a university group project involving students from Software Engineering, Computer Engineering, and Industrial Engineering.

### My Contributions
- Streamlit application development
- User interface implementation
- Integration of the IVPF-WISP methodology into the application
- Data visualization and result presentation

### Team Contributions
- Decision model development and validation
- Excel-based calculations and analysis
- Research and methodology evaluation

## Project Overview

This project was developed to demonstrate the application of the IVPF-WISP methodology in decision-making scenarios. As a case study, the system was used to analyze transportation alternatives based on criteria such as:

- Cost
- Travel Time
- Safety
- Comfort
- Accessibility

The system processes user-provided data and generates rankings of alternatives based on their overall performance across selected criteria.

## Features

- Upload decision matrices from Excel files
- Manually enter alternatives, criteria, and ratings
- Support for benefit and cost criteria
- Manual, entropy-based, or combined weighting methods
- Automatic calculation of criteria weights
- Alternative ranking using the IVPF-WISP methodology
- Interactive visualizations and result analysis
- User-friendly Streamlit interface

## Application Sections

### Home
Provides an overview of the IVPF-WISP method, its purpose, and example applications.

### Upload Data
Allows users to upload an Excel file containing alternatives, criteria, and linguistic ratings for analysis.

### Manual Input
Enables users to manually define:
- Alternatives
- Criteria
- Criterion types (Benefit/Cost)
- Criteria weights
- Linguistic ratings

### About
Explains the theoretical background of the IVPF-WISP methodology and its implementation.

## Technology Stack

- Python
- Streamlit
- Pandas
- NumPy
- Matplotlib

## Installation

Clone the repository:

```bash
git clone https://github.com/malak-mohammad/IVPF-WISP-Decision-Support-System.git
cd IVPF-WISP-Decision-Support-System
```

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app.py
```

## Reference

The implementation is based on the methodology presented in:

**"An Integrated Interval-Valued Pythagorean Fuzzy WISP Approach for Industry 4.0 Technology Assessment and Digital Transformation"**

## Author

Malak Mohammad