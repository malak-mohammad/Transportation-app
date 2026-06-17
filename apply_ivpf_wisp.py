"""
Application of the IVPF-WISP method to the transportation survey data
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from ivpf_wisp import *

def preprocess_survey_data(file_path):
    """
    Preprocess the transportation survey data
    
    Args:
        file_path: Path to the Excel file with survey data
        
    Returns:
        Tuple of (decision_matrix, criteria_names, alternative_names, benefit_indices, cost_indices)
    """
    # Load the data
    df = pd.read_excel(file_path)
    
    # Define transportation modes (alternatives)
    transport_modes = [
        'Walking', 
        'Bicycle/E-scooter', 
        'Public Transport', 
        'Private Car', 
        'Ride-Sharing (e.g., Uber, BlaBlaCar)', 
        'University Shuttle'
    ]
    
    # Get all columns related to transportation ratings
    rating_columns = []
    for col in df.columns:
        if any(mode in col for mode in transport_modes):
            rating_columns.append(col)
    
    # Extract unique criteria
    criteria = []
    for col in rating_columns:
        if '[' in col:
            criterion = col.split('[')[0].strip()
            if criterion not in criteria:
                criteria.append(criterion)
    
    # Categorize criteria as benefit or cost
    benefit_criteria = []
    cost_criteria = []
    
    # These are typically cost criteria (lower is better)
    cost_keywords = ['Cost', 'Expense', 'Fare', 'Fuel', 'Maintenance', 'Time', 'Waiting', 
                    'Carbon', 'Emission', 'Pollution', 'Crowding', 'Traffic']
    
    for criterion in criteria:
        is_cost = any(keyword.lower() in criterion.lower() for keyword in cost_keywords)
        if is_cost:
            cost_criteria.append(criterion)
        else:
            benefit_criteria.append(criterion)
    
    # Print debug information
    print(f"Found {len(criteria)} criteria:")
    for i, criterion in enumerate(criteria):
        print(f"{i+1}. {criterion} ({'Cost' if criterion in cost_criteria else 'Benefit'})")
    
    print(f"\nFound {len(transport_modes)} transportation modes:")
    for i, mode in enumerate(transport_modes):
        print(f"{i+1}. {mode}")
    
    # Create a decision matrix with average ratings for each mode and criterion
    decision_matrix = []
    
    for mode in transport_modes:
        mode_ratings = []
        
        for criterion in criteria:
            # Find the column for this mode and criterion
            matching_cols = [c for c in rating_columns if criterion in c and mode in c]
            
            if not matching_cols:
                print(f"Warning: No column found for criterion '{criterion}' and mode '{mode}'")
                # Use a default IVPF number (Fair)
                mode_ratings.append(LINGUISTIC_TO_IVPF['Fair'])
                continue
            
            col = matching_cols[0]
            
            # Calculate the average rating (convert to IVPF number)
            ratings = df[col].value_counts().to_dict()
            total_responses = sum(ratings.values())
            
            # Calculate the weighted average rating
            weighted_rating = 0
            for rating, count in ratings.items():
                if rating == 'Poor':
                    weighted_rating += 1 * count
                elif rating == 'Fair':
                    weighted_rating += 2 * count
                elif rating == 'Good':
                    weighted_rating += 3 * count
                elif rating == 'Very Good':
                    weighted_rating += 4 * count
                elif rating == 'Excellent':
                    weighted_rating += 5 * count
            
            avg_rating = weighted_rating / total_responses
            
            # Map the average rating to a linguistic term
            if avg_rating < 1.5:
                linguistic_rating = 'Poor'
            elif avg_rating < 2.5:
                linguistic_rating = 'Fair'
            elif avg_rating < 3.5:
                linguistic_rating = 'Good'
            elif avg_rating < 4.5:
                linguistic_rating = 'Very Good'
            else:
                linguistic_rating = 'Excellent'
            
            # Convert to IVPF number
            ivpf_rating = LINGUISTIC_TO_IVPF[linguistic_rating]
            mode_ratings.append(ivpf_rating)
        
        decision_matrix.append(mode_ratings)
    
    # Create indices for benefit and cost criteria
    benefit_indices = [i for i, criterion in enumerate(criteria) if criterion in benefit_criteria]
    cost_indices = [i for i, criterion in enumerate(criteria) if criterion in cost_criteria]
    
    return decision_matrix, criteria, transport_modes, benefit_indices, cost_indices

def calculate_criteria_weights(decision_matrix, criteria):
    """
    Calculate criteria weights using entropy-based method
    
    Args:
        decision_matrix: Matrix of IVPF numbers [alternatives × criteria]
        criteria: List of criteria names
        
    Returns:
        List of weights for criteria
    """
    # Calculate objective weights using entropy
    objective_weights = entropy_based_weights(decision_matrix)
    
    # For simplicity, we'll use only objective weights
    # In a real application, you would also calculate subjective weights
    # and combine them using the integrated_weights function
    
    return objective_weights

def apply_ivpf_wisp_to_survey_data(file_path):
    """
    Apply the IVPF-WISP method to the transportation survey data
    
    Args:
        file_path: Path to the Excel file with survey data
        
    Returns:
        Tuple of (utility_degrees, rankings, alternatives, criteria)
    """
    # Preprocess the data
    decision_matrix, criteria, alternatives, benefit_indices, cost_indices = preprocess_survey_data(file_path)
    
    # Calculate criteria weights
    weights = calculate_criteria_weights(decision_matrix, criteria)
    
    # Apply the IVPF-WISP method
    utility_degrees, rankings = ivpf_wisp(decision_matrix, weights, benefit_indices, cost_indices)
    
    return utility_degrees, rankings, alternatives, criteria, weights, benefit_indices, cost_indices

def visualize_results(utility_degrees, rankings, alternatives, criteria, weights, benefit_indices, cost_indices):
    """
    Visualize the results of the IVPF-WISP method
    
    Args:
        utility_degrees: List of utility degrees for alternatives
        rankings: List of rankings for alternatives
        alternatives: List of alternative names
        criteria: List of criteria names
        weights: List of weights for criteria
        benefit_indices: List of indices for benefit criteria
        cost_indices: List of indices for cost criteria
    """
    # Create a DataFrame for the results
    results_df = pd.DataFrame({
        'Alternative': [alternatives[i] for i in range(len(alternatives))],
        'Utility Degree': utility_degrees,
        'Rank': [list(rankings).index(i) + 1 for i in range(len(alternatives))]
    })
    
    # Sort by rank
    results_df = results_df.sort_values('Rank')
    
    # Print the results
    print("Results of the IVPF-WISP method:")
    print(results_df)
    
    # Print criteria weights
    print("\nCriteria Weights:")
    for i, criterion in enumerate(criteria):
        criterion_type = "Benefit" if i in benefit_indices else "Cost"
        print(f"{criterion} ({criterion_type}): {weights[i]:.4f}")
    
    # Create a bar chart of utility degrees
    plt.figure(figsize=(10, 6))
    plt.bar(results_df['Alternative'], results_df['Utility Degree'])
    plt.xlabel('Transportation Mode')
    plt.ylabel('Utility Degree')
    plt.title('Utility Degrees of Transportation Modes')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('utility_degrees.png')
    
    # Create shortened criteria labels
    short_criteria = []
    for criterion in criteria:
        # Extract the main part of the criterion
        if "in terms of" in criterion:
            short_criterion = criterion.split("in terms of")[1].strip()
        else:
            short_criterion = criterion
        short_criteria.append(short_criterion)
    
    # Create a bar chart of criteria weights
    plt.figure(figsize=(12, 6))
    plt.bar(short_criteria, weights)
    plt.xlabel('Criterion')
    plt.ylabel('Weight')
    plt.title('Criteria Weights')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('criteria_weights.png')

if __name__ == "__main__":
    # Apply the IVPF-WISP method to the transportation survey data
    utility_degrees, rankings, alternatives, criteria, weights, benefit_indices, cost_indices = apply_ivpf_wisp_to_survey_data('survey_results.xlsx')
    
    # Visualize the results
    visualize_results(utility_degrees, rankings, alternatives, criteria, weights, benefit_indices, cost_indices)

