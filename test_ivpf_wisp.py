"""
Test script for the IVPF-WISP implementation
"""

import numpy as np
import pandas as pd
from ivpf_wisp import *

def test_ivpf_operations():
    """Test basic IVPF operations"""
    print("Testing IVPF operations...")
    
    # Test IVPF score function
    ivpf1 = ([0.6, 0.7], [0.3, 0.4])
    score1 = ivpf_score(ivpf1)
    print(f"Score of {ivpf1}: {score1}")
    
    # Test IVPF accuracy function
    accuracy1 = ivpf_accuracy(ivpf1)
    print(f"Accuracy of {ivpf1}: {accuracy1}")
    
    # Test IVPF comparison
    ivpf2 = ([0.7, 0.8], [0.2, 0.3])
    comparison = ivpf_compare(ivpf1, ivpf2)
    print(f"Comparison of {ivpf1} and {ivpf2}: {comparison}")
    
    print("IVPF operations test completed.\n")

def test_ivpf_aggregation():
    """Test IVPF aggregation operators"""
    print("Testing IVPF aggregation operators...")
    
    # Test data
    ivpf_numbers = [
        ([0.6, 0.7], [0.3, 0.4]),
        ([0.7, 0.8], [0.2, 0.3]),
        ([0.5, 0.6], [0.4, 0.5])
    ]
    weights = [0.3, 0.5, 0.2]
    
    # Test IVPFGDWA operator
    result_gdwa = ivpfgdwa_operator(ivpf_numbers, weights)
    print(f"IVPFGDWA result: {result_gdwa}")
    print(f"Score: {ivpf_score(result_gdwa)}")
    
    # Test IVPFGDWG operator
    result_gdwg = ivpfgdwg_operator(ivpf_numbers, weights)
    print(f"IVPFGDWG result: {result_gdwg}")
    print(f"Score: {ivpf_score(result_gdwg)}")
    
    print("IVPF aggregation operators test completed.\n")

def test_entropy_weights():
    """Test entropy-based weighting method"""
    print("Testing entropy-based weighting method...")
    
    # Test decision matrix
    decision_matrix = [
        [([0.6, 0.7], [0.3, 0.4]), ([0.7, 0.8], [0.2, 0.3]), ([0.5, 0.6], [0.4, 0.5])],
        [([0.7, 0.8], [0.2, 0.3]), ([0.6, 0.7], [0.3, 0.4]), ([0.8, 0.9], [0.1, 0.2])],
        [([0.5, 0.6], [0.4, 0.5]), ([0.8, 0.9], [0.1, 0.2]), ([0.6, 0.7], [0.3, 0.4])]
    ]
    
    # Calculate entropy-based weights
    weights = entropy_based_weights(decision_matrix)
    print(f"Entropy-based weights: {weights}")
    print(f"Sum of weights: {sum(weights)}")
    
    print("Entropy-based weighting method test completed.\n")

def test_piprecia_weights():
    """Test PIPRECIA method for subjective weights"""
    print("Testing PIPRECIA method...")
    
    # Test criteria importance
    criteria_importance = {
        "Criterion 1": 0.8,
        "Criterion 2": 0.6,
        "Criterion 3": 0.7,
        "Criterion 4": 0.9,
        "Criterion 5": 0.5
    }
    
    # Calculate PIPRECIA weights
    weights = piprecia_weights(criteria_importance)
    print(f"PIPRECIA weights: {weights}")
    print(f"Sum of weights: {sum(weights.values())}")
    
    print("PIPRECIA method test completed.\n")

def test_integrated_weights():
    """Test integrated weighting procedure"""
    print("Testing integrated weighting procedure...")
    
    # Test weights
    objective_weights = [0.3, 0.4, 0.3]
    subjective_weights = [0.2, 0.5, 0.3]
    
    # Calculate integrated weights
    weights = integrated_weights(objective_weights, subjective_weights, 0.6)
    print(f"Integrated weights: {weights}")
    print(f"Sum of weights: {sum(weights)}")
    
    print("Integrated weighting procedure test completed.\n")

def test_wisp_method():
    """Test WISP method"""
    print("Testing WISP method...")
    
    # Test decision matrix
    decision_matrix = [
        [([0.6, 0.7], [0.3, 0.4]), ([0.7, 0.8], [0.2, 0.3]), ([0.5, 0.6], [0.4, 0.5]), ([0.8, 0.9], [0.1, 0.2])],
        [([0.7, 0.8], [0.2, 0.3]), ([0.6, 0.7], [0.3, 0.4]), ([0.8, 0.9], [0.1, 0.2]), ([0.7, 0.8], [0.2, 0.3])],
        [([0.5, 0.6], [0.4, 0.5]), ([0.8, 0.9], [0.1, 0.2]), ([0.6, 0.7], [0.3, 0.4]), ([0.5, 0.6], [0.4, 0.5])]
    ]
    
    # Define weights, benefit indices, and cost indices
    weights = [0.3, 0.2, 0.3, 0.2]
    benefit_indices = [0, 1]  # First two criteria are benefit
    cost_indices = [2, 3]     # Last two criteria are cost
    
    # Apply WISP method
    utility_degrees, rankings = ivpf_wisp(decision_matrix, weights, benefit_indices, cost_indices)
    
    print(f"Utility degrees: {utility_degrees}")
    print(f"Rankings (0-indexed): {rankings}")
    print(f"Best alternative: Alternative {rankings[0] + 1}")
    
    print("WISP method test completed.\n")

def test_linguistic_conversion():
    """Test conversion from linguistic ratings to IVPF numbers"""
    print("Testing linguistic conversion...")
    
    # Test linguistic ratings matrix
    ratings_matrix = [
        ["Good", "Very Good", "Fair", "Excellent"],
        ["Very Good", "Good", "Excellent", "Very Good"],
        ["Fair", "Excellent", "Good", "Fair"]
    ]
    
    # Convert to IVPF decision matrix
    ivpf_matrix = create_ivpf_decision_matrix(ratings_matrix)
    
    print("Linguistic ratings matrix:")
    for row in ratings_matrix:
        print(row)
    
    print("\nIVPF decision matrix:")
    for row in ivpf_matrix:
        print(row)
    
    print("Linguistic conversion test completed.\n")

def run_all_tests():
    """Run all tests"""
    test_ivpf_operations()
    test_ivpf_aggregation()
    test_entropy_weights()
    test_piprecia_weights()
    test_integrated_weights()
    test_wisp_method()
    test_linguistic_conversion()

if __name__ == "__main__":
    run_all_tests()

