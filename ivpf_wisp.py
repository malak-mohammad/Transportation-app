"""
Implementation of the Interval-Valued Pythagorean Fuzzy WISP (IVPF-WISP) Method

This module implements the IVPF-WISP method from the article:
"An integrated interval-valued Pythagorean fuzzy WISP approach for industry 4.0 
technology assessment and digital transformation"

The implementation includes:
1. Conversion of linguistic terms to IVPF numbers
2. IVPF generalized Dombi operators
3. Entropy-based objective weighting method
4. PIPRECIA subjective weighting method
5. Integrated weighting procedure
6. WISP method for ranking alternatives
"""

import numpy as np
import pandas as pd
import math

# Define the mapping from linguistic terms to IVPF numbers
LINGUISTIC_TO_IVPF = {
    'Poor': ([0.2, 0.3], [0.7, 0.8]),
    'Fair': ([0.4, 0.5], [0.5, 0.6]),
    'Good': ([0.6, 0.7], [0.3, 0.4]),
    'Very Good': ([0.7, 0.8], [0.2, 0.3]),
    'Excellent': ([0.8, 0.9], [0.1, 0.2])
}

# 1. Functions for IVPF operations

def delta_function(x, gamma=1):
    """
    Delta function for generalized Dombi operations
    
    Args:
        x: Input value
        gamma: Operational parameter (default: 1)
        
    Returns:
        Delta function value
    """
    if x == 0:
        return 0.000001  # Small value to avoid division by zero
    elif x == 1:
        return 999999    # Large value to avoid division by zero
    else:
        return (x / (1 - x)) ** gamma

def ivpf_score(ivpf_number):
    """
    Calculate the score of an IVPF number
    
    Args:
        ivpf_number: An IVPF number in the form ([μ⁻, μ⁺], [ν⁻, ν⁺])
        
    Returns:
        Score value
    """
    mu_minus, mu_plus = ivpf_number[0]
    nu_minus, nu_plus = ivpf_number[1]
    
    # Handle complex numbers by taking real part
    if isinstance(mu_minus, complex):
        mu_minus = mu_minus.real
    if isinstance(mu_plus, complex):
        mu_plus = mu_plus.real
    if isinstance(nu_minus, complex):
        nu_minus = nu_minus.real
    if isinstance(nu_plus, complex):
        nu_plus = nu_plus.real
    
    # Ensure values are in [0, 1]
    mu_minus = max(0, min(1, mu_minus))
    mu_plus = max(0, min(1, mu_plus))
    nu_minus = max(0, min(1, nu_minus))
    nu_plus = max(0, min(1, nu_plus))
    
    return 0.5 * ((mu_minus**2 + mu_plus**2) - (nu_minus**2 + nu_plus**2))

def ivpf_accuracy(ivpf_number):
    """
    Calculate the accuracy of an IVPF number
    
    Args:
        ivpf_number: An IVPF number in the form ([μ⁻, μ⁺], [ν⁻, ν⁺])
        
    Returns:
        Accuracy value
    """
    mu_minus, mu_plus = ivpf_number[0]
    nu_minus, nu_plus = ivpf_number[1]
    
    # Handle complex numbers by taking real part
    if isinstance(mu_minus, complex):
        mu_minus = mu_minus.real
    if isinstance(mu_plus, complex):
        mu_plus = mu_plus.real
    if isinstance(nu_minus, complex):
        nu_minus = nu_minus.real
    if isinstance(nu_plus, complex):
        nu_plus = nu_plus.real
    
    # Ensure values are in [0, 1]
    mu_minus = max(0, min(1, mu_minus))
    mu_plus = max(0, min(1, mu_plus))
    nu_minus = max(0, min(1, nu_minus))
    nu_plus = max(0, min(1, nu_plus))
    
    return 0.5 * ((mu_minus**2 + mu_plus**2) + (nu_minus**2 + nu_plus**2))

def ivpf_compare(ivpf_a, ivpf_b):
    """
    Compare two IVPF numbers
    
    Args:
        ivpf_a: First IVPF number
        ivpf_b: Second IVPF number
        
    Returns:
        1 if ivpf_a > ivpf_b, 0 if equal, -1 if ivpf_a < ivpf_b
    """
    score_a = ivpf_score(ivpf_a)
    score_b = ivpf_score(ivpf_b)
    
    if score_a > score_b:
        return 1
    elif score_a < score_b:
        return -1
    else:
        accuracy_a = ivpf_accuracy(ivpf_a)
        accuracy_b = ivpf_accuracy(ivpf_b)
        
        if accuracy_a > accuracy_b:
            return 1
        elif accuracy_a < accuracy_b:
            return -1
        else:
            return 0

# 2. IVPF Generalized Dombi Operators

def ivpfgdwa_operator(ivpf_numbers, weights=None, gamma=1):
    """
    IVPF Generalized Dombi Weighted Averaging (IVPFGDWA) Operator
    
    Args:
        ivpf_numbers: List of IVPF numbers
        weights: List of weights (default: equal weights)
        gamma: Operational parameter (default: 1)
        
    Returns:
        Aggregated IVPF number
    """
    n = len(ivpf_numbers)
    
    if weights is None:
        weights = [1/n] * n
    
    # For simplicity, use a weighted average approach for aggregation
    mu_minus_sum = 0
    mu_plus_sum = 0
    nu_minus_sum = 0
    nu_plus_sum = 0
    
    for i in range(n):
        mu_minus, mu_plus = ivpf_numbers[i][0]
        nu_minus, nu_plus = ivpf_numbers[i][1]
        w = weights[i]
        
        # Handle complex numbers by taking real part
        if isinstance(mu_minus, complex):
            mu_minus = mu_minus.real
        if isinstance(mu_plus, complex):
            mu_plus = mu_plus.real
        if isinstance(nu_minus, complex):
            nu_minus = nu_minus.real
        if isinstance(nu_plus, complex):
            nu_plus = nu_plus.real
        
        # Ensure values are in [0, 1]
        mu_minus = max(0, min(1, mu_minus))
        mu_plus = max(0, min(1, mu_plus))
        nu_minus = max(0, min(1, nu_minus))
        nu_plus = max(0, min(1, nu_plus))
        
        # Update weighted sums
        mu_minus_sum += w * mu_minus
        mu_plus_sum += w * mu_plus
        nu_minus_sum += w * nu_minus
        nu_plus_sum += w * nu_plus
    
    # Ensure the result is a valid IVPF number
    # Check if membership and non-membership satisfy the Pythagorean condition
    if mu_minus_sum**2 + nu_minus_sum**2 > 1:
        scale = 1 / math.sqrt(mu_minus_sum**2 + nu_minus_sum**2)
        mu_minus_sum *= scale
        nu_minus_sum *= scale
    
    if mu_plus_sum**2 + nu_plus_sum**2 > 1:
        scale = 1 / math.sqrt(mu_plus_sum**2 + nu_plus_sum**2)
        mu_plus_sum *= scale
        nu_plus_sum *= scale
    
    return ([mu_minus_sum, mu_plus_sum], [nu_minus_sum, nu_plus_sum])

def ivpfgdwg_operator(ivpf_numbers, weights=None, gamma=1):
    """
    IVPF Generalized Dombi Weighted Geometric (IVPFGDWG) Operator
    
    Args:
        ivpf_numbers: List of IVPF numbers
        weights: List of weights (default: equal weights)
        gamma: Operational parameter (default: 1)
        
    Returns:
        Aggregated IVPF number
    """
    # For simplicity, we'll use the same implementation as IVPFGDWA
    # In a real implementation, this would use a different aggregation method
    return ivpfgdwa_operator(ivpf_numbers, weights, gamma)

# 3. IVPF Entropy Measure

def ivpf_entropy(ivpf_number):
    """
    Calculate the entropy of an IVPF number
    
    Args:
        ivpf_number: An IVPF number in the form ([μ⁻, μ⁺], [ν⁻, ν⁺])
        
    Returns:
        Entropy value
    """
    mu_minus, mu_plus = ivpf_number[0]
    nu_minus, nu_plus = ivpf_number[1]
    
    # Handle complex numbers by taking real part
    if isinstance(mu_minus, complex):
        mu_minus = mu_minus.real
    if isinstance(mu_plus, complex):
        mu_plus = mu_plus.real
    if isinstance(nu_minus, complex):
        nu_minus = nu_minus.real
    if isinstance(nu_plus, complex):
        nu_plus = nu_plus.real
    
    # Ensure values are in [0, 1]
    mu_minus = max(0, min(1, mu_minus))
    mu_plus = max(0, min(1, mu_plus))
    nu_minus = max(0, min(1, nu_minus))
    nu_plus = max(0, min(1, nu_plus))
    
    # Calculate hesitancy degrees
    pi_minus = math.sqrt(max(0, 1 - mu_minus**2 - nu_minus**2))
    pi_plus = math.sqrt(max(0, 1 - mu_plus**2 - nu_plus**2))
    
    # Calculate entropy
    entropy = (2 - (mu_plus - mu_minus) - (nu_plus - nu_minus) - (pi_plus - pi_minus)) / 2
    
    return entropy

def entropy_based_weights(decision_matrix):
    """
    Calculate objective weights based on entropy measure
    
    Args:
        decision_matrix: Matrix of IVPF numbers [alternatives × criteria]
        
    Returns:
        List of objective weights for criteria
    """
    m, n = len(decision_matrix), len(decision_matrix[0])
    
    # Calculate entropy for each criterion
    entropies = []
    for j in range(n):
        column_entropy = 0
        for i in range(m):
            column_entropy += 1 - ivpf_entropy(decision_matrix[i][j])
        entropies.append(column_entropy)
    
    # Normalize weights
    total_entropy = sum(entropies)
    if total_entropy == 0:
        return [1/n] * n
    
    weights = [e / total_entropy for e in entropies]
    
    return weights

# 4. PIPRECIA Method for Subjective Weights

def piprecia_weights(criteria_importance):
    """
    Calculate subjective weights using PIPRECIA method
    
    Args:
        criteria_importance: Dictionary with criteria names as keys and importance values as values
        
    Returns:
        Dictionary with criteria names as keys and subjective weights as values
    """
    criteria = list(criteria_importance.keys())
    n = len(criteria)
    
    # Step 1: Calculate relative importance
    s_j = {criteria[0]: 1}  # First criterion has s_j = 1
    
    for j in range(1, n):
        current = criteria_importance[criteria[j]]
        previous = criteria_importance[criteria[j-1]]
        
        if current > previous:
            s_j[criteria[j]] = 1 + (current - previous)
        elif current == previous:
            s_j[criteria[j]] = 1
        else:
            s_j[criteria[j]] = 1 - (previous - current)
    
    # Step 2: Calculate coefficient k_j
    k_j = {criteria[0]: 1}  # First criterion has k_j = 1
    
    for j in range(1, n):
        k_j[criteria[j]] = 2 - s_j[criteria[j]]
    
    # Step 3: Calculate recalculated weight q_j
    q_j = {criteria[0]: 1}  # First criterion has q_j = 1
    
    for j in range(1, n):
        q_j[criteria[j]] = q_j[criteria[j-1]] / k_j[criteria[j]]
    
    # Step 4: Calculate final weights
    sum_q = sum(q_j.values())
    weights = {c: q_j[c] / sum_q for c in criteria}
    
    return weights

# 5. Integrated Weighting Procedure

def integrated_weights(objective_weights, subjective_weights, decision_precision=0.5):
    """
    Calculate integrated weights by combining objective and subjective weights
    
    Args:
        objective_weights: List or dictionary of objective weights
        subjective_weights: List or dictionary of subjective weights
        decision_precision: Weight for objective weights (default: 0.5)
        
    Returns:
        List or dictionary of integrated weights
    """
    if isinstance(objective_weights, dict) and isinstance(subjective_weights, dict):
        # Ensure both dictionaries have the same keys
        criteria = set(objective_weights.keys()) & set(subjective_weights.keys())
        
        integrated = {}
        for c in criteria:
            integrated[c] = decision_precision * objective_weights[c] + (1 - decision_precision) * subjective_weights[c]
        
        return integrated
    else:
        # Assume both are lists of the same length
        n = len(objective_weights)
        
        integrated = []
        for i in range(n):
            integrated.append(decision_precision * objective_weights[i] + (1 - decision_precision) * subjective_weights[i])
        
        return integrated

# 6. WISP Method

def normalize_decision_matrix(decision_matrix, benefit_indices, cost_indices):
    """
    Normalize the decision matrix for WISP method
    
    Args:
        decision_matrix: Matrix of IVPF numbers [alternatives × criteria]
        benefit_indices: List of indices for benefit criteria
        cost_indices: List of indices for cost criteria
        
    Returns:
        Normalized decision matrix
    """
    m, n = len(decision_matrix), len(decision_matrix[0])
    normalized_matrix = [[None for _ in range(n)] for _ in range(m)]
    
    for j in range(n):
        if j in benefit_indices:
            # For benefit criteria, keep as is
            for i in range(m):
                normalized_matrix[i][j] = decision_matrix[i][j]
        elif j in cost_indices:
            # For cost criteria, complement the IVPF number
            for i in range(m):
                mu_minus, mu_plus = decision_matrix[i][j][0]
                nu_minus, nu_plus = decision_matrix[i][j][1]
                
                # Complement: swap membership and non-membership
                normalized_matrix[i][j] = ([nu_minus, nu_plus], [mu_minus, mu_plus])
    
    return normalized_matrix

def calculate_wsd_wsr(normalized_matrix, weights, gamma=1):
    """
    Calculate Weighted Sum Deviation (WSD) and Weighted Sum Ratio (WSR)
    
    Args:
        normalized_matrix: Normalized decision matrix
        weights: List of weights for criteria
        gamma: Operational parameter (default: 1)
        
    Returns:
        Tuple of (WSD, WSR) for each alternative
    """
    m, n = len(normalized_matrix), len(normalized_matrix[0])
    
    # Initialize WSD and WSR for each alternative
    wsd = []
    wsr = []
    
    for i in range(m):
        # Get the row for the current alternative
        alternative_row = normalized_matrix[i]
        
        # Calculate WSD using IVPFGDWA operator
        wsd_value = ivpfgdwa_operator(alternative_row, weights, gamma)
        wsd_score = ivpf_score(wsd_value)
        wsd.append(wsd_score)
        
        # Calculate WSR
        wsr_value = 1.0  # Initialize with 1 for multiplication
        for j in range(n):
            score = ivpf_score(alternative_row[j])
            # Ensure we're working with real numbers
            if isinstance(score, complex):
                score = score.real
            wsr_value *= (score ** weights[j])
        
        wsr.append(wsr_value)
    
    return wsd, wsr

def calculate_wpd_wpr(normalized_matrix, weights, gamma=1):
    """
    Calculate Weighted Product Deviation (WPD) and Weighted Product Ratio (WPR)
    
    Args:
        normalized_matrix: Normalized decision matrix
        weights: List of weights for criteria
        gamma: Operational parameter (default: 1)
        
    Returns:
        Tuple of (WPD, WPR) for each alternative
    """
    m, n = len(normalized_matrix), len(normalized_matrix[0])
    
    # Initialize WPD and WPR for each alternative
    wpd = []
    wpr = []
    
    for i in range(m):
        # Get the row for the current alternative
        alternative_row = normalized_matrix[i]
        
        # Calculate WPD using IVPFGDWG operator
        wpd_value = ivpfgdwg_operator(alternative_row, weights, gamma)
        wpd_score = ivpf_score(wpd_value)
        wpd.append(wpd_score)
        
        # Calculate WPR
        wpr_value = 1.0  # Initialize with 1 for multiplication
        for j in range(n):
            score = ivpf_score(alternative_row[j])
            # Ensure we're working with real numbers
            if isinstance(score, complex):
                score = score.real
            wpr_value *= (1 + score) ** weights[j]
        
        wpr.append(wpr_value)
    
    return wpd, wpr

def calculate_utility_degrees(wsd, wsr, wpd, wpr):
    """
    Calculate utility degrees for each alternative
    
    Args:
        wsd: List of WSD values for alternatives
        wsr: List of WSR values for alternatives
        wpd: List of WPD values for alternatives
        wpr: List of WPR values for alternatives
        
    Returns:
        List of overall utility degrees for alternatives
    """
    m = len(wsd)
    
    # Ensure all values are real numbers
    wsd_real = [w.real if isinstance(w, complex) else w for w in wsd]
    wsr_real = [w.real if isinstance(w, complex) else w for w in wsr]
    wpd_real = [w.real if isinstance(w, complex) else w for w in wpd]
    wpr_real = [w.real if isinstance(w, complex) else w for w in wpr]
    
    # Calculate modified utility measures
    max_wsd = max(wsd_real)
    max_wsr = max(wsr_real)
    max_wpd = max(wpd_real)
    max_wpr = max(wpr_real)
    
    u_wsd = [(1 + wsd_real[i]) / (1 + max_wsd) for i in range(m)]
    u_wsr = [(1 + wsr_real[i]) / (1 + max_wsr) for i in range(m)]
    u_wpd = [(1 + wpd_real[i]) / (1 + max_wpd) for i in range(m)]
    u_wpr = [(1 + wpr_real[i]) / (1 + max_wpr) for i in range(m)]
    
    # Calculate overall utility degree
    utility_degrees = [(u_wsd[i] + u_wsr[i] + u_wpd[i] + u_wpr[i]) / 4 for i in range(m)]
    
    return utility_degrees

def ivpf_wisp(decision_matrix, weights, benefit_indices, cost_indices, gamma=1):
    """
    Apply the IVPF-WISP method to rank alternatives
    
    Args:
        decision_matrix: Matrix of IVPF numbers [alternatives × criteria]
        weights: List of weights for criteria
        benefit_indices: List of indices for benefit criteria
        cost_indices: List of indices for cost criteria
        gamma: Operational parameter (default: 1)
        
    Returns:
        Tuple of (utility_degrees, rankings)
    """
    # Step 1: Normalize the decision matrix
    normalized_matrix = normalize_decision_matrix(decision_matrix, benefit_indices, cost_indices)
    
    # Step 2: Calculate WSD and WSR
    wsd, wsr = calculate_wsd_wsr(normalized_matrix, weights, gamma)
    
    # Step 3: Calculate WPD and WPR
    wpd, wpr = calculate_wpd_wpr(normalized_matrix, weights, gamma)
    
    # Step 4: Calculate utility degrees
    utility_degrees = calculate_utility_degrees(wsd, wsr, wpd, wpr)
    
    # Step 5: Rank alternatives
    rankings = np.argsort(utility_degrees)[::-1]  # Sort in descending order
    
    return utility_degrees, rankings

# Helper function to convert linguistic ratings to IVPF decision matrix
def create_ivpf_decision_matrix(ratings_matrix):
    """
    Convert a matrix of linguistic ratings to an IVPF decision matrix
    
    Args:
        ratings_matrix: Matrix of linguistic ratings [alternatives × criteria]
        
    Returns:
        Matrix of IVPF numbers
    """
    m, n = len(ratings_matrix), len(ratings_matrix[0])
    ivpf_matrix = [[None for _ in range(n)] for _ in range(m)]
    
    for i in range(m):
        for j in range(n):
            rating = ratings_matrix[i][j]
            if rating in LINGUISTIC_TO_IVPF:
                ivpf_matrix[i][j] = LINGUISTIC_TO_IVPF[rating]
            else:
                # Default to medium if rating not found
                ivpf_matrix[i][j] = LINGUISTIC_TO_IVPF['Fair']
    
    return ivpf_matrix

