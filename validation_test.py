# validation_test.py

# This file contains the validation logic for your IVPF-WISP application.
# It can be imported and used in your Streamlit app.

import sys
sys.path.append(".") # Add current directory to path to import ivpf_wisp
from ivpf_wisp import (
    normalize_decision_matrix,
    calculate_wsd_wsr,
    calculate_wpd_wpr,
    calculate_utility_degrees,
    ivpf_score,
    ivpf_accuracy,
    ivpf_compare,
    ivpfgdwa_operator,
    ivpfgdwg_operator,
    ivpf_entropy,
    entropy_based_weights,
    piprecia_weights,
    integrated_weights
)

# --- Extracted Data from Article ---

# Criteria Types
CRITERIA_TYPES = {
    "Stakeholder influence": "Benefit",
    "Social acceptability": "Benefit",
    "Population growth": "Benefit",
    "Employment and job opportunities": "Benefit",
    "Wage level": "Benefit",
    "Feed-in-tariffs": "Benefit",
    "R&Dgovernmental support": "Benefit",
    "Energy sales": "Benefit",
    "PVshare": "Benefit",
    "GHGemissions reduction": "Benefit",
    "Green disposal policies": "Benefit",
    "Technology for disposal": "Benefit",
    "Sourcing costs": "Cost",
    "Operation & maintenance (O&M) costs": "Cost",
    "Cost of capital": "Cost",
    "Country Risk Premium": "Cost",
    "Long-Term government bond yield (10-year)": "Cost",
    "Renewable energy target share gap": "Cost"
}

# Define the ordered list of criteria for consistent matrix creation
ORDERED_CRITERIA = [
    "Stakeholder influence",
    "Social acceptability",
    "Population growth",
    "Employment and job opportunities",
    "Wage level",
    "Feed-in-tariffs",
    "R&Dgovernmental support",
    "Energy sales",
    "PVshare",
    "GHGemissions reduction",
    "Green disposal policies",
    "Technology for disposal",
    "Sourcing costs",
    "Operation & maintenance (O&M) costs",
    "Cost of capital",
    "Country Risk Premium",
    "Long-Term government bond yield (10-year)",
    "Renewable energy target share gap"
]

# Mapping from full criteria names to their 'S' numbers as used in AGGREGATED_IVPF_DECISION_MATRIX
CRITERIA_S_MAPPING = {
    "Stakeholder influence": "S1",
    "Social acceptability": "S2",
    "Population growth": "S3",
    "Employment and job opportunities": "S4",
    "Wage level": "S5",
    "Feed-in-tariffs": "S6",
    "R&Dgovernmental support": "S7",
    "Energy sales": "S8",
    "PVshare": "S9",
    "GHGemissions reduction": "S10",
    "Green disposal policies": "S11",
    "Technology for disposal": "S12",
    "Sourcing costs": "S13",
    "Operation & maintenance (O&M) costs": "S14",
    "Cost of capital": "S15",
    "Country Risk Premium": "S16",
    "Long-Term government bond yield (10-year)": "S17",
    "Renewable energy target share gap": "S18"
}

# Aggregated IVPF Decision Matrix (AIVPFDM) - Table 5
AGGREGATED_IVPF_DECISION_MATRIX = {
    'Q1': {
        'S1': ([0.441, 0.573], [0.564, 0.665]),
        'S2': ([0.626, 0.727], [0.411, 0.506]),
        'S3': ([0.651, 0.795], [0.395, 0.506]),
        'S4': ([0.599, 0.739], [0.439, 0.553]),
        'S5': ([0.453, 0.584], [0.562, 0.664]),
        'S6': ([0.681, 0.797], [0.335, 0.458]),
        'S7': ([0.509, 0.649], [0.521, 0.623]),
        'S8': ([0.717, 0.834], [0.297, 0.446]),
        'S9': ([0.302, 0.395], [0.710, 0.794]),
        'S10': ([0.251, 0.345], [0.755, 0.827]),
        'S11': ([0.301, 0.391], [0.714, 0.803]),
        'S12': ([0.229, 0.327], [0.774, 0.840]),
        'S13': ([0.208, 0.303], [0.788, 0.854]),
        'S14': ([0.252, 0.345], [0.754, 0.827]),
        'S15': ([0.540, 0.683], [0.493, 0.594]),
        'S16': ([0.630, 0.731], [0.405, 0.500]),
        'S17': ([0.609, 0.707], [0.427, 0.522]),
        'S18': ([0.793, 0.879], [0.221, 0.312])
    },
    'Q2': {
        'S1': ([0.601, 0.751], [0.443, 0.544]),
        'S2': ([0.644, 0.774], [0.394, 0.491]),
        'S3': ([0.755, 0.867], [0.256, 0.403]),
        'S4': ([0.673, 0.798], [0.349, 0.487]),
        'S5': ([0.712, 0.830], [0.307, 0.458]),
        'S6': ([0.701, 0.822], [0.318, 0.462]),
        'S7': ([0.696, 0.814], [0.333, 0.425]),
        'S8': ([0.731, 0.844], [0.286, 0.411]),
        'S9': ([0.213, 0.305], [0.785, 0.852]),
        'S10': ([0.298, 0.395], [0.706, 0.798]),
        'S11': ([0.165, 0.260], [0.819, 0.874]),
        'S12': ([0.235, 0.327], [0.769, 0.837]),
        'S13': ([0.275, 0.374], [0.728, 0.815]),
        'S14': ([0.270, 0.369], [0.736, 0.813]),
        'S15': ([0.595, 0.731], [0.423, 0.546]),
        'S16': ([0.678, 0.805], [0.342, 0.479]),
        'S17': ([0.551, 0.701], [0.481, 0.583]),
        'S18': ([0.721, 0.838], [0.292, 0.439])
    },
    'Q3': {
        'S1': ([0.489, 0.627], [0.533, 0.634]),
        'S2': ([0.546, 0.696], [0.477, 0.577]),
        'S3': ([0.433, 0.553], [0.583, 0.684]),
        'S4': ([0.552, 0.676], [0.466, 0.592]),
        'S5': ([0.547, 0.681], [0.491, 0.606]),
        'S6': ([0.646, 0.769], [0.371, 0.513]),
        'S7': ([0.646, 0.769], [0.371, 0.513]),
        'S8': ([0.607, 0.758], [0.435, 0.536]),
        'S9': ([0.384, 0.331], [0.585, 0.773]),
        'S10': ([0.296, 0.395], [0.708, 0.799]),
        'S11': ([0.196, 0.292], [0.798, 0.859]),
        'S12': ([0.259, 0.355], [0.750, 0.818]),
        'S13': ([0.319, 0.417], [0.689, 0.776]),
        'S14': ([0.260, 0.359], [0.747, 0.819]),
        'S15': ([0.523, 0.665], [0.504, 0.605]),
        'S16': ([0.557, 0.671], [0.442, 0.555]),
        'S17': ([0.600, 0.739], [0.425, 0.548]),
        'S18': ([0.540, 0.670], [0.487, 0.601])
    },
    'Q4': {
        'S1': ([0.478, 0.607], [0.544, 0.645]),
        'S2': ([0.721, 0.838], [0.292, 0.439]),
        'S3': ([0.509, 0.649], [0.521, 0.623]),
        'S4': ([0.469, 0.604], [0.544, 0.645]),
        'S5': ([0.553, 0.687], [0.500, 0.617]),
        'S6': ([0.563, 0.714], [0.465, 0.566]),
        'S7': ([0.668, 0.779], [0.367, 0.460]),
        'S8': ([0.523, 0.651], [0.497, 0.612]),
        'S9': ([0.260, 0.358], [0.743, 0.824]),
        'S10': ([0.192, 0.279], [0.810, 0.867]),
        'S11': ([0.232, 0.327], [0.772, 0.844]),
        'S12': ([0.319, 0.417], [0.689, 0.776]),
        'S13': ([0.324, 0.422], [0.684, 0.772]),
        'S14': ([0.315, 0.412], [0.693, 0.780]),
        'S15': ([0.667, 0.800], [0.360, 0.489]),
        'S16': ([0.632, 0.773], [0.391, 0.511]),
        'S17': ([0.565, 0.689], [0.477, 0.606]),
        'S18': ([0.601, 0.726], [0.417, 0.552])
    },
    'Q5': {
        'S1': ([0.506, 0.647], [0.514, 0.615]),
        'S2': ([0.433, 0.553], [0.583, 0.684]),
        'S3': ([0.441, 0.578], [0.616, 0.703]),
        'S4': ([0.655, 0.786], [0.385, 0.482]),
        'S5': ([0.652, 0.790], [0.380, 0.500]),
        'S6': ([0.763, 0.855], [0.259, 0.341]),
        'S7': ([0.584, 0.712], [0.445, 0.571]),
        'S8': ([0.716, 0.816], [0.304, 0.420]),
        'S9': ([0.239, 0.337], [0.764, 0.835]),
        'S10': ([0.224, 0.323], [0.779, 0.840]),
        'S11': ([0.210, 0.307], [0.789, 0.850]),
        'S12': ([0.290, 0.387], [0.715, 0.802]),
        'S13': ([0.319, 0.417], [0.689, 0.776]),
        'S14': ([0.337, 0.433], [0.672, 0.760]),
        'S15': ([0.573, 0.706], [0.441, 0.565]),
        'S16': ([0.686, 0.797], [0.337, 0.438]),
        'S17': ([0.704, 0.809], [0.320, 0.429]),
        'S18': ([0.724, 0.843], [0.294, 0.443])
    }
}

# Overall Utility Measures (OUMs) and Ranking - Table 11
EXPECTED_OUM_AND_RANKING = {
    'Q1': {'usd': 0.958, 'usr': 0.875, 'upd': 0.943, 'upr': 0.940, 'ui': 0.9291, 'ranking': 2},
    'Q2': {'usd': 1.000, 'usr': 1.000, 'upd': 1.000, 'upr': 1.000, 'ui': 1.0000, 'ranking': 1},
    'Q3': {'usd': 0.904, 'usr': 0.713, 'upd': 0.899, 'upr': 0.894, 'ui': 0.8525, 'ranking': 5},
    'Q4': {'usd': 0.922, 'usr': 0.764, 'upd': 0.915, 'upr': 0.910, 'ui': 0.8778, 'ranking': 4},
    'Q5': {'usd': 0.963, 'usr': 0.852, 'upd': 0.942, 'upr': 0.936, 'ui': 0.9232, 'ranking': 3}
}

# Combined Criteria Weights (from article, using woj as it has 18 values)
CRITERIA_WEIGHTS = {
    "Stakeholder influence": 0.0145,
    "Social acceptability": 0.0430,
    "Population growth": 0.0401,
    "Employment and job opportunities": 0.0352,
    "Wage level": 0.0341,
    "Feed-in-tariffs": 0.0606,
    "R&Dgovernmental support": 0.0416,
    "Energy sales": 0.0558,
    "PVshare": 0.0815,
    "GHGemissions reduction": 0.0878,
    "Green disposal policies": 0.0969,
    "Technology for disposal": 0.0833,
    "Sourcing costs": 0.0758,
    "Operation & maintenance (O&M) costs": 0.0769,
    "Cost of capital": 0.0281,
    "Country Risk Premium": 0.0483,
    "Long-Term government bond yield (10-year)": 0.0352,
    "Renewable energy target share gap": 0.0613
}

def run_ivpf_wisp_calculation(decision_matrix_dict, criteria_types_dict, criteria_weights_dict):
    """
    Runs the IVPF-WISP calculation using the provided data.
    """
    alternatives = list(decision_matrix_dict.keys())
    criteria_names = ORDERED_CRITERIA # Use the predefined order of criteria

    # 1. Prepare the decision matrix in the format expected by ivpf_wisp functions
    # Convert dictionary to list of lists, maintaining criteria order
    decision_matrix_list = []
    for alt in alternatives:
        row = []
        for crit_full_name in criteria_names:
            crit_s_name = CRITERIA_S_MAPPING[crit_full_name] # Get the 'S' name
            row.append(decision_matrix_dict[alt][crit_s_name]) # Use 'S' name to access
        decision_matrix_list.append(row)

    # 2. Prepare benefit and cost indices
    benefit_indices = [i for i, crit in enumerate(criteria_names) if criteria_types_dict[crit] == "Benefit"]
    cost_indices = [i for i, crit in enumerate(criteria_names) if criteria_types_dict[crit] == "Cost"]

    # 3. Prepare weights as a list in the correct order
    weights_list = [criteria_weights_dict[crit] for crit in criteria_names]

    # 4. Normalize the decision matrix
    normalized_matrix = normalize_decision_matrix(decision_matrix_list, benefit_indices, cost_indices)

    # 5. Calculate WSD and WSR
    wsd_scores, wsr_values = calculate_wsd_wsr(normalized_matrix, weights_list)

    # 6. Calculate WPD and WPR
    wpd_scores, wpr_values = calculate_wpd_wpr(normalized_matrix, weights_list)

    # 7. Calculate Overall Utility Degrees (OUMs)
    overall_utility_degrees = calculate_utility_degrees(wsd_scores, wsr_values, wpd_scores, wpr_values)

    calculated_oums = {}
    for i, alt in enumerate(alternatives):
        calculated_oums[alt] = {
            'ui': overall_utility_degrees[i]
        }

    # 8. Calculate Ranking based on 'ui' values
    sorted_oums = sorted(calculated_oums.items(), key=lambda item: item[1]['ui'], reverse=True)
    calculated_ranking = {item[0]: i + 1 for i, item in enumerate(sorted_oums)}

    return calculated_oums, calculated_ranking

def compare_results(calculated_oums, calculated_ranking, expected_oums, expected_ranking):
    """
    Compares calculated results with expected results and generates a report.
    """
    report = []
    discrepancies_found = False

    report.append("--- Validation Report ---")
    report.append("\nOverall Utility Measures (OUMs) Comparison:")
    for q_key, calc_oums in calculated_oums.items():
        exp_oums = expected_oums.get(q_key)
        if exp_oums:
            report.append(f"  Alternative {q_key}:")
            # Only compare 'ui' for now, as that's what's calculated and returned
            calc_value = calc_oums.get('ui')
            exp_value = exp_oums.get('ui')
            if exp_value is not None:
                # Using a small tolerance for float comparison
                if abs(calc_value - exp_value) > 1e-4:
                    report.append(f"    - UI: Calculated={calc_value:.4f}, Expected={exp_value:.4f} (DISCREPANCY)")
                    discrepancies_found = True
                else:
                    report.append(f"    - UI: Calculated={calc_value:.4f}, Expected={exp_value:.4f} (MATCH)")
            else:
                report.append(f"  Alternative {q_key}: No expected UI found.")
                discrepancies_found = True
        else:
            report.append(f"  Alternative {q_key}: No expected OUMs found.")
            discrepancies_found = True

    report.append("\nRanking Comparison:")
    for q_key, calc_rank in calculated_ranking.items():
        exp_rank = expected_oums.get(q_key, {}).get('ranking')
        if exp_rank is not None:
            if calc_rank != exp_rank:
                report.append(f"  Alternative {q_key}: Calculated Rank={calc_rank}, Expected Rank={exp_rank} (DISCREPANCY)")
                discrepancies_found = True
            else:
                report.append(f"  Alternative {q_key}: Calculated Rank={calc_rank}, Expected Rank={exp_rank} (MATCH)")
        else:
            report.append(f"  Alternative {q_key}: No expected ranking found.")
            discrepancies_found = True

    report.append("\n--- Summary ---")
    if discrepancies_found:
        report.append("Validation Status: DISCREPANCIES FOUND. Please review the detailed report above.")
    else:
        report.append("Validation Status: SUCCESS. All calculated results match the article's expected results within tolerance.")

    return "\n".join(report)

def run_validation():
    """
    Main function to run the validation test.
    Returns the validation report as a string.
    """
    calculated_oums, calculated_ranking = run_ivpf_wisp_calculation(
        AGGREGATED_IVPF_DECISION_MATRIX,
        CRITERIA_TYPES,
        CRITERIA_WEIGHTS
    )

    # Prepare expected ranking for comparison
    expected_ranking_only = {k: v['ranking'] for k, v in EXPECTED_OUM_AND_RANKING.items()}

    validation_report = compare_results(
        calculated_oums,
        calculated_ranking,
        EXPECTED_OUM_AND_RANKING,
        expected_ranking_only
    )
    
    return validation_report

# Main validation execution (for direct running of this script)
if __name__ == "__main__":
    print(run_validation())

