"""
Streamlit web application for the IVPF-WISP method
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io
import base64
from ivpf_wisp import *

# Set page configuration
st.set_page_config(
    page_title="IVPF-WISP MCDM Method",
    page_icon="📊",
    layout="centered"
)

# Define the main function
def main():
    # Add a title and description
    st.title("Interval-Valued Pythagorean Fuzzy WISP Method")
    st.markdown("""
    This application implements the Multi-Criteria Decision-Making (MCDM) method from the article 
    "An integrated interval-valued Pythagorean fuzzy WISP approach for industry 4.0 technology assessment and digital transformation".
    
    The IVPF-WISP method combines the Weighted Sum and Product approaches to rank alternatives based on multiple criteria.
    """)
    
    # Create a sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Home", "Upload Data", "Manual Input", "About"])
    
    # Display the selected page
    if page == "Home":
        show_home_page()
    elif page == "Upload Data":
        show_upload_page()
    elif page == "Manual Input":
        show_manual_input_page()
    elif page == "About":
        show_about_page()

def show_home_page():
    """Display the home page"""
    col1, col2, col3 = st.columns([1, 3, 1]) 
    with col2: 
        st.image("pic3.gif", width=500)

    st.header("Welcome to the IVPF-WISP MCDM Method Application")

    st.markdown("""
    ### What is IVPF-WISP?
    
    The Interval-Valued Pythagorean Fuzzy WISP (IVPF-WISP) method is a multi-criteria decision-making approach that:
    
    1. Uses interval-valued Pythagorean fuzzy numbers to represent uncertainty in decision-making
    2. Combines both weighted sum and weighted product approaches
    3. Provides a comprehensive ranking of alternatives
    
    ### How to use this application:
    
    1. **Upload Data**: Upload an Excel file with your decision matrix
    2. **Manual Input**: Manually enter your alternatives, criteria, and ratings
    3. **About**: Learn more about the IVPF-WISP method and its implementation
    
    ### Example Application:
    
    This application has been used to analyze student transportation survey data to rank different transportation modes based on multiple criteria such as cost, time, safety, and comfort.
    """)
    
    # Show example results
    st.subheader("Example Results")
    
    # Display example utility degrees chart
    st.image("utility_degrees.png", caption="Example: Utility Degrees of Transportation Modes")
    
    # Display example criteria weights chart
    st.image("criteria_weights.png", caption="Example: Criteria Weights")

def show_upload_page():
    """Display the upload page"""
    st.header("Upload Your Data")
    
    st.markdown("""
    Upload an Excel file containing your decision matrix. The file should have the following structure:
    
    - Each row represents an alternative
    - Each column represents a criterion
    - The first row should contain the criterion names
    - The first column should contain the alternative names
    - The cells should contain linguistic ratings (Poor, Fair, Good, Very Good, Excellent)
    """)
    
    # File uploader
    uploaded_file = st.file_uploader("Choose an Excel file", type=["xlsx", "xls"])
    
    if uploaded_file is not None:
        try:
            # Read the Excel file
            df = pd.read_excel(uploaded_file)
            
            # Display the data
            st.subheader("Uploaded Data")
            st.dataframe(df)
            
            # Get the alternatives and criteria
            # Fix: Use column headers for criteria names instead of first data row
            alternatives = df.iloc[:, 0].tolist()[1:]  # Skip the header row
            criteria = df.columns.tolist()[1:]  # Get column names, skip first column (alternatives)
            
            # Create a form for specifying benefit and cost criteria
            with st.form("criteria_form"):
                st.subheader("Specify Benefit and Cost Criteria")
                
                # Create checkboxes for each criterion
                benefit_criteria = []
                for i, criterion in enumerate(criteria):
                    if st.checkbox(f"{criterion} is a benefit criterion", key=f"benefit_{i}"):
                        benefit_criteria.append(criterion)
                
                # Create benefit and cost indices
                benefit_indices = [i for i, criterion in enumerate(criteria) if criterion in benefit_criteria]
                cost_indices = [i for i, criterion in enumerate(criteria) if criterion not in benefit_criteria]
                
                # Submit button
                submitted = st.form_submit_button("Calculate Rankings")
                
                if submitted:
                    # Create the decision matrix
                    decision_matrix = []
                    for i in range(1, len(df)):
                        row = []
                        for j in range(1, len(df.columns)):
                            linguistic_rating = df.iloc[i, j]
                            ivpf_rating = LINGUISTIC_TO_IVPF[linguistic_rating]
                            row.append(ivpf_rating)
                        decision_matrix.append(row)
                    
                    # Calculate criteria weights
                    weights = entropy_based_weights(decision_matrix)
                    
                    # Apply the IVPF-WISP method
                    utility_degrees, rankings = ivpf_wisp(decision_matrix, weights, benefit_indices, cost_indices)
                    
                    # Display the results
                    display_results(utility_degrees, rankings, alternatives, criteria, weights, benefit_indices, cost_indices)
        
        except Exception as e:
            st.error(f"Error: {e}")
            st.error("Please make sure your Excel file has the correct format.")

def show_manual_input_page():
    """Display the manual input page"""

    col1, col2, col3 = st.columns([1, 4, 1]) 
    with col2: 
        st.image("pic.jpg", width=500)

    st.header("Manual Input")
    
    st.markdown("""
    Enter your alternatives, criteria, and ratings manually.
    """)
    
    # Get the number of alternatives and criteria
    num_alternatives = st.number_input("Number of Alternatives", min_value=2, max_value=10, value=3)
    num_criteria = st.number_input("Number of Criteria", min_value=2, max_value=10, value=3)
    
    # Create a form for entering the data
    with st.form("manual_input_form"):
        # Enter alternative names
        st.subheader("Alternative Names")
        alternatives = []
        for i in range(num_alternatives):
            alternative = st.text_input(f"Alternative {i+1}", value=f"Alternative {i+1}")
            alternatives.append(alternative)
        
        # Enter criterion names and types
        st.subheader("Criterion Names and Types")
        criteria = []
        benefit_indices = []
        
        for i in range(num_criteria):
            col1, col2 = st.columns(2)
            with col1:
                criterion = st.text_input(f"Criterion {i+1}", value=f"Criterion {i+1}")
                criteria.append(criterion)
            with col2:
                is_benefit = st.selectbox(f"Type of Criterion {i+1}", ["Benefit", "Cost"], key=f"type_{i}")
                if is_benefit == "Benefit":
                    benefit_indices.append(i)
        
        # Create cost indices
        cost_indices = [i for i in range(num_criteria) if i not in benefit_indices]
        
        # Enter criteria weights
        st.subheader("Criteria Weights")
        st.markdown("Enter the importance weight for each criterion (values between 0 and 1):")
        
        criteria_weights = []
        weight_cols = st.columns(min(num_criteria, 3))  # Max 3 columns for better layout
        
        for i in range(num_criteria):
            col_index = i % 3
            with weight_cols[col_index]:
                weight = st.number_input(
                    f"Weight for {criteria[i]}",
                    min_value=0.0,
                    max_value=1.0,
                    value=1.0/num_criteria,  # Default to equal weights
                    step=0.01,
                    format="%.3f",
                    key=f"weight_{i}",
                    help=f"Importance weight for {criteria[i]} (higher values = more important)"
                )
                criteria_weights.append(weight)
        
        # Show weight normalization info
        total_weight = sum(criteria_weights)
        if total_weight > 0:
            normalized_weights = [w/total_weight for w in criteria_weights]
            st.info(f"Total weight: {total_weight:.3f} → Weights will be normalized to sum to 1.0")
            
            # Show normalized weights
            st.write("**Normalized weights:**")
            weight_display_cols = st.columns(min(num_criteria, 3))
            for i, norm_weight in enumerate(normalized_weights):
                col_index = i % 3
                with weight_display_cols[col_index]:
                    st.metric(f"{criteria[i]}", f"{norm_weight:.3f}")
        else:
            st.error("Total weight cannot be zero. Please enter positive values.")
        
        # Enter ratings
        st.subheader("Ratings")
        
        # Create a grid for entering ratings with better spacing
        ratings = []
        for i in range(num_alternatives):
            row = []
            st.write(f"**{alternatives[i]}**")
            
            # Use columns with appropriate spacing
            if num_criteria <= 3:
                cols = st.columns(num_criteria)
            else:
                # For more criteria, use 3 columns but make them wider
                cols = st.columns(3)
            
            for j in range(num_criteria):
                if num_criteria <= 3:
                    col = cols[j]
                else:
                    # For more criteria, we'll need to handle wrapping
                    col = cols[j % 3]
                
                with col:
                    # Use a wider container for the selectbox
                    with st.container():
                        rating = st.selectbox(
                            f"{criteria[j]}",
                            ["Poor", "Fair", "Good", "Very Good", "Excellent"],
                            key=f"rating_{i}_{j}",
                            index=2  # Default to "Good"
                        )
                        row.append(rating)
            ratings.append(row)
        
        # Weight method selection
        st.subheader("Weight Method")
        weight_method = st.radio(
            "Choose how to calculate final weights:",
            ["Use Manual Weights", "Use Entropy-Based Weights", "Combine Manual + Entropy Weights"],
            help="Manual: Use your specified weights, Entropy: Calculate automatically, Combine: Average of both methods"
        )
        
        # Submit button
        submitted = st.form_submit_button("Calculate Rankings")
        
        if submitted:
            if total_weight <= 0:
                st.error("Cannot calculate rankings with zero total weight. Please enter positive weight values.")
                return
                
            # Convert linguistic ratings to IVPF numbers
            decision_matrix = create_ivpf_decision_matrix(ratings)
            
            # Calculate final weights based on selected method
            if weight_method == "Use Manual Weights":
                # Use normalized manual weights
                weights = [w/total_weight for w in criteria_weights]
                st.success("Using your manually specified weights")
                
            elif weight_method == "Use Entropy-Based Weights":
                # Calculate entropy-based weights
                weights = entropy_based_weights(decision_matrix)
                st.success("Using automatically calculated entropy-based weights")
                
            else:  # Combine Manual + Entropy Weights
                # Calculate entropy-based weights
                entropy_weights = entropy_based_weights(decision_matrix)
                manual_weights = [w/total_weight for w in criteria_weights]
                
                # Combine weights (50% manual, 50% entropy)
                weights = [(m + e) / 2 for m, e in zip(manual_weights, entropy_weights)]
                st.success("Using combined manual and entropy-based weights (50% each)")
            
            # Apply the IVPF-WISP method
            utility_degrees, rankings = ivpf_wisp(decision_matrix, weights, benefit_indices, cost_indices)
            
            # Display the results
            display_results(utility_degrees, rankings, alternatives, criteria, weights, benefit_indices, cost_indices)

def show_about_page():
    """Display the about page"""
    st.header("About the IVPF-WISP Method")
    
    st.markdown("""
    ### Interval-Valued Pythagorean Fuzzy WISP Method
    
    The IVPF-WISP method is a multi-criteria decision-making approach that uses interval-valued Pythagorean fuzzy numbers to represent uncertainty in decision-making. It combines both weighted sum and weighted product approaches to provide a comprehensive ranking of alternatives.
    
    ### Key Components:
    
    1. **Interval-Valued Pythagorean Fuzzy Numbers (IVPFN)**: An extension of fuzzy sets that allows for more flexibility in representing uncertainty.
    
    2. **Generalized Dombi Operators**: Used for aggregating IVPF numbers.
    
    3. **Entropy-Based Weighting**: A method for calculating objective weights for criteria based on the entropy of the decision matrix.
    
    4. **WISP Method**: A combination of Weighted Sum and Weighted Product approaches.
    
    ### Implementation:
    
    This application implements the IVPF-WISP method as described in the article "An integrated interval-valued Pythagorean fuzzy WISP approach for industry 4.0 technology assessment and digital transformation".
    
    ### References:
    
    - The original article on the IVPF-WISP method
    - Python implementation of the method
    - Streamlit web application
    """)

def create_ivpf_decision_matrix(ratings):
    """Convert linguistic ratings to IVPF decision matrix"""
    decision_matrix = []
    for row in ratings:
        ivpf_row = []
        for rating in row:
            ivpf_rating = LINGUISTIC_TO_IVPF[rating]
            ivpf_row.append(ivpf_rating)
        decision_matrix.append(ivpf_row)
    return decision_matrix

def display_results(utility_degrees, rankings, alternatives, criteria, weights, benefit_indices, cost_indices):
    """Display the results of the IVPF-WISP method"""
    st.header("Results")
    
    # Create a DataFrame for the results
    results_df = pd.DataFrame({
        'Alternative': [alternatives[i] for i in range(len(alternatives))],
        'Utility Degree': utility_degrees,
        'Rank': [list(rankings).index(i) + 1 for i in range(len(alternatives))]
    })
    
    # Sort by rank
    results_df = results_df.sort_values('Rank')
    
    # Display the results
    st.subheader("Rankings")
    st.dataframe(results_df)
    
    # Display criteria weights
    st.subheader("Criteria Weights")
    weights_df = pd.DataFrame({
        'Criterion': criteria,
        'Weight': weights,
        'Type': ['Benefit' if i in benefit_indices else 'Cost' for i in range(len(criteria))]
    })
    st.dataframe(weights_df)
    
    # Create a bar chart of utility degrees
    st.subheader("Utility Degrees")
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    ax1.bar(results_df['Alternative'], results_df['Utility Degree'])
    ax1.set_xlabel('Alternative')
    ax1.set_ylabel('Utility Degree')
    ax1.set_title('Utility Degrees of Alternatives')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    st.pyplot(fig1)
    
    # Create a bar chart of criteria weights
    st.subheader("Criteria Weights")
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    ax2.bar(criteria, weights)
    ax2.set_xlabel('Criterion')
    ax2.set_ylabel('Weight')
    ax2.set_title('Criteria Weights')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    st.pyplot(fig2)
    
    # Create a download link for the results
    csv = results_df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="ivpf_wisp_results.csv">Download Results as CSV</a>'
    st.markdown(href, unsafe_allow_html=True)

# Run the main function
if __name__ == "__main__":
    main()