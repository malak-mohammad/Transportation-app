# app_val_test.py

import streamlit as st
import sys
import os

# Add the current directory to the path to import validation_test
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import the validation function
from validation_test import run_validation

def main():
    """
    Main function that displays only the validation test page
    """
    st.set_page_config(
        page_title="IVPF-WISP Validation Test",
        page_icon="🔬",
        layout="centered"
    )

    col1, col2, col3 = st.columns([1, 2, 1]) 
    with col2: 
        st.image("pic2.jpg", width=350)

    st.title("IVPF-WISP Validation Test")
    
    st.markdown("""
    This validation test compares our IVPF-WISP implementation with the results from the research article:
    **"An integrated interval-valued Pythagorean fuzzy WISP approach for industry 4.0 technology assessment and digital transformation"**
    """)
    
    # Add some information about the validation
    with st.expander("About the Validation Test"):
        st.markdown("""
        **What this test does:**
        - Uses the exact data from Table 5 (Aggregated IVPF Decision Matrix) of the article
        - Runs our IVPF-WISP calculations with this data
        - Compares our results with the expected results from Table 11 of the article
        - Reports any discrepancies found
        
         **Some discrepancies are expected due to some implementation differences we faced in the mathematical operators.
        The validation helps identify if our core logic overall is working correctly.**    

        **Note:** Supplementary data is not provided, nor are the article's calculations fully transparent, which posed challenges during the validation phase.
    
        """)
    
    # Button to run validation
    if st.button("Run Validation Test", type="primary"):
        with st.spinner("Running validation test..."):
            try:
                # Run the validation
                validation_report = run_validation()
                
                # Display the results
                st.subheader("Validation Results")
                
                # Check if there are discrepancies
                if "DISCREPANCIES FOUND" in validation_report:
                    st.warning("⚠️ Discrepancies found between the calculations and the article's results.")
                else:
                    st.success("✅ All calculations match the article's results!")
                
                # Display the full report
                st.text_area("Detailed Validation Report", validation_report, height=400)
                
                # Add download button for the report
                st.download_button(
                    label="Download Validation Report",
                    data=validation_report,
                    file_name="ivpf_wisp_validation_report.txt",
                    mime="text/plain"
                )
                
            except Exception as e:
                st.error(f"Error running validation test: {str(e)}")
                st.error("Please ensure all required files (ivpf_wisp.py, validation_test.py) are in the same directory.")

if __name__ == "__main__":
    main()