import streamlit as st
import pandas as pd
import numpy as np
from google import genai
from sklearn.linear_model import LinearRegression


st.set_page_config(page_title="InsightFlow AI", layout="wide")

# Sidebar 
with st.sidebar:
    st.title("⚙️ 2026 Settings")
    api_key = st.text_input("Enter Gemini API Key", type="password")
    st.info("Using modern google-genai SDK")

st.title("📊 InsightFlow: AI Data Consultant")


uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Data Preview")
        st.dataframe(df.head(10))
        
    with col2:
        st.subheader("🤖 AI Analysis")
        user_question = st.text_input("Ask a question about your data:")
        
        if user_question:
            if not api_key:
                st.warning("Please enter your API Key in the sidebar!")
            else:
                try:
                    
                    client = genai.Client(api_key=api_key)
                    
                    
                    context = df.head(50).to_string()
                    full_prompt = f"Dataset Preview:\n{context}\n\nQuestion: {user_question}"
                    
                    with st.spinner("AI is analyzing..."):
                        
                        response = client.models.generate_content(
                            model='gemini-2.0-flash', 
                            contents=full_prompt
                        )
                        st.success("Analysis Complete!")
                        st.write(response.text)
                except Exception as e:
                    st.error(f"SDK Error: {e}")

    # Predicition Sectio
    st.divider()
    st.subheader("📈 Predictive Analytics (ML)")
    
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    
    if len(numeric_cols) >= 2:
        c1, c2 = st.columns(2)
        with c1:
            x_var = st.selectbox("Select Feature (X)", numeric_cols)
        with c2:
            y_var = st.selectbox("Select Target (Y)", numeric_cols)
            
        if st.button("Train ML Model"):
            X = df[[x_var]].values.reshape(-1, 1)
            y = df[y_var].values
            
            lr_model = LinearRegression().fit(X, y)
            st.metric("Model Accuracy ($R^2$)", f"{lr_model.score(X, y):.2f}")
            st.success(f"Trained model to predict {y_var} based on {x_var}!")
    else:
        st.warning("Need at least two numeric columns for ML features.")

else:
    st.info("Upload a CSV file to begin.")