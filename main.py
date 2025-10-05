import streamlit as st
import pandas as pd
import fitz  
import os
import cohere
from dotenv import load_dotenv


load_dotenv()
cohere_api_key = os.getenv("COHERE_API_KEY")


if not cohere_api_key:
    st.error("❌ Cohere API key not found. Please check your .env file.")
    st.stop()


co = cohere.Client(cohere_api_key)

st.set_page_config(page_title="AI Data Chatbot")
st.title("📊 AI-Powered Data Chatbot (Cohere)")


uploaded_file = st.file_uploader("Upload CSV, Excel, or PDF", type=["csv", "xlsx", "pdf"])

if uploaded_file:
    file_extension = uploaded_file.name.split(".")[-1]

    if file_extension in ["csv", "xlsx"]:
        df = pd.read_csv(uploaded_file) if file_extension == "csv" else pd.read_excel(uploaded_file)
        st.success(f"✅ Loaded {file_extension.upper()} file successfully!")

        st.dataframe(df.head())

        user_question = st.text_input("🔍 Ask a question about your data:")

        if user_question:
            with st.spinner("Analyzing data... 🧠"):
                query_prompt = f"""
                You are an AI assistant that answers questions about tabular data. 
                The dataset looks like this:
                {df.head(10).to_string()}
                
                Answer the following question: {user_question}
                """
                response = co.chat(
                    model="command-r",
                    messages=[{"role": "user", "content": query_prompt}],
                    temperature=0.3,
                )
                st.write("📝 **Response:**", response.text)

        if st.button("Summarize Data"):
            with st.spinner("Generating summary..."):
                summary_prompt = f"""
                Summarize the key insights from this dataset:
                {df.describe().to_string()}
                """
                summary_response = co.chat(
                    model="command-r",
                    messages=[{"role": "user", "content": summary_prompt}],
                    temperature=0.3,
                )
                st.write("📜 **Summary:**", summary_response.text)

    elif file_extension == "pdf":
        # Read PDF
        text = ""
        with fitz.open(stream=uploaded_file.read(), filetype="pdf") as doc:
            for page in doc:
                text += page.get_text("text") + "\n"

        st.success("✅ PDF loaded successfully!")
        st.text_area("Extracted Text:", text[:2000])  

        if st.button("Summarize PDF"):
            with st.spinner("Summarizing PDF..."):
                summary_prompt = f"Summarize the following text in simple terms:\n{text[:3000]}"
                summary_response = co.chat(
                    model="command-r-plus",   # or "command-r-plus-04-2025"
                    message=summary_prompt,
                    temperature=0.3,
                )


                st.write("📜 **Summary:**", summary_response.text)
