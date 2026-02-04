import streamlit as st
import tempfile
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser

from prompt import resume_jd_prompt
from RAG_pipeline import build_retriever


load_dotenv()

st.set_page_config(page_title="Resume JD Analyzer", layout="centered")

st.title("📄 Resume Analyzer using RAG")

# Resume upload
uploaded_resume = st.file_uploader(
    "Upload Resume (PDF only)",
    type=["pdf"]
)

# JD input
job_description = st.text_area(
    "Enter Job Description",
    height=200
)

if st.button("Analyze Resume"):
    if not uploaded_resume:
        st.warning("Please upload a resume PDF")
    elif not job_description.strip():
        st.warning("Please enter a Job Description")
    else:
        with st.spinner("Analyzing resume..."):
            # Save uploaded PDF temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_resume.read())
                resume_path = tmp_file.name

            # ⚠️ IMPORTANT:
            # Your RAG_pipeline.py should load resume based on this path
            # (we'll refactor that next if needed)

            # LLM
            model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
            chain = resume_jd_prompt | model | StrOutputParser()

            # Retrieve relevant resume chunks'
            retriever = build_retriever(resume_path)
            retrieved_docs =retriever.invoke(job_description)
            resume_context = "\n\n".join(doc.page_content for doc in retrieved_docs)

            # Invoke chain
            result = chain.invoke({
                "resume_context": resume_context,
                "job_description": job_description
            })

        st.success("Analysis Complete ✅")
        st.markdown("### 📊 Analysis Result")
        st.write(result)
