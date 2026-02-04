from prompt import resume_jd_prompt
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()

model = ChatGoogleGenerativeAI(
    model= 'gemini-2.5-flash'
)

chain = resume_jd_prompt | model | StrOutputParser()


# import retriever
from RAG_pipeline import retriever

# take JD input (temporary CLI input)
job_description = input("Enter Job Description: ")

# retrieve relevant resume chunks
retrieved_docs = retriever.invoke(job_description)

# combine retrieved chunks into context
resume_context = "\n\n".join(doc.page_content for doc in retrieved_docs)

# invoke RAG chain
result = chain.invoke({
    "resume_context": resume_context,
    "job_description": job_description
})

print(result)
