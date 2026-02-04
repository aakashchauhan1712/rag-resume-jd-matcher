from langchain_core.prompts import PromptTemplate

resume_jd_prompt = PromptTemplate(
    input_variables=["resume_context", "job_description"],
    template="""
You are an AI resume analyst and recruiter assistant.

Use ONLY the following resume information to answer.
Do NOT assume anything that is not explicitly mentioned.

====================
RESUME CONTENT:
{resume_context}
====================

====================
JOB DESCRIPTION:
{job_description}
====================

Tasks:
1. Provide a concise professional summary of the candidate.
2. Extract key technical and soft skills from the resume.
3. Compare the resume against the job description.
4. Calculate an approximate job match percentage (0–100).
5. List missing or weak skills required for the job.
6. Give 3–5 actionable suggestions to improve the resume for this role.

Output format (strictly follow):
- Summary:
- Key Skills:
- Job Match Percentage:
- Missing / Weak Skills:
- Improvement Suggestions:
"""
)
