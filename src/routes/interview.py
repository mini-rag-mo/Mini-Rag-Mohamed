from fastapi import APIRouter, UploadFile, Request, status, Form
from fastapi.responses import JSONResponse
from uuid import UUID
import fitz
import json
import logging
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import PGVector
from langchain.chains import RetrievalQA
from langchain_community.embeddings import CohereEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from helpers.config import get_settings
from pydantic import BaseModel
from typing import List
import os
from openai import OpenAI

import os
from openai import OpenAI

from fastapi.responses import Response
from helpers.voice import transcribe_audio, text_to_speech


def call_llm(prompt: str, settings) -> str:
    """Try Gemini first, fall back to OpenAI on any failure."""
    
    # Try Gemini
    if getattr(settings, 'GEMINI_API_KEY', None):
        try:
            import google.generativeai as genai
            genai.configure(api_key=settings.GEMINI_API_KEY)
            model = genai.GenerativeModel(settings.GENERATION_MODEL_ID)
            response = model.generate_content(prompt)
            if response and hasattr(response, 'text') and response.text:
                print("✅ Used Gemini")
                return response.text
            else:
                print("⚠️ Gemini returned empty response, falling back to OpenAI...")
        except Exception as e:
            print(f"⚠️ Gemini failed ({e}), falling back to OpenAI...")
    
    # Fallback to OpenAI/OpenRouter
    client = OpenAI(
        api_key=settings.OPENAI_API_KEY,
        base_url=settings.OPENAI_API_URL,
    )
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b:free",  # Hardcoded fallback model ID
        messages=[{"role": "user", "content": prompt}],
        max_tokens=settings.GENERATION_DAFAULT_MAX_TOKENS,
    )
    print("✅ Used OpenAI fallback")
    result = response.choices[0].message.content
    if not result:
        raise ValueError("OpenAI fallback returned empty content")
    return result

logger = logging.getLogger('uvicorn.error')

interview_router = APIRouter(
    prefix="/api/v1/interview",
    tags=["api_v1", "interview"],
)

@interview_router.post("/start/{project_id}")
async def start_interview(request: Request, project_id: UUID, file: UploadFile,
                          job_title: str = Form(...), job_description: str = Form(...)):
    
    # File type check
    if not file.filename.endswith(".pdf"):
        return JSONResponse(
            status_code=400,
            content={"signal": "invalid_file", "error": "Only PDF files are supported"}
        )

    # File size check (e.g. 10MB limit)
    pdf_bytes = await file.read()
    if len(pdf_bytes) > 10 * 1024 * 1024:
        return JSONResponse(
            status_code=400,
            content={"signal": "file_too_large", "error": "File size must be under 10MB"}
        )

    # Empty file check
    if len(pdf_bytes) == 0:
        return JSONResponse(
            status_code=400,
            content={"signal": "empty_file", "error": "File is empty"}
        )

    try:
        logger.info(f"🚀 Start interview hit for project_id: {project_id}")  # ADD
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        text = ""
        for page in doc:
            text += page.get_text()

        logger.info(f"📄 CV extracted, length: {len(text)} chars")  # ADD

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.create_documents([text])

        logger.info(f"✂️ CV chunked into {len(chunks)} chunks")  # ADD


        settings = get_settings()

        embeddings = CohereEmbeddings(
            cohere_api_key=settings.COHERE_API_KEY,
            model="embed-multilingual-v3.0"
        )

        collection_name = str(project_id).replace("-", "_")

        vectorstore = PGVector.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=collection_name,
            connection_string=settings.POSTGRES_URL,
            pre_delete_collection=True,
        )

        llm = ChatGoogleGenerativeAI(
            model=settings.GENERATION_MODEL_ID,
            google_api_key=settings.GEMINI_API_KEY,
            convert_system_message_to_human=True,
        )

        retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
        docs = retriever.get_relevant_documents(f"{job_title} {job_description}")
        cv_context = "\n".join([doc.page_content for doc in docs])

        # Step 5: Smart Conditional Prompt
        prompt_text = (
            f"Job Title: {job_title}\n"
            f"Job Description: {job_description}\n\n"
            f"Candidate CV Context:\n{cv_context}\n\n"
            "INSTRUCTIONS:\n"
            "1. Assess whether the candidate's CV is relevant to the Job Description.\n"
            "2. IF RELEVANT: Generate 5 technical interview questions that combine the candidate's specific experience and skills with the job requirements.\n"
            "3. IF UNRELATED OR CV IS EMPTY: Ignore the CV entirely. Generate 5 fundamental technical questions based solely on the Job Description to assess baseline knowledge for this role.\n"
            "4. Never mix both approaches — choose one based on your assessment.\n\n"
            "OUTPUT FORMAT:\n"
            "Return ONLY a valid JSON array of 5 objects. No markdown, no extra text.\n"
            "Each object must have exactly:\n"
            "- 'QuestionText': The interview question.\n"
            "- 'ExpectedKeyPoints': Comma-separated key points the answer should cover.\n"
            "Example: [{\"QuestionText\": \"Q1?\", \"ExpectedKeyPoints\": \"point1, point2, point3\"}, ...]"
        )

        if not text.strip():
            return JSONResponse(
                status_code=400,
                content={"signal": "empty_content", "error": "Could not extract text from PDF"}
            )

        result = call_llm(prompt_text, settings)
        logger.info(f"✅ LLM response received for start, project_id: {project_id}")  # ADD

        clean_result = result.strip()
        if clean_result.startswith("```"):
            clean_result = clean_result.split("```")[1]
            if clean_result.startswith("json"):
                clean_result = clean_result[4:]
        clean_result = clean_result.strip()
        questions = json.loads(clean_result)

        return JSONResponse(content={
            "signal": "interview_started",
            "project_id": str(project_id),
            "questions": questions,
        })

    except Exception as e:
        logger.error(f"Interview start error: {e}")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"signal": "interview_start_error", "error": str(e)}
        )


class EvaluationRequest(BaseModel):
    questions: List[str]
    answers: List[str]


@interview_router.post("/evaluate/{project_id}")
async def evaluate_interview(request: Request, project_id: UUID, eval_request: EvaluationRequest):
    try:
        logger.info(f"🎯 Evaluate endpoint hit for project_id: {project_id}")  # ADD

        settings = get_settings()

        embeddings = CohereEmbeddings(
            cohere_api_key=settings.COHERE_API_KEY,
            model="embed-multilingual-v3.0"
        )

        collection_name = str(project_id).replace("-", "_")

        vectorstore = PGVector(
            embedding_function=embeddings,
            collection_name=collection_name,
            connection_string=settings.POSTGRES_URL,
        )

        qa_pairs = "\n".join([
            f"Q{i+1}: {q}\nA{i+1}: {a}"
            for i, (q, a) in enumerate(zip(eval_request.questions, eval_request.answers))
        ])

        retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
        cv_docs = retriever.get_relevant_documents(qa_pairs)
        cv_context = "\n".join([doc.page_content for doc in cv_docs])

        llm = ChatGoogleGenerativeAI(
            model=settings.GENERATION_MODEL_ID,
            google_api_key=settings.GEMINI_API_KEY,
            convert_system_message_to_human=True,
        )

        prompt = f"""You are an expert interviewer. Evaluate the candidate based on their CV and interview answers.

CV Context:
{cv_context}

STRICT SCORING RULES:
- If an answer is missing, empty, or "...", the score MUST be 0.
- If an answer is irrelevant to the question, score must be 1 or 2 maximum.
- Never give above 3/10 for incomplete or vague answers.
- Only give 7-10 for answers that are detailed, accurate, and match the CV context.

Interview Questions and Answers:
{qa_pairs}

Return ONLY a JSON object with this exact structure, no extra text:
{{
    "final_score": <number 0-100>,
    "overall_summary": "<brief summary of candidate>",
    "per_question_feedback": [
        {{"question": "Q1", "feedback": "feedback text", "score": <0-10>}},
        {{"question": "Q2", "feedback": "feedback text", "score": <0-10>}},
        {{"question": "Q3", "feedback": "feedback text", "score": <0-10>}},
        {{"question": "Q4", "feedback": "feedback text", "score": <0-10>}},
        {{"question": "Q5", "feedback": "feedback text", "score": <0-10>}}
    ]
}}"""

        response = call_llm(prompt, settings)
        logger.info(f"✅ LLM response received for evaluate, project_id: {project_id}")  # ADD
        clean_response = response.strip()
        if clean_response.startswith("```"):
            clean_response = clean_response.split("```")[1]
            if clean_response.startswith("json"):
                clean_response = clean_response[4:]
        clean_response = clean_response.strip()
        result = json.loads(clean_response)

        return JSONResponse(content={
            "signal": "evaluation_success",
            "project_id": str(project_id),
            "evaluation": result
        })

    except Exception as e:
        logger.error(f"Interview evaluation error: {e}")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"signal": "evaluation_error", "error": str(e)}
        )
    
@interview_router.post("/transcribe/{project_id}")
async def transcribe_answer(project_id: UUID, file: UploadFile):
    settings = get_settings()
    audio_bytes = await file.read()
    text = await transcribe_audio(audio_bytes, settings.GROQ_API_KEY)
    return {"text": text}

@interview_router.post("/speak/{project_id}")
async def speak_question(project_id: UUID, payload: dict):
    text = payload.get("text", "")
    if not text.strip():
        return JSONResponse(status_code=400, content={"error": "text field is required"})
    
    audio_bytes = await text_to_speech(text)
    
    return Response(
        content=audio_bytes,
        media_type="audio/mpeg",
        headers={
            "Content-Disposition": "inline; filename=question.mp3",
            "Content-Length": str(len(audio_bytes)),
        }
    )