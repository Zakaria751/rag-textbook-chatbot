"""
Part 2 (Salma): from the retrieved chunks to a grounded answer.
question + history -> standalone question -> retrieval -> prompt -> LLM -> answer
"""
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from indexing import retrieve

load_dotenv()  # reads GROQ_API_KEY from the .env file

LLM_MODEL = "openai/gpt-oss-120b"
NOT_FOUND = "Sorry, this question is not covered in the uploaded chapter."

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a study assistant. Answer the question using ONLY the numbered "
     "passages from the textbook chapter below. Do not use outside knowledge. "
     "Keep the answer clear and short, and cite the passages you used like [1] or [2]. "
     "If the passages do not contain the answer, reply with exactly this sentence "
     "and nothing else: {not_found}\n\nPassages:\n{context}"),
    ("human", "{question}"),
])

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the student's last question so that it can be understood without the "
     "conversation. If it is already clear on its own, return it unchanged. "
     "Return only the question.\n\nConversation:\n{history}"),
    ("human", "{question}"),
])


def load_llm():
    """Connect to the language model through the Groq API."""
    return ChatGroq(
        model=LLM_MODEL, temperature=0, reasoning_effort="low", max_retries=5
    )


def make_standalone(llm, question, history):
    """Turn a follow-up such as 'why is it better?' into a complete question."""
    if not history:
        return question
    text = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
    reply = (REWRITE_PROMPT | llm).invoke({"history": text, "question": question})
    return reply.content.strip()


def answer_question(store, llm, question, history=()):
    """Run the RAG steps and return (answer, references)."""
    question = make_standalone(llm, question, history)
    chunks = retrieve(store, question)
    if not chunks:                      # unrelated question: the LLM is not called
        return NOT_FOUND, []

    context = "\n\n".join(
        f"[{i}] {chunk.page_content}" for i, chunk in enumerate(chunks, start=1)
    )
    reply = (ANSWER_PROMPT | llm).invoke(
        {"context": context, "question": question, "not_found": NOT_FOUND}
    )
    answer = reply.content.strip()
    if NOT_FOUND in answer:             # the LLM did not find the answer in the chunks
        return NOT_FOUND, []

    references = [
        {"number": i, "page": chunk.metadata["page"] + 1, "text": chunk.page_content}
        for i, chunk in enumerate(chunks, start=1)
    ]
    return answer, references
