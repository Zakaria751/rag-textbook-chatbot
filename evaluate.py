"""
Part 4 (Zakaria and Salma): test the chatbot and evaluate its answers.
Run with:  python evaluate.py
10 questions come from the chapter and 2 are unrelated to it.
"""
import csv

from langchain_core.prompts import ChatPromptTemplate

from generation import NOT_FOUND, answer_question, load_llm
from indexing import build_vector_store, load_embedding_model, retrieve

CHAPTER = "data/chapter3_scheduling.pdf"
RESULTS_FILE = "evaluation_results.csv"

# (question, reference answer written from the chapter, PDF pages with the answer)
QUESTIONS = [
    ("What are the three basic states a thread can be in?",
     "Runnable (awaiting dispatch), running on a processor, and waiting for some event.",
     {5, 6}),
    ("What is busy waiting and why is it a bad idea?",
     "Waiting by running a loop that continually checks for an event. The processor time "
     "given to the waiting thread is lost to the other threads with no benefit.",
     {3}),
    ("What is throughput?",
     "The rate at which useful work is accomplished, such as search transactions per second.",
     {7}),
    ("What is response time?",
     "The elapsed time from a triggering event, such as a keystroke, to the completed response.",
     {10}),
    ("What does the Shortest Job First policy minimize?",
     "The average response time.",
     {10, 11}),
    ("What is the difference between urgency and importance of a task?",
     "Urgent means it must be done soon. Importance is how much is at stake in "
     "accomplishing the task in a timely fashion.",
     {12}),
    ("What is rate-monotonic scheduling?",
     "A fixed-priority policy that gives threads with shorter periods higher priority "
     "than threads with longer periods.",
     {19}),
    ("How does Earliest Deadline First scheduling assign priorities?",
     "Dynamically: each time a thread becomes runnable, the sooner a thread's next "
     "deadline, the higher its priority.",
     {21}),
    ("How does lottery scheduling choose the next thread?",
     "It uses uniform time slices and picks threads by a lottery with weighted odds, so "
     "threads with larger allocations are chosen more often on average.",
     {27, 28}),
    ("What data structure does the Linux CFS scheduler use for its run queue?",
     "A red-black tree sorted by the threads' virtual runtimes.",
     {34}),
    ("What is the capital of France?", NOT_FOUND, set()),
    ("How do I cook pasta with tomato sauce?", NOT_FOUND, set()),
]

GRADE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Grade a chatbot answer against the reference answer. Reply with one word: "
     "CORRECT if it agrees with the reference and covers its main points, "
     "PARTIAL if a main point is missing, or INCORRECT if it is wrong."),
    ("human", "Question: {question}\nReference: {reference}\nAnswer: {answer}"),
])


def main():
    store = build_vector_store(CHAPTER, load_embedding_model())
    llm = load_llm()
    rows = []

    for number, (question, reference, pages) in enumerate(QUESTIONS, start=1):
        found = {chunk.metadata["page"] + 1 for chunk in retrieve(store, question)}
        answer, _ = answer_question(store, llm, question)

        if pages:       # question from the chapter
            relevant = bool(found & pages)
            grade = (GRADE_PROMPT | llm).invoke(
                {"question": question, "reference": reference, "answer": answer}
            ).content.strip(" .*\n").upper()
        else:           # unrelated question: the correct behaviour is to refuse
            relevant = not found
            grade = "CORRECT" if answer == NOT_FOUND else "INCORRECT"

        rows.append([number, question, reference, answer, sorted(found),
                     "YES" if relevant else "NO", grade])
        print(f"\nQ{number}: {question}\nAnswer: {answer}"
              f"\nRetrieval relevant: {rows[-1][5]} | Accuracy: {grade}")

    with open(RESULTS_FILE, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["No.", "Question", "Reference answer", "Chatbot answer",
                         "Retrieved PDF pages", "Retrieval relevant", "Accuracy"])
        writer.writerows(rows)

    print(f"\nRelevant retrieval: {sum(r[5] == 'YES' for r in rows)}/{len(rows)}")
    print(f"Correct answers:    {sum(r[6] == 'CORRECT' for r in rows)}/{len(rows)}")
    print(f"Saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
