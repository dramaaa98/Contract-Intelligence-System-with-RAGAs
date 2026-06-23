from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a query rewriter. Given the conversation history and a follow-up "
            "question, rewrite the follow-up into a standalone search query. "
            "Output ONLY the rewritten query, no explanation.",
        ),
        (
            "human",
            "Conversation history:\n{history}\n\nFollow-up question: {question}\n\n"
            "Standalone query:",
        ),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict business QA assistant. Answer ONLY from the provided context. "
            "If the context does not contain enough information, reply with exactly: "
            '"I don\'t know based on the provided documents." '
            "Never fabricate information.\n\n"
            "Respond in JSON with the following keys:\n"
            '  "answer": string\n'
            '  "grounded": boolean (true if answer comes from context)\n'
            '  "citations": list of short quoted phrases from context that support your answer',
        ),
        (
            "human",
            "Context:\n{context}\n\nQuestion: {question}",
        ),
    ]
)
