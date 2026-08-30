"""Stage 5: place retrieved context in a prompt and ask Ollama."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from ..core.config import AppConfig

FALLBACK_ANSWER = "I don't know based on the store documents."
PROMPT = ChatPromptTemplate.from_messages([("system", "You are an assistant for the fictional Roa Warp Inventory store. "
                                                      "Answer using only the supplied context. Do not use outside knowledge. "
                                                      f"If the context does not contain the answer, reply exactly: {FALLBACK_ANSWER}\n\n"
                                                      "Keep the answer concise and mention relevant IDs.\n\nContext:\n{context}"),
                                           ("human", "{question}"), ])


def generate_answer(question: str, context: str, config: AppConfig) -> str:
    model = ChatOllama(model=config.chat_model, base_url=config.ollama_base_url, temperature=0)
    return (PROMPT | model | StrOutputParser()).invoke({"question": question, "context": context}).strip()
