from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser

from .prompts import REFORMULATOR_PROMPT, SYSTEM_PROMPT

class ChainBuilder:

    def __init__(self, llm, vectorstore, retriever):
        self.llm = llm
        self.vectorstore = vectorstore
        self.retriever = retriever
        self._system_prompt: str = SYSTEM_PROMPT
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", self._system_prompt + "\n\nContext:\n{context}"),
            MessagesPlaceholder("chat_history"),
            ("human", "{question}")
        ])


    def respond(self, question: str, history):
        """Reformulate the question, retrieve context, and stream the LLM answer.

        Args:
            question: The user's latest message.
            history: Previous chat turns as a list of role/content dicts.

        Yields:
            Tuple of (token, sources) where sources is non-empty only on the final yield.
        """
        reformulated_question = question
        if history: #reformulate question only when there is history
            reformulated_question = self._reformulate_question(question, history)

        rag_context = self.retriever.retrieve(reformulated_question)

        response = (self.prompt_template | self.llm | StrOutputParser()).stream({
            "context": rag_context,
            "chat_history": history,
            "question": question,
        })
        for token in response:
            yield token, ""

        yield "", rag_context

    def _reformulate_question(self, question: str, history: list[BaseMessage]) -> str:
        """Rewrite the question as a standalone query using chat history for context."""
        reformulate_ctx = ChatPromptTemplate.from_messages([
            ("system", REFORMULATOR_PROMPT),
            MessagesPlaceholder("chat_history"),
            ("human", "{question}")
        ])


        return (reformulate_ctx | self.llm | StrOutputParser()).invoke(
            {
                "question": question,
                "chat_history": history
            }
        )

