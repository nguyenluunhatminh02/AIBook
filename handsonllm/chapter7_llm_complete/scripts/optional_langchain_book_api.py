"""Reference-only snippet showing the LangChain style used in the book.

This file is intentionally not part of the offline runner. LangChain's APIs
are version-sensitive; see docs/LANGCHAIN_COMPATIBILITY.md before running.
"""
# Typical book-era imports (may need a matching legacy LangChain release):
# from langchain import PromptTemplate, LLMChain
# from langchain.memory import (ConversationBufferMemory,
#     ConversationBufferWindowMemory, ConversationSummaryMemory)
# from langchain_community.llms import LlamaCpp
# from langchain.agents import AgentExecutor, create_react_agent
# from langchain.tools import Tool
#
# Example prompt template:
# prompt = PromptTemplate(
#     template="<s><|user|>{input_prompt}<|end|><|assistant|>",
#     input_variables=["input_prompt"],
# )
# chain = LLMChain(prompt=prompt, llm=llm)
#
# Use only tools you explicitly allow. Do not automatically expose shell,
# arbitrary Python, filesystem write, network mutation, or account tools.
print("Reference snippet only. See LANGCHAIN_COMPATIBILITY.md.")
