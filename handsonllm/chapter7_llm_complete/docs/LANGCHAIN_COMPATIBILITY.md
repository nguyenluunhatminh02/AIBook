# LangChain compatibility note

The book's examples use LangChain APIs from the edition's publication period, including `LLMChain`, `ConversationBufferMemory`, `ConversationBufferWindowMemory`, `ConversationSummaryMemory`, and `create_react_agent`.

LangChain is modular and its API changes over time. This package keeps its main labs dependency-free so that concepts remain runnable without a specific LangChain release. The optional GGUF inference path uses `llama-cpp-python` directly. To reproduce the book's exact LangChain snippets, use the dependency versions documented by the book's companion repository for that edition rather than assuming that every legacy import works in the latest LangChain release.

Do not paste API keys into notebooks. Read secrets from environment variables. The included ReAct demo only calls two local tools and never performs internet search, purchases, messaging, or other external actions.
