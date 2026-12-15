# Chapter 7 scope — Advanced Text Generation Techniques and Tools

This package follows the chapter's four pillars from the book:

1. **Model I/O** — loading a quantized GGUF model (the book demonstrates Phi-3 with LangChain / llama.cpp).
2. **Chains** — a prompt template connected to an LLM, then sequential prompt chains that pass intermediate outputs forward.
3. **Memory** — Conversation Buffer, Windowed Conversation Buffer, and Conversation Summary.
4. **Agents** — tools plus an agent type; ReAct in LangChain demonstrates Thought / Action / Observation and tool use (search and calculator in the book).

The dependency-free labs in this package implement the orchestration concepts for offline study. The `MockLLM` and deterministic ReAct planner are test doubles, not language models and not autonomous LLM agents. The optional GGUF script loads a real model if the user supplies a compatible `.gguf` file and installs `llama-cpp-python`.

## Source fidelity notes

- Chapter 7's running model example uses a quantized GGUF variant of Phi-3.
- The book uses LangChain abstractions such as prompt templates, `LLMChain`, conversation memory classes, and a ReAct agent. Those are version-sensitive APIs; the core educational implementation here avoids pinning the entire package to an old LangChain release.
- Retrieval is explicitly left for the next chapter; this package does not include RAG or a vector database.
