# Chapter 7 — Practice Exercises

Try each problem before opening the suggested approach.

1. **Model I/O:** Explain how quantization trades numerical precision for lower model memory. Run the 8-bit and 4-bit demo and compare the measured reconstruction error.
2. **Prompt template:** Create a template with `system_message`, `user_question`, and `output_format`. What should happen if one variable is missing?
3. **Single chain:** Connect the template to a real or mock model callable. Keep model I/O separate from prompt construction.
4. **Sequential chain:** Build `product features -> product name/slogan -> sales pitch`. Verify that each stage receives the previous stage's output.
5. **Conversation buffer:** Tell the assistant a preference, then ask about it. Show how the transcript is appended to a later prompt.
6. **Window memory:** Set `k=2`. Add four turns and identify which facts are no longer present.
7. **Summary memory:** Replace the deterministic teaching summarizer with a real LLM summarization callable. Compare token count and information retention.
8. **Tool design:** Add a safe local unit-conversion tool. Give it a name, description, input validation, and tests.
9. **ReAct trace:** For a calculation question, label Thought, Action, Observation, and Final. Explain why tool output must be checked.
10. **System design:** Combine prompt, memory, and tools. Add maximum tool steps, timeouts, validation, and a human approval point for tools with external side effects.

## Suggested answer outline

- Quantization: measure actual error; do not claim the simple uniform quantizer equals GGUF's quantization implementation.
- PromptTemplate: explicitly validate required variables before model invocation.
- Chains: make intermediate state explicit and log each step.
- Memory: buffer preserves full history; window retains a bounded recent subset; summary compresses history but can omit details.
- ReAct: an agent has tools and a policy/planner that chooses among them. A deterministic Python router is only an orchestration demo, not an LLM agent.
