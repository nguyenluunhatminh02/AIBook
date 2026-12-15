"""Offline core labs for Hands-On Large Language Models, Chapter 7.

These components demonstrate the chapter's abstractions without pretending
that a deterministic mock is a trained LLM. Plug a real model callable into
PromptChain / SequentialChain / memory / agent when available.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from collections import deque
from string import Formatter
from typing import Callable, Any
import ast
import operator as op
import re


class PromptTemplate:
    """Small, dependency-free prompt template with required-variable checks."""
    def __init__(self, template: str):
        self.template = template
        self.input_variables = sorted({name for _, name, _, _ in Formatter().parse(template) if name})

    def format(self, **kwargs: Any) -> str:
        missing = sorted(set(self.input_variables) - set(kwargs))
        if missing:
            raise ValueError(f"Missing prompt variables: {missing}")
        return self.template.format(**kwargs)

    def __call__(self, values: dict[str, Any]) -> str:
        return self.format(**values)


@dataclass
class Message:
    role: str
    content: str


class ConversationBufferMemory:
    """Stores the complete conversation transcript."""
    def __init__(self): self.messages: list[Message] = []
    def add(self, user: str, assistant: str) -> None:
        self.messages.extend([Message('user', user), Message('assistant', assistant)])
    def load(self) -> str:
        return '\n'.join(f"{m.role.title()}: {m.content}" for m in self.messages)
    def clear(self) -> None: self.messages.clear()


class ConversationWindowMemory(ConversationBufferMemory):
    """Stores only the latest k user/assistant turns (k conversations)."""
    def __init__(self, k: int = 2):
        super().__init__()
        if k < 1: raise ValueError('k must be >= 1')
        self.k = k
        self._turns: deque[tuple[Message, Message]] = deque(maxlen=k)
    def add(self, user: str, assistant: str) -> None:
        self._turns.append((Message('user', user), Message('assistant', assistant)))
    def load(self) -> str:
        return '\n'.join(f"{m.role.title()}: {m.content}" for pair in self._turns for m in pair)
    def clear(self) -> None: self._turns.clear()
    @property
    def turn_count(self) -> int: return len(self._turns)


class ExtractiveSummary:
    """Deterministic teaching stub; replace with an LLM summarizer for real use."""
    def __call__(self, previous_summary: str, new_turns: str) -> str:
        text = (previous_summary + ' ' + new_turns).strip()
        facts = []
        patterns = [
            r"\bmy name is ([A-Z][a-z]+)\b",
            r"\bI am (\d{1,3}) years old\b",
            r"\bI work as ([^.!?]+)",
            r"\bI live in ([^.!?]+)",
        ]
        for pat in patterns:
            matches = re.findall(pat, text, flags=re.I)
            if matches: facts.append(matches[-1].strip())
        if not facts:
            # Keep a short extractive tail as a transparent fallback.
            return ' '.join(text.split()[-45:])
        return 'Conversation facts: ' + '; '.join(facts)


class ConversationSummaryMemory:
    """Maintains a compact summary; summarizer is an injectable callable."""
    def __init__(self, summarizer: Callable[[str, str], str] | None = None):
        self.summary = ''
        self.summarizer = summarizer or ExtractiveSummary()
    def add(self, user: str, assistant: str) -> None:
        new_turns = f'User: {user}\nAssistant: {assistant}'
        self.summary = self.summarizer(self.summary, new_turns)
    def load(self) -> str: return self.summary
    def clear(self) -> None: self.summary = ''


class MockLLM:
    """Deterministic mock used only to test orchestration, not language quality."""
    def __call__(self, prompt: str) -> str:
        low = prompt.lower()
        if 'create a short product name' in low:
            return 'Name: LearnFlow\nSlogan: Turn knowledge into momentum.'
        if 'write a one-sentence sales pitch' in low:
            name = re.search(r'Name: (.+)', prompt)
            return f"{name.group(1) if name else 'LearnFlow'} helps teams learn faster with focused AI-powered practice."
        if 'summarize' in low:
            return 'A concise summary of the supplied material.'
        if 'what is my name' in low:
            m = re.search(r'my name is ([A-Za-z]+)', prompt, flags=re.I)
            return m.group(1) if m else 'I do not have that information in the supplied context.'
        return 'MockLLM received the prompt. Replace this callable with a real language model for generated responses.'


class PromptChain:
    def __init__(self, prompt: PromptTemplate, llm: Callable[[str], str]):
        self.prompt, self.llm = prompt, llm
    def invoke(self, values: dict[str, Any]) -> str:
        return self.llm(self.prompt(values))


class SequentialChain:
    """Runs named prompt chains sequentially, forwarding prior outputs."""
    def __init__(self, steps: list[tuple[str, PromptChain]]): self.steps = steps
    def invoke(self, values: dict[str, Any]) -> dict[str, Any]:
        state = dict(values)
        for output_key, chain in self.steps:
            result = chain.invoke(state)
            state[output_key] = result
        return state


# Safe arithmetic tool: no eval(), no attribute access, and no function calls.
_ALLOWED_BINOPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.Pow: op.pow, ast.Mod: op.mod}
_ALLOWED_UNARY = {ast.UAdd: op.pos, ast.USub: op.neg}
def safe_calculate(expression: str) -> float:
    if len(expression) > 120: raise ValueError('Expression too long')
    tree = ast.parse(expression, mode='eval')
    def visit(node):
        if isinstance(node, ast.Expression): return visit(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float): return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 8: raise ValueError('Exponent too large')
            return _ALLOWED_BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY: return _ALLOWED_UNARY[type(node.op)](visit(node.operand))
        raise ValueError('Only numeric literals and basic arithmetic operators are allowed')
    return float(visit(tree))


@dataclass
class Tool:
    name: str
    description: str
    func: Callable[[str], str]
    def run(self, text: str) -> str: return str(self.func(text))


class ReActAgent:
    """Small deterministic ReAct-style loop for tool orchestration exercises.

    It demonstrates Thought -> Action -> Observation -> Final. The planner is
    explicit Python routing, not a generative LLM deciding tools autonomously.
    """
    def __init__(self, tools: list[Tool], max_steps: int = 4):
        self.tools = {t.name: t for t in tools}; self.max_steps = max_steps
    def invoke(self, question: str) -> dict[str, Any]:
        trace = []
        if re.search(r'\d\s*[+\-*/]\s*\d', question):
            match = re.search(r'([-+]?\d+(?:\.\d+)?\s*(?:\*\*|[+\-*/%])\s*[-+]?\d+(?:\.\d+)?(?:\s*(?:\*\*|[+\-*/%])\s*[-+]?\d+(?:\.\d+)?)?)', question)
            if not match: return {'output': 'Could not parse arithmetic expression.', 'trace': trace}
            tool_name, tool_input = 'calculator', match.group(1)
            trace.append({'type':'Thought','content':'The question requires arithmetic; use the calculator tool.'})
        else:
            tool_name, tool_input = 'knowledge_search', question
            trace.append({'type':'Thought','content':'The question is informational; search the local knowledge base.'})
        if tool_name not in self.tools: return {'output':'Tool unavailable.','trace':trace}
        trace.append({'type':'Action','tool':tool_name,'input':tool_input})
        try: observation = self.tools[tool_name].run(tool_input)
        except Exception as exc: observation = f'Tool error: {exc}'
        trace.append({'type':'Observation','content':observation})
        trace.append({'type':'Final','content':observation})
        return {'output':observation,'trace':trace}


def make_default_tools() -> list[Tool]:
    knowledge = {
        'chapter 7': 'Chapter 7 covers Model I/O, chains, conversation memory, agents, and ReAct.',
        'memory': 'Conversation buffer stores all turns; window memory stores the last k turns; summary memory compresses the history.',
        'react': 'ReAct alternates reasoning-like planning with actions and observations from tools.'
    }
    def search(query: str) -> str:
        q = query.lower()
        for key, value in knowledge.items():
            if key in q: return value
        return 'No matching local note found. This demo does not access the internet.'
    return [Tool('calculator','Safely evaluates basic arithmetic.',lambda s: safe_calculate(s)), Tool('knowledge_search','Searches a tiny local teaching knowledge base.',search)]


def quantize_symmetric(values, bits: int = 8):
    """Educational symmetric uniform quantization; not GGUF's quantization algorithm."""
    import numpy as np
    if bits not in (4, 8): raise ValueError('bits must be 4 or 8')
    qmax = (2 ** (bits - 1)) - 1
    max_abs = float(np.max(np.abs(values)))
    scale = max_abs / qmax if max_abs else 1.0
    q = np.clip(np.round(values / scale), -qmax, qmax).astype(np.int8)
    restored = q.astype(np.float32) * scale
    return q, restored, scale
