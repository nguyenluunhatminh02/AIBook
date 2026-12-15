from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from chapter7_core import *

def main():
    # Prompt variables are validated.
    p=PromptTemplate('Summarize: {text}')
    assert p({'text':'A short document'}) == 'Summarize: A short document'
    try: p({}); raise AssertionError('Missing variable should fail')
    except ValueError: pass
    # Chains forward intermediate values.
    llm=MockLLM()
    chain=SequentialChain([('brand',PromptChain(PromptTemplate('Create a short product name for {features}'),llm)),('pitch',PromptChain(PromptTemplate('Write a one-sentence sales pitch for {brand}'),llm))])
    out=chain.invoke({'features':'AI study tools'}); assert out['brand'] and out['pitch']
    # Window memory retains precisely k turns.
    mem=ConversationWindowMemory(k=2)
    for i in range(3): mem.add(f'user {i}',f'assistant {i}')
    assert 'user 0' not in mem.load() and 'user 1' in mem.load() and 'user 2' in mem.load()
    # Summary memory is pluggable; safe tool arithmetic.
    assert safe_calculate('(10 + 5) * 2') == 30
    agent=ReActAgent(make_default_tools())
    assert agent.invoke('What is 6 * 7?')['output'] == '42.0'
    print('Chapter 7 offline self-check: ALL TESTS PASSED')
if __name__=='__main__': main()
