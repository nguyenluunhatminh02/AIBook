from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from chapter7_core import PromptTemplate, MockLLM, PromptChain, SequentialChain

def main():
    llm=MockLLM()
    prompt=PromptTemplate('You are a concise assistant.\nUser request: {question}\nAnswer:')
    chain=PromptChain(prompt,llm)
    print('Single chain:'); print(chain.invoke({'question':'Explain model I/O.'}))
    name_prompt=PromptTemplate('Create a short product name and slogan for: {features}')
    pitch_prompt=PromptTemplate('Write a one-sentence sales pitch based on this result:\n{brand}')
    product_chain=SequentialChain([
        ('brand',PromptChain(name_prompt,llm)),
        ('sales_pitch',PromptChain(pitch_prompt,llm))
    ])
    print('\nSequential chain:')
    for k,v in product_chain.invoke({'features':'an AI learning workspace'}).items(): print(f'{k}: {v}')
if __name__=='__main__': main()
