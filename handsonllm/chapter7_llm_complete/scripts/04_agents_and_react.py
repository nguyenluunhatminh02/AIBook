from pathlib import Path
import sys, json
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from chapter7_core import ReActAgent, make_default_tools

def main():
    agent=ReActAgent(make_default_tools())
    for question in ['What is 125 * 0.85?', 'What does Chapter 7 cover?']:
        print('\nQuestion:',question)
        result=agent.invoke(question)
        for step in result['trace']: print(step)
        print('Output:',result['output'])
if __name__=='__main__': main()
