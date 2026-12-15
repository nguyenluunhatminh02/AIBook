from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from chapter7_core import ConversationBufferMemory, ConversationWindowMemory, ConversationSummaryMemory

def exercise(memory, title):
    print(f'\n{title}')
    memory.add('Hi! My name is Linh. I am 24 years old.','Hello Linh!')
    memory.add('I am learning Python and LLMs.','Great, let us practice.')
    memory.add('What should I study next?','Study prompt templates and chains.')
    print(memory.load())

def main():
    exercise(ConversationBufferMemory(),'Conversation Buffer — full history')
    exercise(ConversationWindowMemory(k=2),'Window Buffer — keep last 2 turns')
    exercise(ConversationSummaryMemory(),'Summary Memory — compact summary (extractive teaching stub)')
if __name__=='__main__': main()
