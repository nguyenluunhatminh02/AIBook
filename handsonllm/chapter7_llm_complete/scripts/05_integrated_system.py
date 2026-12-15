from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from chapter7_core import PromptTemplate, PromptChain, MockLLM, ConversationWindowMemory, ReActAgent, make_default_tools

class TeachingAssistant:
    """Offline composition demo: chain + bounded memory + local tools."""
    def __init__(self):
        self.llm=MockLLM(); self.memory=ConversationWindowMemory(k=3)
        self.agent=ReActAgent(make_default_tools())
        self.chain=PromptChain(PromptTemplate('Conversation context:\n{history}\n\nUser: {question}\nAssistant:'),self.llm)
    def ask(self, question):
        low=question.lower()
        if any(s in low for s in ['what is ','calculate','how much is',' + ',' * ']):
            result=self.agent.invoke(question)['output']
        else:
            result=self.chain.invoke({'history':self.memory.load(),'question':question})
        self.memory.add(question,result)
        return result

def main():
    bot=TeachingAssistant()
    for q in ['Hi, I am Alex.','What does Chapter 7 cover?','What is 125 * 0.85?']:
        print('User:',q); print('Assistant:',bot.ask(q))
    print('\nStored memory:\n',bot.memory.load())
if __name__=='__main__': main()
