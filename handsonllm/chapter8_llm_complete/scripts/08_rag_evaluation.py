from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from chapter8.rag import citation_precision,citation_recall

cases=[
 {'name':'complete citations','predicted':['D12','D13'],'support':['D12','D13']},
 {'name':'one missing citation','predicted':['D12'],'support':['D12','D13']},
 {'name':'irrelevant citation added','predicted':['D12','D13','D03'],'support':['D12','D13']},
]
for c in cases:
    print(c['name'], 'citation_precision=',round(citation_precision(c['predicted'],c['support']),3), 'citation_recall=',round(citation_recall(c['predicted'],c['support']),3))
print('\nReminder: these are citation-set metrics only; human review is needed to judge whether each cited source actually supports each claim.')
