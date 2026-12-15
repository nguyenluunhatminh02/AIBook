from __future__ import annotations
from pathlib import Path
from common import build_few_shot_prompt

def run():
    instruction="Classify the user request as billing, technical_support, or account_access. Output only the label."
    examples=[
        ("I was charged twice this month.","billing"),
        ("The dashboard freezes when I export a report.","technical_support"),
        ("I cannot reset my password.","account_access"),
    ]
    query="My invoice shows a payment I do not recognize."
    zero_shot=instruction+"\n\nInput: "+query+"\nOutput:"
    few_shot=build_few_shot_prompt(examples[:2],query,instruction)
    print("ZERO-SHOT PROMPT\n",zero_shot)
    print("\nFEW-SHOT PROMPT\n",few_shot)
    print("\nNote: these are prompt constructions. No classifier/LLM was invoked in this offline lab.")
    return zero_shot,few_shot
if __name__=='__main__': run()
