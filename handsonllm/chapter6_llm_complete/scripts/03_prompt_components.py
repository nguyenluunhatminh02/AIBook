from __future__ import annotations
from pathlib import Path
import json
from common import PromptSpec

def run(output_dir: Path):
    output_dir.mkdir(parents=True,exist_ok=True)
    data="The application crashes whenever I upload a PDF larger than 20 MB."
    minimal=PromptSpec(instruction="Classify the support ticket.",data=data)
    structured=PromptSpec(
        persona="You are a careful customer-support triage assistant.",
        instruction="Classify the ticket into exactly one category: bug, billing, feature_request, or other.",
        context="Use only evidence in the ticket. If evidence is insufficient, choose other.",
        output_format='Return JSON with keys: category, priority, evidence. Do not add other keys.',
        audience="The output will be read by a support operations team.",
        tone="Concise and neutral.",
        data=f"Ticket:\n{data}"
    )
    for label,p in [("minimal",minimal),("structured",structured)]:
        print(f"\n--- {label.upper()} PROMPT ---\n{p.render()}")
    (output_dir/'prompt_components_example.json').write_text(json.dumps({"minimal":minimal.__dict__,"structured":structured.__dict__},indent=2),encoding='utf-8')
    return minimal.render(),structured.render()
if __name__=='__main__': run(Path(__file__).resolve().parents[1]/'outputs')
