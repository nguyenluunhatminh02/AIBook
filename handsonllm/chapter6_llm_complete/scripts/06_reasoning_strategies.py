from __future__ import annotations
from pathlib import Path
from common import majority_vote
import json

def run(output_dir: Path):
    output_dir.mkdir(parents=True,exist_ok=True)
    problem="A service had 120 requests. 15% failed. How many succeeded?"
    # Pedagogical candidate answers, fixed in code. These do not represent LLM reasoning.
    sampled_answers=[102,102,105,102,18]
    voted,confidence=majority_vote([str(x) for x in sampled_answers])
    tree_candidates=[
        {"candidate":"subtract failures from total","answer":102,"checks":"120 - 18"},
        {"candidate":"calculate successful percentage","answer":102,"checks":"85% of 120"},
        {"candidate":"multiply failure percentage by total","answer":18,"checks":"This is failed requests, not successful requests"},
    ]
    result={"problem":problem,"self_consistency":{"samples":sampled_answers,"majority_answer":int(voted),"vote_share":confidence},"tree_of_thought_candidates":tree_candidates,"verified_answer":102}
    print(json.dumps(result,indent=2))
    (output_dir/'reasoning_strategy_demo.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print("\nOffline caveat: samples/candidates are predefined to demonstrate majority voting and candidate pruning; this is not an LLM reasoning benchmark.")
    return result
if __name__=='__main__': run(Path(__file__).resolve().parents[1]/'outputs')
