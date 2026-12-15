from __future__ import annotations
from pathlib import Path
import json

def run(output_dir: Path):
    output_dir.mkdir(parents=True,exist_ok=True)
    product={"features":"A study assistant that turns lecture notes into spaced-repetition cards and short quizzes."}
    # Deterministic placeholders show data flow only; replace each function with an LLM call for real generation.
    def create_name(features): return {"name":"RecallFlow","slogan":"Turn notes into lasting knowledge."}
    def create_pitch(features,brand): return f"{brand['name']} transforms your notes into focused flashcards and quick quizzes, helping you review on a spaced schedule."
    brand=create_name(product['features'])
    pitch=create_pitch(product['features'],brand)
    result={"input":product,"step_1_brand":brand,"step_2_pitch":pitch}
    print(json.dumps(result,indent=2))
    (output_dir/'prompt_chain_example.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print("\nThe two functions above are deterministic placeholders, not generated LLM outputs.")
    return result
if __name__=='__main__': run(Path(__file__).resolve().parents[1]/'outputs')
