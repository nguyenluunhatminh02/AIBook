from __future__ import annotations
from pathlib import Path
import json
from common import validate_review_payload

def run(output_dir: Path):
    output_dir.mkdir(parents=True,exist_ok=True)
    examples=[
      {"sentiment":"positive","confidence":0.96,"reason":"The reviewer explicitly recommends the product."},
      {"sentiment":"mixed","confidence":1.2,"reason":42,"extra":"not allowed"},
      {"sentiment":"negative","confidence":0.88,"reason":"The reviewer reports repeated failures."},
    ]
    rows=[]
    for item in examples:
        ok,errors=validate_review_payload(item)
        rows.append({"payload":item,"valid":ok,"errors":errors})
        print(json.dumps(item),"=>", "VALID" if ok else "INVALID", errors)
    good=examples[0]
    encoded=json.dumps(good,ensure_ascii=False)
    decoded=json.loads(encoded)
    (output_dir/'output_validation_examples.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')
    print("\nA validator checks output after generation. Constrained decoding restricts generation itself; they are different mechanisms.")
    return rows
if __name__=='__main__': run(Path(__file__).resolve().parents[1]/'outputs')
