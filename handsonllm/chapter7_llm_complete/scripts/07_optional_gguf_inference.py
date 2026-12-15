"""Optional real GGUF inference via llama-cpp-python; model file is not bundled."""
import argparse

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',required=True); p.add_argument('--prompt',default='Explain what a prompt template does.'); p.add_argument('--n-ctx',type=int,default=2048); p.add_argument('--n-gpu-layers',type=int,default=0); a=p.parse_args()
    try: from llama_cpp import Llama
    except ImportError: raise SystemExit('Missing llama-cpp-python. Install optional requirements first.')
    model=Llama(model_path=a.model,n_ctx=a.n_ctx,n_gpu_layers=a.n_gpu_layers,verbose=False)
    output=model(f'<|user|>\n{a.prompt}\n<|assistant|>',max_tokens=200,temperature=0.2)
    print(output['choices'][0]['text'])
if __name__=='__main__': main()
