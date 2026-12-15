import sys,platform,importlib.util
print('Python:',sys.version.split()[0]); print('Platform:',platform.platform())
for m in ['numpy','matplotlib','nbformat','llama_cpp','langchain']:
    print(f'{m}:', 'available' if importlib.util.find_spec(m) else 'not installed (optional if noted)')
