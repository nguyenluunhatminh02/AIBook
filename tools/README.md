# Repository Validation Tools

This directory contains validation scripts to ensure the AIBook repository maintains quality and consistency.

## validate_repo.py

The main validation script that checks the entire repository structure and content.

### What it validates

- **Jupyter Notebook Structure**: Verifies all `.ipynb` files are valid JSON and can be parsed by nbformat
- **YAML Configuration**: Checks that all `.yml` and `.yaml` files are valid YAML syntax
- **Directory Structure**: Ensures required directories exist (chapters/, tools/, etc.)
- **File Naming Conventions**: Validates that files follow the expected naming patterns
- **Notebook Metadata**: Checks that notebooks have required metadata fields
- **Cell Structure**: Verifies notebooks have proper cell types (markdown, code)
- **Basic Content Checks**: Ensures notebooks are not empty and have meaningful content

### What it does NOT validate

- **TensorFlow/PyTorch Training**: Does not execute or validate ML model training code
- **Browser E2E Tests**: Does not run end-to-end browser automation tests
- **Code Execution**: Does not execute notebook cells or verify runtime behavior
- **Output Correctness**: Does not verify that code produces correct results
- **Performance Testing**: Does not measure execution time or resource usage
- **External Dependencies**: Does not verify that all pip packages are installable
- **Data Files**: Does not validate datasets or external data sources
- **Image/Media Files**: Does not check integrity of images, videos, or other media

### Usage

```bash
# Install dependencies
pip install nbformat pyyaml

# Run validation
python tools/validate_repo.py
```

### Exit Codes

- `0`: All validations passed
- `1`: One or more validations failed (details printed to stdout)

### CI Integration

This script runs automatically on every push and pull request to the `main` branch via GitHub Actions (see `.github/workflows/ci.yml`).
