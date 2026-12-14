# Serving configuration

The default Docker Compose setup serves `mnist` from `artifacts/models/mnist`.
The directory must contain numeric version directories, each holding a
TensorFlow SavedModel (`saved_model.pb`, `variables/`, and related assets):

```text
artifacts/models/mnist/
├── 1/
│   ├── saved_model.pb
│   └── variables/
└── 2/
    ├── saved_model.pb
    └── variables/
```

TensorFlow Serving watches the version directory and can transition between
versions. Keep a known-good version available to make rollback straightforward.
