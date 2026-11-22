# Local dataset acquisition status

The data directory is outside the Git repository. Its structure, naming rules, source links, capacity limits, and validation requirements are defined in the repository's main [README.md](../README.md).

| Dataset ID | Small target | Prepared | Validated | Metadata masks | Notes |
| --- | ---: | --- | --- | --- | --- |
| `sift_128` | 100,000 | No | No | 0/8 | Source access failed at DNS resolution before any vector bytes were transferred. |
| `gist_960` | 100,000 | No | No | 0/8 | Not attempted after source connectivity failure. |
| `deep_96` | 100,000 | No | No | 0/8 | Not attempted after source connectivity failure. |
| `glove_100` | 50,000 | No | No | 0/8 | Not attempted after source connectivity failure. |
| `cohere_wikipedia` | 100,000 | No | No | 0/8 | Not attempted after source connectivity failure. |

No approved dataset subset or research result is currently present. Temporary synthetic fixtures used for code checks are outside this directory and are not part of the evaluation.
