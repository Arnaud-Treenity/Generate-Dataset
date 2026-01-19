# Mistral Dataset Generator

A comprehensive pipeline for generating high-quality SFT (Supervised Fine-Tuning) datasets for **Mistral 7B v0.3** and compatible models.

## Features

- **Mistral v3 Tekken Format** - Correct `<s>[INST]...[/INST]...</s>` formatting
- **Evol-Instruct Augmentation** - 5 strategies to complexify instructions via LLM
- **Self-Instruct Generation** - Few-shot synthetic data generation
- **Replay Buffer** - OpenHermes-2.5 integration to prevent catastrophic forgetting
- **MinHash Deduplication** - Jaccard similarity-based near-duplicate removal
- **Quality Filtering** - Bad pattern detection, length validation, JSON checks
- **Golden Set Extraction** - Diverse evaluation set for LLM-as-a-Judge

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/mistral-dataset-generator.git
cd mistral-dataset-generator

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Basic Usage (No API)

```bash
python mistral_dataset_generator.py --skip-augmentation --skip-replay
```

### Full Pipeline with OpenAI

```bash
export OPENAI_API_KEY="sk-..."
python mistral_dataset_generator.py --full-pipeline
```

### Full Pipeline with Anthropic

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
python mistral_dataset_generator.py --full-pipeline --provider anthropic
```

## Output Format

The generator produces datasets in **Mistral v3 Tekken** format:

```
<s>[INST]User instruction here[/INST]Assistant response here</s>
```

Multi-turn conversations:

```
<s>[INST]Question 1[/INST]Answer 1</s>[INST]Question 2[/INST]Answer 2</s>
```

With tools (function calling):

```
<s>[AVAILABLE_TOOLS][{"type":"function",...}][/AVAILABLE_TOOLS][INST]Query[/INST]Response</s>
```

## Output Files

| File | Description |
|------|-------------|
| `train.jsonl` | Training set (~85%) |
| `valid.jsonl` | Validation set (~10%) |
| `golden.jsonl` | Golden set for evaluation (~5%) |
| `report.json` | Generation report with statistics |

## Custom Data Generation

To use your own data, implement a generator function:

```python
from mistral_dataset_generator import Example, PipelineConfig, DatasetPipeline
from pathlib import Path

def my_data_generator():
    """Generate your training examples."""
    examples = []
    
    # Load from your data source
    examples.append(Example(
        instruction="What is machine learning?",
        response="Machine learning is a subset of AI...",
        category="qa",
    ))
    
    # Tool-calling example
    examples.append(Example(
        instruction="Search for documents about Python",
        response='{"type": "tool", "name": "search", "args": {"query": "Python"}}',
        category="tool",
    ))
    
    return examples

# Configure and run
config = PipelineConfig(
    output_dir=Path("./my_dataset"),
    evol_ratio=0.4,  # 40% of examples will be evolved
    replay_samples=1000,
)

pipeline = DatasetPipeline(config, my_data_generator)
report = pipeline.run()
```

See `examples/` for more detailed usage examples.

## CLI Options

| Option | Default | Description |
|--------|---------|-------------|
| `--seed` | 42 | Random seed for reproducibility |
| `--output-dir` | ./output | Output directory |
| `--skip-augmentation` | False | Skip Evol-Instruct and Self-Instruct |
| `--skip-replay` | False | Skip Replay Buffer |
| `--full-pipeline` | False | Run complete pipeline (requires API key) |
| `--evol-ratio` | 0.3 | Ratio of examples to evolve |
| `--replay-samples` | 500 | Number of replay buffer samples |
| `--dedup-threshold` | 0.85 | MinHash Jaccard similarity threshold |
| `--provider` | openai | LLM provider (openai/anthropic) |
| `--model` | auto | Specific model to use |

## Evol-Instruct Strategies

The augmentation uses 5 strategies from the [WizardLM paper](https://arxiv.org/abs/2304.12244):

| Strategy | Description | Example |
|----------|-------------|---------|
| **Deepening** | Add constraints | "Show invoices" → "Show invoices over $5000, overdue 30+ days" |
| **Broadening** | Expand scope | "VAT balance?" → "VAT balance and comparison with last quarter" |
| **Concretizing** | Specific cases | "Find client" → "Find client Acme Corp and their invoices" |
| **Reasoning** | Chain-of-thought | "Overdue invoices?" → "Analyze and recommend collection plan" |
| **Complicating** | Add context | "Transactions" → "I need transactions for month-end accounting" |

## Data Quality Pipeline

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Base Examples  │────▶│  Evol-Instruct   │────▶│  Self-Instruct  │
└─────────────────┘     └──────────────────┘     └─────────────────┘
                                                          │
┌─────────────────┐     ┌──────────────────┐              ▼
│  Replay Buffer  │────▶│   Dataset Mix    │◀─────────────┘
│  (OpenHermes)   │     │   (75/15/10)     │
└─────────────────┘     └──────────────────┘
                                │
                                ▼
                        ┌──────────────────┐
                        │ MinHash Dedup    │
                        └──────────────────┘
                                │
                                ▼
                        ┌──────────────────┐
                        │ Train/Valid/Gold │
                        │     Split        │
                        └──────────────────┘
```

## Recommended Dataset Ratios

| Type | Ratio | Purpose |
|------|-------|---------|
| Specific Data | 70-75% | Your domain-specific examples |
| Evolved Data | 15-20% | Complexity and reasoning augmentation |
| Replay Buffer | 5-10% | Prevent catastrophic forgetting |

## References

- [Mistral v3 Tekken Tokenizer](https://docs.mistral.ai/guides/tokenization/)
- [WizardLM / Evol-Instruct](https://arxiv.org/abs/2304.12244)
- [Self-Instruct](https://arxiv.org/abs/2212.10560)
- [OpenHermes-2.5](https://huggingface.co/datasets/teknium/OpenHermes-2.5)
- [MinHash LSH](https://ekzhu.com/datasketch/lsh.html)

## License

MIT License - See [LICENSE](LICENSE) for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
