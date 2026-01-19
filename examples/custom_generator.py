#!/usr/bin/env python3
"""
Example: Custom Data Generator for Mistral Dataset Generator

This example shows how to create your own data generator for fine-tuning
a Mistral model on your specific domain.
"""

import json
from pathlib import Path
from typing import List

# Add parent directory to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from mistral_dataset_generator import (
    Example,
    PipelineConfig,
    DatasetPipeline,
)


def load_qa_examples() -> List[Example]:
    """
    Example: Load Q&A pairs from a JSON file.
    
    Expected format:
    [
        {"question": "...", "answer": "..."},
        ...
    ]
    """
    examples = []
    
    # Simulated data - replace with your actual data loading
    qa_pairs = [
        {
            "question": "What is the capital of France?",
            "answer": "The capital of France is Paris, which is also the country's largest city."
        },
        {
            "question": "Explain photosynthesis in simple terms.",
            "answer": "Photosynthesis is the process by which plants convert sunlight, water, and carbon dioxide into glucose (sugar) and oxygen. It's how plants make their food."
        },
        {
            "question": "What is the difference between RAM and ROM?",
            "answer": "RAM (Random Access Memory) is volatile memory that loses data when power is off - it's used for temporary storage while programs run. ROM (Read-Only Memory) is non-volatile and retains data permanently - it stores firmware and boot instructions."
        },
    ]
    
    for pair in qa_pairs:
        examples.append(Example(
            instruction=pair["question"],
            response=pair["answer"],
            category="qa",
            source="base",
        ))
    
    return examples


def load_tool_calling_examples() -> List[Example]:
    """
    Example: Generate tool-calling examples for function-calling fine-tuning.
    """
    examples = []
    
    # Define your tools
    tools = [
        {"name": "search_documents", "description": "Search for documents"},
        {"name": "send_email", "description": "Send an email"},
        {"name": "create_task", "description": "Create a new task"},
    ]
    
    # Tool-calling examples
    tool_examples = [
        {
            "instruction": "Search for documents about machine learning",
            "response": {
                "type": "tool",
                "tool": {
                    "name": "search_documents",
                    "arguments": {"query": "machine learning"}
                }
            }
        },
        {
            "instruction": "Send an email to john@example.com about the meeting",
            "response": {
                "type": "tool",
                "tool": {
                    "name": "send_email",
                    "arguments": {
                        "to": "john@example.com",
                        "subject": "Meeting",
                        "body": "Regarding our upcoming meeting..."
                    }
                }
            }
        },
        {
            "instruction": "Create a task to review the quarterly report by Friday",
            "response": {
                "type": "tool",
                "tool": {
                    "name": "create_task",
                    "arguments": {
                        "title": "Review quarterly report",
                        "due_date": "Friday"
                    }
                }
            }
        },
    ]
    
    for ex in tool_examples:
        examples.append(Example(
            instruction=ex["instruction"],
            response=json.dumps(ex["response"], ensure_ascii=False),
            category="tool",
            source="base",
        ))
    
    return examples


def load_instruction_examples() -> List[Example]:
    """
    Example: Load instruction-following examples.
    """
    examples = []
    
    instructions = [
        {
            "instruction": "Write a haiku about programming",
            "response": "Code flows like water\nBugs emerge from the shadows\nDebugging begins"
        },
        {
            "instruction": "Summarize the key points of agile methodology in 3 bullet points",
            "response": "- Iterative development with short sprints (1-4 weeks)\n- Continuous feedback and adaptation to changing requirements\n- Cross-functional teams with daily standups for collaboration"
        },
        {
            "instruction": "Convert 100 Fahrenheit to Celsius and explain the formula",
            "response": "100F = 37.78C\n\nFormula: C = (F - 32) x 5/9\nCalculation: (100 - 32) x 5/9 = 68 x 5/9 = 37.78C"
        },
    ]
    
    for ex in instructions:
        examples.append(Example(
            instruction=ex["instruction"],
            response=ex["response"],
            category="instruction",
            source="base",
        ))
    
    return examples


def my_custom_generator() -> List[Example]:
    """
    Main generator function that combines all data sources.
    """
    all_examples = []
    
    # Load from different sources
    all_examples.extend(load_qa_examples())
    all_examples.extend(load_tool_calling_examples())
    all_examples.extend(load_instruction_examples())
    
    print(f"Loaded {len(all_examples)} examples from custom sources")
    
    return all_examples


def main():
    """Run the pipeline with custom data."""
    
    # Configure the pipeline
    config = PipelineConfig(
        seed=42,
        output_dir=Path("./custom_dataset"),
        skip_augmentation=True,  # Set to False if you have API key
        skip_replay=True,        # Set to False to include OpenHermes
        evol_ratio=0.3,
        replay_samples=500,
        dedup_threshold=0.85,
        llm_provider="openai",   # or "anthropic"
    )
    
    # Create and run pipeline
    pipeline = DatasetPipeline(config, my_custom_generator)
    report = pipeline.run()
    
    # Print summary
    print("\n" + "=" * 50)
    print("GENERATION COMPLETE")
    print("=" * 50)
    print(f"Total: {report['final_stats']['total']} examples")
    print(f"Train: {report['final_stats']['train_count']}")
    print(f"Valid: {report['final_stats']['valid_count']}")
    print(f"Golden: {report['final_stats']['golden_count']}")


if __name__ == "__main__":
    main()
