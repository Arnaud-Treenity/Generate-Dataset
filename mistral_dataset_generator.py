#!/usr/bin/env python3
"""
Mistral Dataset Generator v1.0
==============================

A comprehensive pipeline for generating high-quality SFT datasets for Mistral 7B v0.3 fine-tuning.

Features:
- Mistral v3 Tekken format (<s>[INST]...[/INST]...</s>)
- Evol-Instruct augmentation via LLM (OpenAI/Anthropic)
- Self-Instruct synthetic data generation
- Replay Buffer with OpenHermes-2.5 (anti-catastrophic forgetting)
- MinHash LSH deduplication (Jaccard similarity)
- Quality filtering (bad patterns, length, JSON validation)
- Golden Set extraction for evaluation

Requirements:
    pip install tqdm openai anthropic datasets datasketch

Usage:
    # Basic generation (no API calls)
    python mistral_dataset_generator.py --config config.json --skip-augmentation

    # Full pipeline with OpenAI
    export OPENAI_API_KEY="sk-..."
    python mistral_dataset_generator.py --config config.json --full-pipeline

    # Full pipeline with Anthropic
    export ANTHROPIC_API_KEY="sk-ant-..."
    python mistral_dataset_generator.py --config config.json --full-pipeline --provider anthropic

License: MIT
Author: Open Source Community
Version: 1.0.0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple, TypedDict, Callable

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


# =============================================================================
# VERSION & DEFAULTS
# =============================================================================

__version__ = "1.0.0"

DEFAULT_SEED = 42
DEFAULT_DEDUP_THRESHOLD = 0.85
DEFAULT_EVOL_RATIO = 0.3
DEFAULT_REPLAY_SAMPLES = 500

# Dataset splits
SPLIT_TRAIN = 0.85
SPLIT_VALID = 0.10
SPLIT_GOLDEN = 0.05

# Quality thresholds
MIN_INSTRUCTION_LENGTH = 10
MIN_RESPONSE_TOKENS = 5
MAX_RESPONSE_TOKENS = 4096


# =============================================================================
# TYPE DEFINITIONS
# =============================================================================

class Message(TypedDict):
    role: str
    content: str


@dataclass
class Example:
    """A single training example."""
    instruction: str
    response: str
    category: str = "general"
    source: str = "base"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FormattedExample:
    """An example formatted for Mistral v3 Tekken."""
    text: str
    source: str
    category: str
    original_instruction: str
    original_response: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_jsonl_dict(self) -> Dict[str, Any]:
        """Convert to JSONL format for training."""
        return {
            "text": self.text,
            "source": self.source,
            "category": self.category,
        }


# =============================================================================
# 1. MISTRAL V3 TEKKEN FORMATTER
# =============================================================================

class MistralV3Formatter:
    """
    Formatter for Mistral v3 Tekken format.
    
    Single turn:
        <s>[INST]instruction[/INST]response</s>
    
    Multi-turn:
        <s>[INST]Q1[/INST]R1</s>[INST]Q2[/INST]R2</s>
    
    With tools:
        <s>[AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS][INST]Q[/INST]R</s>
    
    IMPORTANT: No space between <s> and [INST]!
    """
    
    BOS = "<s>"
    EOS = "</s>"
    INST_START = "[INST]"
    INST_END = "[/INST]"
    TOOLS_START = "[AVAILABLE_TOOLS]"
    TOOLS_END = "[/AVAILABLE_TOOLS]"
    
    def __init__(self, tools_schema: Optional[List[Dict]] = None):
        """
        Args:
            tools_schema: JSON schema of available tools (optional)
        """
        self.tools_schema = tools_schema
    
    def format_single_turn(
        self,
        instruction: str,
        response: str,
        system_prompt: Optional[str] = None,
    ) -> str:
        """
        Format a single-turn exchange.
        
        Args:
            instruction: User instruction/question
            response: Assistant response
            system_prompt: Optional system prompt (prefixed to instruction)
        
        Returns:
            Formatted text: <s>[INST]instruction[/INST]response</s>
        """
        instruction = instruction.strip()
        response = response.strip()
        
        if system_prompt:
            full_instruction = f"{system_prompt.strip()}\n\n{instruction}"
        else:
            full_instruction = instruction
        
        if self.tools_schema:
            tools_json = json.dumps(self.tools_schema, ensure_ascii=False, separators=(',', ':'))
            return (
                f"{self.BOS}"
                f"{self.TOOLS_START}{tools_json}{self.TOOLS_END}"
                f"{self.INST_START}{full_instruction}{self.INST_END}"
                f"{response}{self.EOS}"
            )
        else:
            return (
                f"{self.BOS}"
                f"{self.INST_START}{full_instruction}{self.INST_END}"
                f"{response}{self.EOS}"
            )
    
    def format_multi_turn(
        self,
        turns: List[Tuple[str, str]],
        system_prompt: Optional[str] = None,
    ) -> str:
        """
        Format a multi-turn conversation.
        
        Args:
            turns: List of (instruction, response) tuples
            system_prompt: Optional system prompt
        
        Returns:
            Formatted text: <s>[INST]Q1[/INST]R1</s>[INST]Q2[/INST]R2</s>
        """
        if not turns:
            raise ValueError("At least one turn is required")
        
        parts = [self.BOS]
        
        if self.tools_schema:
            tools_json = json.dumps(self.tools_schema, ensure_ascii=False, separators=(',', ':'))
            parts.append(f"{self.TOOLS_START}{tools_json}{self.TOOLS_END}")
        
        for i, (instruction, response) in enumerate(turns):
            instruction = instruction.strip()
            response = response.strip()
            
            if i == 0 and system_prompt:
                instruction = f"{system_prompt.strip()}\n\n{instruction}"
            
            parts.append(f"{self.INST_START}{instruction}{self.INST_END}")
            parts.append(f"{response}{self.EOS}")
        
        return "".join(parts)
    
    def format_from_messages(self, messages: List[Message]) -> str:
        """
        Convert ChatML-like messages to Mistral v3 Tekken format.
        
        Args:
            messages: List of messages with role and content
        
        Returns:
            Formatted text for Mistral v3
        """
        system_prompt = None
        turns: List[Tuple[str, str]] = []
        current_instruction = None
        
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            
            if role == "system":
                system_prompt = content
            elif role == "user":
                current_instruction = content
            elif role == "assistant":
                if current_instruction is not None:
                    turns.append((current_instruction, content))
                    current_instruction = None
        
        if not turns:
            raise ValueError("No user/assistant exchange found")
        
        if len(turns) == 1:
            return self.format_single_turn(turns[0][0], turns[0][1], system_prompt)
        else:
            return self.format_multi_turn(turns, system_prompt)
    
    @staticmethod
    def validate_format(text: str) -> Tuple[bool, Optional[str]]:
        """
        Validate that text is in correct Mistral v3 Tekken format.
        
        Returns:
            (is_valid, error_message)
        """
        if not text.startswith("<s>"):
            return False, "Must start with <s>"
        
        if "[INST]" not in text or "[/INST]" not in text:
            return False, "Must contain [INST] and [/INST]"
        
        if not text.endswith("</s>"):
            return False, "Must end with </s>"
        
        if "<s> [INST]" in text:
            return False, "No space allowed between <s> and [INST]"
        
        return True, None


# =============================================================================
# 2. QUALITY FILTER
# =============================================================================

class QualityFilter:
    """
    Quality filter to detect and remove bad data.
    
    Detects:
    - Responses too short (< min_response_tokens)
    - Refusal responses ("As an AI...", "I cannot...")
    - Empty or too short instructions
    - Invalid JSON
    - Exact duplicates
    """
    
    # Refusal patterns to filter (multilingual)
    DEFAULT_BAD_PATTERNS = [
        r"as an ai",
        r"as a language model",
        r"i cannot",
        r"i can't",
        r"i am not able to",
        r"je ne peux pas",
        r"je suis désolé mais",
        r"en tant qu'assistant",
        r"en tant qu'ia",
        r"je ne suis pas en mesure",
        r"il m'est impossible",
        r"lo siento, pero",
        r"como modelo de lenguaje",
        r"als ki kann ich",
    ]
    
    def __init__(
        self,
        min_instruction_length: int = MIN_INSTRUCTION_LENGTH,
        min_response_tokens: int = MIN_RESPONSE_TOKENS,
        max_response_tokens: int = MAX_RESPONSE_TOKENS,
        check_json: bool = False,
        bad_patterns: Optional[List[str]] = None,
    ):
        self.min_instruction_length = min_instruction_length
        self.min_response_tokens = min_response_tokens
        self.max_response_tokens = max_response_tokens
        self.check_json = check_json
        self.seen_hashes: set[str] = set()
        
        patterns = bad_patterns or self.DEFAULT_BAD_PATTERNS
        self._compiled_patterns = [re.compile(p, re.IGNORECASE) for p in patterns]
        
        self.stats = {
            "total_checked": 0,
            "passed": 0,
            "rejected_short_instruction": 0,
            "rejected_short_response": 0,
            "rejected_long_response": 0,
            "rejected_bad_pattern": 0,
            "rejected_invalid_json": 0,
            "rejected_duplicate": 0,
        }
    
    def _count_tokens_approx(self, text: str) -> int:
        """Approximate token count (4 chars ~= 1 token on average)."""
        return len(text) // 4 + 1
    
    def _compute_hash(self, instruction: str, response: str) -> str:
        """Compute hash for duplicate detection."""
        normalized = f"{instruction.lower().strip()}|{response.lower().strip()}"
        return hashlib.md5(normalized.encode()).hexdigest()
    
    def _contains_bad_pattern(self, text: str) -> bool:
        """Check if text contains a refusal pattern."""
        text_lower = text.lower()
        return any(p.search(text_lower) for p in self._compiled_patterns)
    
    def _is_valid_json(self, response: str) -> bool:
        """Check if response is valid JSON (if expected)."""
        if not self.check_json:
            return True
        
        response_stripped = response.strip()
        if response_stripped.startswith("{") or response_stripped.startswith("["):
            try:
                json.loads(response_stripped)
                return True
            except json.JSONDecodeError:
                return False
        return True
    
    def check(
        self,
        instruction: str,
        response: str,
        allow_duplicate: bool = False,
    ) -> Tuple[bool, str]:
        """
        Check if an example passes quality filters.
        
        Args:
            instruction: User instruction
            response: Assistant response
            allow_duplicate: If True, skip duplicate check
        
        Returns:
            (is_valid, rejection_reason)
        """
        self.stats["total_checked"] += 1
        
        if len(instruction.strip()) < self.min_instruction_length:
            self.stats["rejected_short_instruction"] += 1
            return False, "instruction_too_short"
        
        response_tokens = self._count_tokens_approx(response)
        if response_tokens < self.min_response_tokens:
            self.stats["rejected_short_response"] += 1
            return False, "response_too_short"
        
        if response_tokens > self.max_response_tokens:
            self.stats["rejected_long_response"] += 1
            return False, "response_too_long"
        
        if self._contains_bad_pattern(response):
            self.stats["rejected_bad_pattern"] += 1
            return False, "contains_refusal_pattern"
        
        if not self._is_valid_json(response):
            self.stats["rejected_invalid_json"] += 1
            return False, "invalid_json"
        
        if not allow_duplicate:
            hash_key = self._compute_hash(instruction, response)
            if hash_key in self.seen_hashes:
                self.stats["rejected_duplicate"] += 1
                return False, "duplicate"
            self.seen_hashes.add(hash_key)
        
        self.stats["passed"] += 1
        return True, "ok"
    
    def get_stats(self) -> Dict[str, int]:
        return self.stats.copy()
    
    def reset(self) -> None:
        self.seen_hashes.clear()
        for key in self.stats:
            self.stats[key] = 0


# =============================================================================
# 3. LLM PROVIDER ABSTRACTION
# =============================================================================

class LLMProvider(ABC):
    """Abstract interface for LLM providers."""
    
    @abstractmethod
    def chat(self, system: str, user: str, max_tokens: int = 1024) -> Optional[str]:
        """Send a message and return the response."""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if the provider is available."""
        pass


class OpenAIProvider(LLMProvider):
    """OpenAI provider (GPT-4, GPT-4o, etc.)."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o"):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.model = model
        self.client = None
        self._init_client()
    
    def _init_client(self) -> None:
        if not self.api_key:
            return
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=self.api_key)
        except ImportError:
            print("Warning: openai package not installed, run: pip install openai")
    
    def is_available(self) -> bool:
        return self.client is not None
    
    def chat(self, system: str, user: str, max_tokens: int = 1024) -> Optional[str]:
        if not self.client:
            return None
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user}
                ]
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"OpenAI error: {e}")
            return None


class AnthropicProvider(LLMProvider):
    """Anthropic provider (Claude)."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-sonnet-4-20250514"):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.model = model
        self.client = None
        self._init_client()
    
    def _init_client(self) -> None:
        if not self.api_key:
            return
        try:
            import anthropic
            self.client = anthropic.Anthropic(api_key=self.api_key)
        except ImportError:
            print("Warning: anthropic package not installed, run: pip install anthropic")
    
    def is_available(self) -> bool:
        return self.client is not None
    
    def chat(self, system: str, user: str, max_tokens: int = 1024) -> Optional[str]:
        if not self.client:
            return None
        try:
            message = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}]
            )
            return message.content[0].text
        except Exception as e:
            print(f"Anthropic error: {e}")
            return None


def get_llm_provider(provider: str = "openai", model: Optional[str] = None) -> LLMProvider:
    """
    Factory to get an LLM provider.
    
    Args:
        provider: "openai" or "anthropic"
        model: Specific model (optional)
    
    Returns:
        Provider instance
    """
    if provider == "openai":
        return OpenAIProvider(model=model or "gpt-4o")
    elif provider == "anthropic":
        return AnthropicProvider(model=model or "claude-sonnet-4-20250514")
    else:
        raise ValueError(f"Unknown provider: {provider}. Use 'openai' or 'anthropic'")


# =============================================================================
# 4. EVOL-INSTRUCT AUGMENTER
# =============================================================================

class EvolInstructAugmenter:
    """
    Data augmentation via Evol-Instruct using an LLM.
    
    5 strategies:
    1. Deepening - Add constraints
    2. Broadening - Expand scope
    3. Concretizing - Specific cases
    4. Reasoning - Chain-of-Thought
    5. Complicating - Add noise/context
    
    Reference: WizardLM paper (https://arxiv.org/abs/2304.12244)
    """
    
    STRATEGIES = ["deepening", "broadening", "concretizing", "reasoning", "complicating"]
    
    SYSTEM_PROMPT = """You are an expert in data augmentation for training language models.

Your task: Transform a simple instruction into a more complex version according to the requested strategy.

STRICT RULES:
1. Keep the same domain/topic as the original instruction
2. The new instruction must be realistic and natural
3. Also generate the expected response
4. Reply ONLY in valid JSON

RESPONSE FORMAT:
{
  "evolved_instruction": "The new complex instruction",
  "evolved_response": "The expected response"
}"""

    STRATEGY_PROMPTS = {
        "deepening": """STRATEGY: DEEPENING
Add additional constraints to the instruction:
- Specific filters (dates, amounts, statuses)
- Sorting or limit conditions
- Precise selection criteria

Example:
- Original: "Show my invoices"
- Evolved: "Show my invoices over $5000 that are overdue by more than 30 days, sorted by amount descending"
""",
        "broadening": """STRATEGY: BROADENING
Expand the scope of the instruction:
- Combine with other data
- Request a comparison
- Add a temporal dimension

Example:
- Original: "What is my VAT balance?"
- Evolved: "What is my VAT balance this quarter and how does it compare to the previous quarter?"
""",
        "concretizing": """STRATEGY: CONCRETIZING
Replace general concepts with specific cases:
- Name specific clients/vendors
- Give exact amounts
- Cite specific IDs or numbers

Example:
- Original: "Find a client"
- Evolved: "Find client Acme Corp and show their recent invoices"
""",
        "reasoning": """STRATEGY: REASONING
Require explanation or process:
- Ask "why" or "how"
- Require step-by-step analysis
- Request a recommendation

Example:
- Original: "Are there overdue invoices?"
- Evolved: "Analyze my overdue invoices and recommend a prioritized collection plan"
""",
        "complicating": """STRATEGY: COMPLICATING
Add context or noise to filter:
- Business context
- Superfluous information
- More natural/conversational phrasing

Example:
- Original: "Show my transactions"
- Evolved: "I'm preparing my month-end accounting and need to see all bank transactions to verify reconciliations"
"""
    }
    
    def __init__(self, provider: str = "openai", model: Optional[str] = None):
        self.llm = get_llm_provider(provider, model)
        self.provider_name = provider
    
    def evolve_instruction(
        self,
        instruction: str,
        response: str,
        strategy: str,
    ) -> Optional[Tuple[str, str]]:
        """
        Evolve an instruction according to a strategy.
        
        Args:
            instruction: Original instruction
            response: Original response
            strategy: Evolution strategy
        
        Returns:
            (evolved_instruction, evolved_response) or None if failed
        """
        if not self.llm.is_available():
            return None
        
        if strategy not in self.STRATEGIES:
            raise ValueError(f"Unknown strategy: {strategy}")
        
        prompt = f"""{self.STRATEGY_PROMPTS[strategy]}

ORIGINAL INSTRUCTION: {instruction}

ORIGINAL RESPONSE: {response}

Generate the evolved version in JSON:"""
        
        content = self.llm.chat(self.SYSTEM_PROMPT, prompt, max_tokens=1024)
        
        if not content:
            return None
        
        try:
            json_match = re.search(r'\{[\s\S]*\}', content)
            if json_match:
                result = json.loads(json_match.group())
                evolved_inst = result.get("evolved_instruction", "")
                evolved_resp = result.get("evolved_response", "")
                
                if evolved_inst and evolved_resp:
                    if isinstance(evolved_resp, dict):
                        evolved_resp = json.dumps(evolved_resp, ensure_ascii=False)
                    return evolved_inst, evolved_resp
        except json.JSONDecodeError:
            pass
        
        return None
    
    def augment_examples(
        self,
        examples: List[Example],
        ratio: float = 0.3,
        strategies: Optional[List[str]] = None,
    ) -> List[Example]:
        """
        Augment examples with Evol-Instruct.
        
        Args:
            examples: Base examples
            ratio: Proportion of examples to evolve (0.3 = 30%)
            strategies: Strategies to use (all by default)
        
        Returns:
            List of evolved examples
        """
        if not self.llm.is_available():
            print(f"Evol-Instruct skipped: {self.provider_name} not available")
            return []
        
        strategies = strategies or self.STRATEGIES
        evolved = []
        
        num_to_evolve = int(len(examples) * ratio)
        to_evolve = random.sample(examples, min(num_to_evolve, len(examples)))
        
        print(f"Evolving {len(to_evolve)} examples with {self.provider_name}...")
        
        for example in tqdm(to_evolve, desc="Evol-Instruct"):
            strategy = random.choice(strategies)
            
            result = self.evolve_instruction(
                example.instruction,
                example.response,
                strategy
            )
            
            if result:
                evolved_inst, evolved_resp = result
                evolved.append(Example(
                    instruction=evolved_inst,
                    response=evolved_resp,
                    category=example.category,
                    source="evolved",
                    metadata={"strategy": strategy, "original": example.instruction}
                ))
            
            time.sleep(0.3)  # Rate limiting
        
        print(f"Generated {len(evolved)} evolved examples")
        return evolved


# =============================================================================
# 5. SELF-INSTRUCT GENERATOR
# =============================================================================

class SelfInstructGenerator:
    """
    Synthetic data generation via Self-Instruct (few-shot).
    
    Reference: Self-Instruct paper (https://arxiv.org/abs/2212.10560)
    """
    
    SYSTEM_PROMPT = """You are an expert in generating training data for language models.

Your task: Generate new instruction-response examples SIMILAR to the provided examples but DIFFERENT.

RULES:
1. Instructions must be natural and varied
2. Responses must be in the expected format
3. NEVER repeat the provided examples
4. Generate realistic variations

OUTPUT FORMAT (JSON array):
[
  {"instruction": "...", "response": "..."},
  {"instruction": "...", "response": "..."},
  ...
]"""
    
    def __init__(self, provider: str = "openai", model: Optional[str] = None):
        self.llm = get_llm_provider(provider, model)
        self.provider_name = provider
    
    def generate_batch(
        self,
        seed_examples: List[Example],
        num_to_generate: int = 10,
    ) -> List[Tuple[str, str]]:
        """
        Generate a batch of examples from seeds.
        
        Args:
            seed_examples: 3-5 examples as few-shot
            num_to_generate: Number of examples to generate
        
        Returns:
            List of (instruction, response)
        """
        if not self.llm.is_available():
            return []
        
        few_shot = "\n\n".join([
            f"Example {i+1}:\nInstruction: {e.instruction}\nResponse: {e.response}"
            for i, e in enumerate(seed_examples[:4])
        ])
        
        prompt = f"""Here are example instructions and responses:

{few_shot}

Generate {num_to_generate} NEW examples similar but different.
Make sure responses are in the same format.

JSON array:"""
        
        content = self.llm.chat(self.SYSTEM_PROMPT, prompt, max_tokens=4096)
        
        if not content:
            return []
        
        try:
            json_match = re.search(r'\[[\s\S]*\]', content)
            if json_match:
                results = json.loads(json_match.group())
                return [
                    (r.get("instruction", ""), r.get("response", ""))
                    for r in results
                    if r.get("instruction") and r.get("response")
                ]
        except (json.JSONDecodeError, Exception) as e:
            print(f"Self-Instruct parse error: {e}")
        
        return []
    
    def generate_synthetic(
        self,
        examples: List[Example],
        target_count: int = 500,
    ) -> List[Example]:
        """
        Generate synthetic examples until reaching target_count.
        """
        if not self.llm.is_available():
            print(f"Self-Instruct skipped: {self.provider_name} not available")
            return []
        
        synthetic = []
        
        by_category = defaultdict(list)
        for e in examples:
            by_category[e.category].append(e)
        
        print(f"Generating synthetic examples with {self.provider_name} (target: {target_count})...")
        
        iterations = 0
        max_iterations = target_count // 10 + 10
        
        while len(synthetic) < target_count and iterations < max_iterations:
            iterations += 1
            
            category = random.choice(list(by_category.keys()))
            if not by_category[category]:
                continue
            
            seeds = random.sample(by_category[category], min(4, len(by_category[category])))
            batch = self.generate_batch(seeds, num_to_generate=10)
            
            for inst, resp in batch:
                synthetic.append(Example(
                    instruction=inst,
                    response=resp,
                    category=category,
                    source="synthetic",
                ))
            
            time.sleep(0.5)
        
        print(f"Generated {len(synthetic)} synthetic examples")
        return synthetic[:target_count]


# =============================================================================
# 6. REPLAY BUFFER LOADER
# =============================================================================

class ReplayBufferLoader:
    """
    Load general-purpose data from OpenHermes-2.5 for Replay Buffer.
    
    This prevents catastrophic forgetting during fine-tuning.
    """
    
    def __init__(self, cache_dir: Optional[Path] = None):
        self.cache_dir = cache_dir or Path.home() / ".cache" / "mistral_dataset"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def load_openhermes(
        self,
        num_samples: int = 500,
        seed: int = DEFAULT_SEED,
    ) -> List[Example]:
        """
        Load examples from OpenHermes-2.5.
        
        Args:
            num_samples: Number of examples to load
            seed: Random seed for sampling
        
        Returns:
            List of examples
        """
        try:
            from datasets import load_dataset
        except ImportError:
            print("Warning: datasets package not installed, run: pip install datasets")
            return []
        
        print(f"Loading {num_samples} examples from OpenHermes-2.5...")
        
        try:
            dataset = load_dataset(
                "teknium/OpenHermes-2.5",
                split="train",
                cache_dir=str(self.cache_dir),
            )
            
            random.seed(seed)
            indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))
            
            examples = []
            
            for idx in tqdm(indices, desc="Processing OpenHermes"):
                item = dataset[idx]
                conversations = item.get("conversations", [])
                
                if len(conversations) < 2:
                    continue
                
                user_msg = None
                assistant_msg = None
                
                for conv in conversations:
                    if conv.get("from") == "human":
                        user_msg = conv.get("value", "")
                    elif conv.get("from") == "gpt":
                        assistant_msg = conv.get("value", "")
                
                if not user_msg or not assistant_msg:
                    continue
                
                if len(assistant_msg) > 2000:
                    continue
                
                examples.append(Example(
                    instruction=user_msg,
                    response=assistant_msg,
                    category="general",
                    source="replay",
                ))
            
            print(f"Loaded {len(examples)} replay buffer examples")
            return examples
            
        except Exception as e:
            print(f"Error loading OpenHermes: {e}")
            return []


# =============================================================================
# 7. MINHASH DEDUPLICATOR
# =============================================================================

class MinHashDeduplicator:
    """
    MinHash LSH deduplication using Jaccard similarity.
    """
    
    def __init__(
        self,
        threshold: float = 0.85,
        num_perm: int = 128,
        shingle_mode: str = "char",
        shingle_size: int = 5,
    ):
        self.threshold = threshold
        self.num_perm = num_perm
        self.shingle_mode = shingle_mode
        self.shingle_size = shingle_size
        
        self._datasketch_available = False
        try:
            from datasketch import MinHash, MinHashLSH
            self._datasketch_available = True
        except ImportError:
            print("Warning: datasketch not installed, MinHash dedup disabled")
            print("Run: pip install datasketch")
    
    def _normalize_text(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def _get_shingles(self, text: str) -> set:
        text = self._normalize_text(text)
        
        if not text:
            return set()
        
        if self.shingle_mode == "char":
            if len(text) <= self.shingle_size:
                return {text}
            return {text[i:i + self.shingle_size] for i in range(len(text) - self.shingle_size + 1)}
        else:
            words = text.split()
            if len(words) <= self.shingle_size:
                return {" ".join(words)}
            return {" ".join(words[i:i + self.shingle_size]) for i in range(len(words) - self.shingle_size + 1)}
    
    def deduplicate(
        self,
        examples: List[FormattedExample],
    ) -> Tuple[List[FormattedExample], Dict[str, Any]]:
        """
        Deduplicate examples using MinHash similarity.
        
        Args:
            examples: List of examples
        
        Returns:
            (deduplicated_examples, stats)
        """
        if not self._datasketch_available or len(examples) < 2:
            return examples, {"status": "skipped", "reason": "datasketch not available or too few examples"}
        
        from datasketch import MinHash, MinHashLSH
        
        print(f"Running MinHash deduplication on {len(examples)} examples...")
        print(f"  Threshold: {self.threshold}, Mode: {self.shingle_mode}, Size: {self.shingle_size}")
        
        lsh = MinHashLSH(threshold=self.threshold, num_perm=self.num_perm)
        minhashes: List[MinHash] = []
        
        for i, ex in enumerate(tqdm(examples, desc="Building MinHashes")):
            shingles = self._get_shingles(ex.original_instruction)
            
            mh = MinHash(num_perm=self.num_perm)
            for sh in shingles:
                mh.update(sh.encode("utf-8", errors="ignore"))
            
            minhashes.append(mh)
            lsh.insert(str(i), mh)
        
        # Union-Find
        parent = list(range(len(examples)))
        
        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        
        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
        
        pairs_checked = 0
        pairs_merged = 0
        
        for i in tqdm(range(len(examples)), desc="Querying LSH"):
            candidates = lsh.query(minhashes[i])
            for c in candidates:
                j = int(c)
                if j <= i:
                    continue
                
                pairs_checked += 1
                jaccard = minhashes[i].jaccard(minhashes[j])
                
                if jaccard >= self.threshold:
                    union(i, j)
                    pairs_merged += 1
        
        clusters: Dict[int, List[int]] = defaultdict(list)
        for i in range(len(examples)):
            clusters[find(i)].append(i)
        
        kept_indices = set()
        for cluster in clusters.values():
            cluster.sort()
            kept_indices.add(cluster[0])
        
        deduplicated = [examples[i] for i in sorted(kept_indices)]
        
        stats = {
            "status": "completed",
            "original_count": len(examples),
            "deduplicated_count": len(deduplicated),
            "removed_count": len(examples) - len(deduplicated),
            "clusters": len(clusters),
            "pairs_checked": pairs_checked,
            "pairs_merged": pairs_merged,
            "threshold": self.threshold,
        }
        
        print(f"Deduplication complete: {len(examples)} -> {len(deduplicated)} ({stats['removed_count']} removed)")
        
        return deduplicated, stats


# =============================================================================
# 8. DATASET MIXER
# =============================================================================

class DatasetMixer:
    """
    Mix different data sources with appropriate ratios.
    """
    
    def __init__(
        self,
        ratio_specific: float = 0.75,
        ratio_evolved: float = 0.15,
        ratio_replay: float = 0.10,
    ):
        self.ratio_specific = ratio_specific
        self.ratio_evolved = ratio_evolved
        self.ratio_replay = ratio_replay
    
    def mix(
        self,
        specific: List[FormattedExample],
        evolved: List[FormattedExample],
        replay: List[FormattedExample],
        target_total: Optional[int] = None,
    ) -> List[FormattedExample]:
        """Mix data according to ratios."""
        if target_total is None:
            target_total = int(len(specific) / self.ratio_specific) if self.ratio_specific > 0 else len(specific)
        
        num_specific = int(target_total * self.ratio_specific)
        num_evolved = int(target_total * self.ratio_evolved)
        num_replay = int(target_total * self.ratio_replay)
        
        num_specific = min(num_specific, len(specific))
        num_evolved = min(num_evolved, len(evolved)) if evolved else 0
        num_replay = min(num_replay, len(replay)) if replay else 0
        
        print(f"Mixing dataset:")
        print(f"  - Specific: {num_specific}/{len(specific)}")
        print(f"  - Evolved: {num_evolved}/{len(evolved) if evolved else 0}")
        print(f"  - Replay: {num_replay}/{len(replay) if replay else 0}")
        
        mixed = []
        mixed.extend(random.sample(specific, num_specific) if num_specific <= len(specific) else specific)
        
        if evolved and num_evolved > 0:
            mixed.extend(random.sample(evolved, num_evolved) if num_evolved <= len(evolved) else evolved)
        
        if replay and num_replay > 0:
            mixed.extend(random.sample(replay, num_replay) if num_replay <= len(replay) else replay)
        
        random.shuffle(mixed)
        
        print(f"Mixed dataset: {len(mixed)} examples")
        return mixed


# =============================================================================
# 9. GOLDEN SET EXTRACTOR
# =============================================================================

class GoldenSetExtractor:
    """Extract a diverse Golden Set for evaluation."""
    
    def extract(
        self,
        examples: List[FormattedExample],
        num_golden: int = 100,
        ensure_diversity: bool = True,
    ) -> Tuple[List[FormattedExample], List[FormattedExample]]:
        """
        Extract the Golden Set from dataset.
        
        Args:
            examples: Full dataset
            num_golden: Number of examples for Golden Set
            ensure_diversity: If True, ensure category diversity
        
        Returns:
            (golden_set, remaining_examples)
        """
        if not ensure_diversity:
            golden = random.sample(examples, min(num_golden, len(examples)))
            remaining = [e for e in examples if e not in golden]
            return golden, remaining
        
        by_category = defaultdict(list)
        for e in examples:
            by_category[(e.category, e.source)].append(e)
        
        golden = []
        categories = list(by_category.keys())
        per_category = num_golden // len(categories) if categories else 0
        
        for cat, cat_examples in by_category.items():
            sample_size = min(per_category, len(cat_examples))
            if sample_size > 0:
                golden.extend(random.sample(cat_examples, sample_size))
        
        remaining_pool = [e for e in examples if e not in golden]
        while len(golden) < num_golden and remaining_pool:
            golden.append(remaining_pool.pop(random.randint(0, len(remaining_pool) - 1)))
        
        remaining = [e for e in examples if e not in golden]
        
        print(f"Extracted Golden Set: {len(golden)} examples")
        print(f"  Categories: {Counter(e.category for e in golden)}")
        
        return golden, remaining


# =============================================================================
# 10. MAIN PIPELINE
# =============================================================================

@dataclass
class PipelineConfig:
    """Pipeline configuration."""
    seed: int = DEFAULT_SEED
    output_dir: Path = Path("./output")
    skip_augmentation: bool = False
    skip_replay: bool = False
    evol_ratio: float = DEFAULT_EVOL_RATIO
    replay_samples: int = DEFAULT_REPLAY_SAMPLES
    target_total: Optional[int] = None
    split_train: float = SPLIT_TRAIN
    split_valid: float = SPLIT_VALID
    split_golden: float = SPLIT_GOLDEN
    dedup_threshold: float = DEFAULT_DEDUP_THRESHOLD
    llm_provider: str = "openai"
    llm_model: Optional[str] = None
    system_prompt: Optional[str] = None
    tools_schema: Optional[List[Dict]] = None


class DatasetPipeline:
    """Complete dataset generation pipeline."""
    
    def __init__(
        self,
        config: PipelineConfig,
        examples_generator: Optional[Callable[[], List[Example]]] = None,
    ):
        """
        Args:
            config: Pipeline configuration
            examples_generator: Function that returns base examples
        """
        self.config = config
        self.examples_generator = examples_generator
        random.seed(config.seed)
        
        # Ensure output directory exists
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
    
    def run(self) -> Dict[str, Any]:
        """Run the complete pipeline."""
        report = {
            "config": {
                "seed": self.config.seed,
                "skip_augmentation": self.config.skip_augmentation,
                "skip_replay": self.config.skip_replay,
                "evol_ratio": self.config.evol_ratio,
                "replay_samples": self.config.replay_samples,
                "dedup_threshold": self.config.dedup_threshold,
                "llm_provider": self.config.llm_provider,
            },
            "stages": {},
            "final_stats": {},
        }
        
        formatter = MistralV3Formatter(tools_schema=self.config.tools_schema)
        quality_filter = QualityFilter()
        
        # Stage 1: Generate base examples
        print("\n" + "=" * 60)
        print("STAGE 1: Base Data Generation")
        print("=" * 60)
        
        if self.examples_generator:
            base_examples_raw = self.examples_generator()
        else:
            print("Warning: No examples generator provided, using empty list")
            base_examples_raw = []
        
        # Format and filter base examples
        base_examples = []
        for ex in base_examples_raw:
            is_valid, _ = quality_filter.check(ex.instruction, ex.response)
            if is_valid:
                text = formatter.format_single_turn(
                    instruction=ex.instruction,
                    response=ex.response,
                    system_prompt=self.config.system_prompt,
                )
                base_examples.append(FormattedExample(
                    text=text,
                    source=ex.source,
                    category=ex.category,
                    original_instruction=ex.instruction,
                    original_response=ex.response,
                    metadata=ex.metadata,
                ))
        
        print(f"Generated {len(base_examples)} base examples")
        print(f"Quality filter stats: {quality_filter.get_stats()}")
        
        report["stages"]["base"] = {
            "count": len(base_examples),
            "by_category": dict(Counter(e.category for e in base_examples)),
        }
        
        # Stage 2: Evol-Instruct
        evolved_examples = []
        if not self.config.skip_augmentation and base_examples_raw:
            print("\n" + "=" * 60)
            print(f"STAGE 2: Evol-Instruct Augmentation ({self.config.llm_provider})")
            print("=" * 60)
            
            augmenter = EvolInstructAugmenter(
                provider=self.config.llm_provider,
                model=self.config.llm_model,
            )
            evolved_raw = augmenter.augment_examples(
                base_examples_raw,
                ratio=self.config.evol_ratio,
            )
            
            for ex in evolved_raw:
                text = formatter.format_single_turn(
                    instruction=ex.instruction,
                    response=ex.response,
                    system_prompt=self.config.system_prompt,
                )
                evolved_examples.append(FormattedExample(
                    text=text,
                    source="evolved",
                    category=ex.category,
                    original_instruction=ex.instruction,
                    original_response=ex.response,
                    metadata=ex.metadata,
                ))
            
            report["stages"]["evol_instruct"] = {
                "count": len(evolved_examples),
                "provider": self.config.llm_provider,
            }
        else:
            print("\n[Skipped] Evol-Instruct augmentation")
        
        # Stage 3: Self-Instruct
        synthetic_examples = []
        total_so_far = len(base_examples) + len(evolved_examples)
        if not self.config.skip_augmentation and total_so_far < 2000 and base_examples_raw:
            print("\n" + "=" * 60)
            print(f"STAGE 3: Self-Instruct Generation ({self.config.llm_provider})")
            print("=" * 60)
            
            self_instruct = SelfInstructGenerator(
                provider=self.config.llm_provider,
                model=self.config.llm_model,
            )
            synthetic_raw = self_instruct.generate_synthetic(
                base_examples_raw,
                target_count=500,
            )
            
            for ex in synthetic_raw:
                text = formatter.format_single_turn(
                    instruction=ex.instruction,
                    response=ex.response,
                    system_prompt=self.config.system_prompt,
                )
                synthetic_examples.append(FormattedExample(
                    text=text,
                    source="synthetic",
                    category=ex.category,
                    original_instruction=ex.instruction,
                    original_response=ex.response,
                ))
            
            report["stages"]["self_instruct"] = {
                "count": len(synthetic_examples),
                "provider": self.config.llm_provider,
            }
        else:
            print("\n[Skipped] Self-Instruct (enough examples or disabled)")
        
        # Stage 4: Replay Buffer
        replay_examples = []
        if not self.config.skip_replay:
            print("\n" + "=" * 60)
            print("STAGE 4: Replay Buffer (OpenHermes)")
            print("=" * 60)
            
            loader = ReplayBufferLoader()
            replay_raw = loader.load_openhermes(
                num_samples=self.config.replay_samples,
                seed=self.config.seed,
            )
            
            for ex in replay_raw:
                text = formatter.format_single_turn(
                    instruction=ex.instruction,
                    response=ex.response,
                )
                replay_examples.append(FormattedExample(
                    text=text,
                    source="replay",
                    category="general",
                    original_instruction=ex.instruction,
                    original_response=ex.response,
                ))
            
            report["stages"]["replay_buffer"] = {
                "count": len(replay_examples),
            }
        else:
            print("\n[Skipped] Replay Buffer")
        
        # Stage 5: Mixing
        print("\n" + "=" * 60)
        print("STAGE 5: Dataset Mixing")
        print("=" * 60)
        
        specific = base_examples + synthetic_examples
        
        mixer = DatasetMixer()
        mixed = mixer.mix(
            specific=specific,
            evolved=evolved_examples,
            replay=replay_examples,
            target_total=self.config.target_total,
        )
        
        # Stage 5b: Deduplication
        print("\n" + "=" * 60)
        print("STAGE 5b: MinHash Deduplication")
        print("=" * 60)
        
        deduplicator = MinHashDeduplicator(threshold=self.config.dedup_threshold)
        mixed, dedup_stats = deduplicator.deduplicate(mixed)
        
        report["stages"]["deduplication"] = dedup_stats
        
        # Stage 6: Golden Set
        print("\n" + "=" * 60)
        print("STAGE 6: Golden Set Extraction")
        print("=" * 60)
        
        extractor = GoldenSetExtractor()
        num_golden = max(50, int(len(mixed) * self.config.split_golden))
        golden, remaining = extractor.extract(mixed, num_golden=num_golden)
        
        # Stage 7: Train/Valid Split
        print("\n" + "=" * 60)
        print("STAGE 7: Train/Valid Split")
        print("=" * 60)
        
        random.shuffle(remaining)
        valid_ratio = self.config.split_valid / (self.config.split_train + self.config.split_valid)
        split_idx = int(len(remaining) * (1 - valid_ratio))
        
        train_set = remaining[:split_idx]
        valid_set = remaining[split_idx:]
        
        print(f"Train: {len(train_set)} examples")
        print(f"Valid: {len(valid_set)} examples")
        print(f"Golden: {len(golden)} examples")
        
        # Stage 8: Save
        print("\n" + "=" * 60)
        print("STAGE 8: Saving Datasets")
        print("=" * 60)
        
        train_path = self.config.output_dir / "train.jsonl"
        valid_path = self.config.output_dir / "valid.jsonl"
        golden_path = self.config.output_dir / "golden.jsonl"
        report_path = self.config.output_dir / "report.json"
        
        self._save_jsonl(train_path, train_set)
        self._save_jsonl(valid_path, valid_set)
        self._save_jsonl(golden_path, golden)
        
        # Final stats
        report["final_stats"] = {
            "train_count": len(train_set),
            "valid_count": len(valid_set),
            "golden_count": len(golden),
            "total": len(train_set) + len(valid_set) + len(golden),
            "train_categories": dict(Counter(e.category for e in train_set)),
            "train_sources": dict(Counter(e.source for e in train_set)),
        }
        
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)
        
        print(f"\nSaved report to: {report_path}")
        
        return report
    
    def _save_jsonl(self, path: Path, examples: List[FormattedExample]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for ex in examples:
                f.write(json.dumps(ex.to_jsonl_dict(), ensure_ascii=False) + "\n")
        print(f"Saved {len(examples)} examples to: {path}")


# =============================================================================
# EXAMPLE: CUSTOM DATA GENERATOR
# =============================================================================

def create_example_generator() -> Callable[[], List[Example]]:
    """
    Example of how to create a custom data generator.
    
    Replace this with your own data generation logic.
    """
    def generate() -> List[Example]:
        examples = []
        
        # Example 1: Simple Q&A
        examples.append(Example(
            instruction="What is the capital of France?",
            response="The capital of France is Paris.",
            category="qa",
        ))
        
        # Example 2: Task execution
        examples.append(Example(
            instruction="Write a haiku about programming",
            response="Code flows like water\nBugs emerge from the shadows\nDebugging begins",
            category="creative",
        ))
        
        # Example 3: JSON response (for tool-calling models)
        examples.append(Example(
            instruction="Search for users named John",
            response='{"type": "tool", "tool": {"name": "search_users", "arguments": {"query": "John"}}}',
            category="tool",
        ))
        
        # Add more examples as needed...
        # In production, you would load from files, databases, or generate programmatically
        
        return examples
    
    return generate


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description=f"Mistral Dataset Generator v{__version__}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic generation (no API calls)
  python mistral_dataset_generator.py --skip-augmentation --skip-replay

  # Full pipeline with OpenAI
  export OPENAI_API_KEY="sk-..."
  python mistral_dataset_generator.py --full-pipeline

  # Full pipeline with Anthropic
  export ANTHROPIC_API_KEY="sk-ant-..."
  python mistral_dataset_generator.py --full-pipeline --provider anthropic

  # Custom output directory
  python mistral_dataset_generator.py --output-dir ./my_dataset --full-pipeline
        """
    )
    
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"Random seed (default: {DEFAULT_SEED})")
    parser.add_argument("--output-dir", type=str, default="./output", help="Output directory (default: ./output)")
    parser.add_argument("--skip-augmentation", action="store_true", help="Skip Evol-Instruct and Self-Instruct")
    parser.add_argument("--skip-replay", action="store_true", help="Skip Replay Buffer")
    parser.add_argument("--full-pipeline", action="store_true", help="Run full pipeline (requires API key)")
    parser.add_argument("--evol-ratio", type=float, default=DEFAULT_EVOL_RATIO, help=f"Evol-Instruct ratio (default: {DEFAULT_EVOL_RATIO})")
    parser.add_argument("--replay-samples", type=int, default=DEFAULT_REPLAY_SAMPLES, help=f"Replay buffer samples (default: {DEFAULT_REPLAY_SAMPLES})")
    parser.add_argument("--target-total", type=int, default=None, help="Target total size (default: auto)")
    parser.add_argument("--dedup-threshold", type=float, default=DEFAULT_DEDUP_THRESHOLD, help=f"Dedup threshold (default: {DEFAULT_DEDUP_THRESHOLD})")
    parser.add_argument("--provider", type=str, default="openai", choices=["openai", "anthropic"], help="LLM provider (default: openai)")
    parser.add_argument("--model", type=str, default=None, help="Specific model to use")
    
    args = parser.parse_args()
    
    # Configuration
    config = PipelineConfig(
        seed=args.seed,
        output_dir=Path(args.output_dir),
        skip_augmentation=args.skip_augmentation and not args.full_pipeline,
        skip_replay=args.skip_replay and not args.full_pipeline,
        evol_ratio=args.evol_ratio,
        replay_samples=args.replay_samples,
        target_total=args.target_total,
        dedup_threshold=args.dedup_threshold,
        llm_provider=args.provider,
        llm_model=args.model,
    )
    
    if args.full_pipeline:
        config.skip_augmentation = False
        config.skip_replay = False
        
        if config.llm_provider == "openai" and not os.environ.get("OPENAI_API_KEY"):
            print("Error: OPENAI_API_KEY required for --full-pipeline with openai")
            sys.exit(1)
        elif config.llm_provider == "anthropic" and not os.environ.get("ANTHROPIC_API_KEY"):
            print("Error: ANTHROPIC_API_KEY required for --full-pipeline with anthropic")
            sys.exit(1)
    
    # Banner
    print("=" * 60)
    print(f"MISTRAL DATASET GENERATOR v{__version__}")
    print("Format: Mistral v3 Tekken")
    print("=" * 60)
    print(f"Output: {config.output_dir}")
    print(f"Provider: {config.llm_provider}")
    print(f"Augmentation: {'enabled' if not config.skip_augmentation else 'disabled'}")
    print(f"Replay Buffer: {'enabled' if not config.skip_replay else 'disabled'}")
    print()
    
    # Create example generator (replace with your own!)
    examples_generator = create_example_generator()
    
    # Run pipeline
    pipeline = DatasetPipeline(config, examples_generator)
    report = pipeline.run()
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total examples: {report['final_stats']['total']}")
    print(f"  Train: {report['final_stats']['train_count']}")
    print(f"  Valid: {report['final_stats']['valid_count']}")
    print(f"  Golden: {report['final_stats']['golden_count']}")
    print()
    print(f"Output files in: {config.output_dir}/")
    print("  - train.jsonl")
    print("  - valid.jsonl")
    print("  - golden.jsonl")
    print("  - report.json")


if __name__ == "__main__":
    main()
