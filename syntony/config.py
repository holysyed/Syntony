from dataclasses import dataclass, field


@dataclass
class BenchConfig:
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    precisions: list = field(default_factory=lambda: ["fp16", "int8", "int4"])
    kv_modes: list = field(default_factory=lambda: [True, False])  # KV cache on / off
    max_new_tokens: int = 128
    warmup_runs: int = 1
    repeats: int = 3
    ppl_tokens: int = 40_000      # tokens of WikiText-2 test used for perplexity
    ppl_max_length: int = 1024
    ppl_stride: int = 512
    skip_quality: bool = False
    out_dir: str = "results"


# Prompts of varied length so prefill vs. decode behaviour is visible.
PROMPTS = [
    "Explain what a transformer neural network is.",
    "Write a short story about a lighthouse keeper who discovers a message in a bottle.",
    "Summarize the main causes of the French Revolution and describe how they "
    "interacted with each other over the decades leading up to 1789. Include "
    "economic, social, and political factors, and explain why the monarchy "
    "was unable to reform in time.",
    "List five practical tips for reducing GPU memory usage when running large language models.",
]

# Small factual set for a quick correctness probe: (question, accepted substrings).
FACT_QA = [
    ("What is the capital of France?", ["paris"]),
    ("What is the capital of Japan?", ["tokyo"]),
    ("What is the capital of Australia?", ["canberra"]),
    ("What is the chemical symbol for gold?", ["au"]),
    ("What is the chemical formula of water?", ["h2o", "h₂o"]),
    ("How many continents are there on Earth?", ["seven", "7"]),
    ("Who wrote the play Romeo and Juliet?", ["shakespeare"]),
    ("Who painted the Mona Lisa?", ["leonardo", "da vinci"]),
    ("What is the largest planet in our solar system?", ["jupiter"]),
    ("What is the closest planet to the Sun?", ["mercury"]),
    ("What is the square root of 144?", ["12", "twelve"]),
    ("How many days are in a leap year?", ["366"]),
    ("What gas do plants absorb from the atmosphere for photosynthesis?", ["carbon dioxide", "co2", "co₂"]),
    ("What is the hardest natural substance?", ["diamond"]),
    ("In which year did World War II end?", ["1945"]),
    ("What is the longest river in Africa?", ["nile"]),
    ("Who developed the theory of general relativity?", ["einstein"]),
    ("What is the boiling point of water in Celsius at sea level?", ["100"]),
    ("What is the smallest prime number?", ["2", "two"]),
    ("What language is primarily spoken in Brazil?", ["portuguese"]),
]
