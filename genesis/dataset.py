import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, IterableDataset


@dataclass
class MathProblem:
    question: str
    answer: str
    domain: str
    subdomain: str
    difficulty: float
    steps: List[str] = field(default_factory=list)

    def to_text(self) -> str:
        steps_text = "\n".join(f"Step {i + 1}: {s}" for i, s in enumerate(self.steps))
        return f"Question: {self.question}\n\nSolution:\n{steps_text}\n\nAnswer: {self.answer}"

    def to_question_only(self) -> str:
        return f"Question: {self.question}\n\nSolution:"


DOMAINS = {
    "arithmetic": {
        "subdomains": ["addition", "subtraction", "multiplication", "division", "order_of_operations", "fractions", "decimals", "percentages"],
    },
    "algebra": {
        "subdomains": ["linear_equations", "quadratic_equations", "systems_of_equations", "inequalities", "exponents", "polynomials", "factoring", "functions"],
    },
    "geometry": {
        "subdomains": ["angles", "triangles", "circles", "area", "volume", "coordinate_geometry", "transformations", "trigonometry"],
    },
    "probability": {
        "subdomains": ["basic_probability", "conditional_probability", "combinations", "permutations", "expected_value", "distributions", "bayes", "statistics"],
    },
}

CROSS_DOMAIN_TEMPLATES = {
    "geometry_algebra": "A {shape} has a width that is {algebra_desc}. If the area is {area}, what is the width?",
    "arithmetic_algebra": "Solve for x: {expr} = {result}. What is {arith_desc}?",
    "probability_algebra": "If the probability of {event} is given by the equation {expr}, what is P({event})?",
    "geometry_probability": "A point is randomly chosen inside a {shape}. What is the probability it lies in the shaded region which is described by {algebra_desc}?",
}


def _generate_arithmetic_problems(n: int, seed: int = 42) -> List[MathProblem]:
    rng = random.Random(seed)
    problems = []

    ops = [
        ("addition", lambda a, b: (f"{a} + {b}", a + b)),
        ("subtraction", lambda a, b: (f"{max(a, b)} - {min(a, b)}", max(a, b) - min(a, b))),
        ("multiplication", lambda a, b: (f"{a} × {b}", a * b)),
        ("division", lambda a, b: (f"{a * b} ÷ {a}", b) if a != 0 else (f"{a * b} ÷ {b}", a)),
    ]

    for i in range(n):
        subdomain, op_fn = rng.choice(ops)
        a, b = rng.randint(1, 100), rng.randint(1, 50)

        if subdomain == "division":
            a, b = rng.randint(1, 20), rng.randint(1, 12)

        expr, answer = op_fn(a, b)
        question = f"Compute: {expr}"
        steps = [f"Identify the operation: {subdomain}", f"Compute {expr}", str(answer)]

        problems.append(MathProblem(
            question=question, answer=str(answer), domain="arithmetic",
            subdomain=subdomain, difficulty=0.1 + (0.9 * (i / n)),
            steps=steps,
        ))

    return problems


def _generate_algebra_problems(n: int, seed: int = 42) -> List[MathProblem]:
    rng = random.Random(seed)
    problems = []

    for i in range(n):
        template = rng.choice(["linear", "quadratic", "system", "expression"])
        if template == "linear":
            a = rng.randint(1, 10)
            b = rng.randint(1, 20)
            c = rng.randint(1, 50)
            answer = (c - b) / a if a != 0 else 0
            question = f"Solve for x: {a}x + {b} = {c}"
            steps = [f"{a}x + {b} = {c}", f"{a}x = {c} - {b}", f"{a}x = {c - b}", f"x = {c - b} / {a}", f"x = {answer}"]
        elif template == "quadratic":
            r1, r2 = rng.randint(1, 10), rng.randint(-5, 5)
            a = rng.randint(1, 3)
            b = -a * (r1 + r2)
            c = a * r1 * r2
            question = f"Solve the quadratic: {a}x² + {b}x + {c} = 0"
            steps = [f"Factor: {a}(x² + {b // a}x + {c // a}) = 0", f"Roots: x = {r1} or x = {r2}"]
            answer = f"x = {r1} or x = {r2}"
        elif template == "system":
            x = rng.randint(1, 10)
            y = rng.randint(1, 10)
            a1, b1, a2, b2 = rng.randint(1, 5), rng.randint(1, 5), rng.randint(1, 5), rng.randint(-3, 5)
            c1 = a1 * x + b1 * y
            c2 = a2 * x + b2 * y
            question = f"Solve the system:\n{a1}x + {b1}y = {c1}\n{a2}x + {b2}y = {c2}"
            steps = [f"Equation 1: {a1}x + {b1}y = {c1}", f"Equation 2: {a2}x + {b2}y = {c2}", f"Solving... x = {x}, y = {y}"]
            answer = f"x = {x}, y = {y}"
        else:
            a = rng.randint(1, 10)
            b = rng.randint(2, 5)
            question = f"Simplify: ({a}x² + {a * 2}x + {a}) / {a}"
            answer = f"x² + 2x + 1"
            steps = [f"({a}x² + {2 * a}x + {a}) / {a}", f"x² + 2x + 1"]

        problems.append(MathProblem(
            question=question, answer=answer, domain="algebra",
            subdomain=template, difficulty=0.1 + (0.9 * (i / n)),
            steps=steps,
        ))

    return problems


def _generate_geometry_problems(n: int, seed: int = 42) -> List[MathProblem]:
    rng = random.Random(seed)
    problems = []

    for i in range(n):
        template = rng.choice(["area_rect", "area_triangle", "circle", "volume", "triangle_angle"])

        if template == "area_rect":
            w, h = rng.randint(2, 20), rng.randint(2, 20)
            question = f"A rectangle has width {w} and height {h}. What is its area?"
            answer = str(w * h)
            steps = ["Area of rectangle = width × height", f"Area = {w} × {h}", f"Area = {w * h}"]
        elif template == "area_triangle":
            b, h = rng.randint(2, 20), rng.randint(2, 20)
            question = f"A triangle has base {b} and height {h}. What is its area?"
            answer = str(b * h / 2)
            steps = ["Area of triangle = (base × height) / 2", f"Area = ({b} × {h}) / 2", f"Area = {b * h / 2}"]
        elif template == "circle":
            r = rng.randint(1, 15)
            question = f"A circle has radius {r}. What is its area in terms of π?"
            answer = f"{r * r}π"
            steps = ["Area of circle = πr²", f"Area = π × {r}²", f"Area = {r * r}π"]
        elif template == "volume":
            l, w, h = rng.randint(2, 10), rng.randint(2, 10), rng.randint(2, 10)
            question = f"A rectangular prism has length {l}, width {w}, and height {h}. What is its volume?"
            answer = str(l * w * h)
            steps = ["Volume = length × width × height", f"Volume = {l} × {w} × {h}", f"Volume = {l * w * h}"]
        else:
            a1, a2 = rng.randint(20, 70), rng.randint(20, 70)
            a3 = 180 - a1 - a2
            if a3 <= 0:
                a1, a2 = 40, 60
                a3 = 80
            question = f"A triangle has two angles: {a1}° and {a2}°. What is the third angle?"
            answer = f"{a3}°"
            steps = [f"Sum of angles in triangle = 180°", f"Third angle = 180° - {a1}° - {a2}°", f"Third angle = {a3}°"]

        problems.append(MathProblem(
            question=question, answer=answer, domain="geometry",
            subdomain=template, difficulty=0.1 + (0.9 * (i / n)),
            steps=steps,
        ))

    return problems


def _generate_probability_problems(n: int, seed: int = 42) -> List[MathProblem]:
    rng = random.Random(seed)
    problems = []

    for i in range(n):
        template = rng.choice(["simple", "conditional", "combinations", "expected_value"])

        if template == "simple":
            favorable = rng.randint(1, 10)
            total = favorable + rng.randint(1, 15)
            question = f"A bag contains {favorable} red marbles and {total - favorable} blue marbles. What is the probability of drawing a red marble?"
            answer = f"{favorable}/{total}"
            steps = [f"Favorable outcomes: {favorable}", f"Total outcomes: {total}", f"P(red) = {favorable}/{total}", f"P(red) = {favorable / total:.4f}"]
        elif template == "conditional":
            p_a = round(rng.uniform(0.1, 0.5), 2)
            p_b_given_a = round(rng.uniform(0.2, 0.8), 2)
            p_a_and_b = round(p_a * p_b_given_a, 4)
            question = f"If P(A) = {p_a} and P(B|A) = {p_b_given_a}, what is P(A and B)?"
            answer = str(p_a_and_b)
            steps = ["P(A and B) = P(A) × P(B|A)", f"P(A and B) = {p_a} × {p_b_given_a}", f"P(A and B) = {p_a_and_b}"]
        elif template == "combinations":
            n = rng.randint(4, 10)
            k = rng.randint(2, min(4, n - 1))
            combinations = math_combinations(n, k)
            question = f"How many ways can you choose {k} items from a set of {n} items?"
            answer = str(combinations)
            steps = [f"C({n},{k}) = {n}! / ({k}! × ({n} - {k})!)", f"C({n},{k}) = {combinations}"]
        else:
            outcomes = [rng.randint(1, 10) for _ in range(rng.randint(3, 6))]
            probs = [round(p / sum(outcomes), 2) for p in outcomes]
            probs[-1] = round(1.0 - sum(probs[:-1]), 2)
            probs = [max(0.01, p) for p in probs]
            s = sum(probs)
            probs = [round(p / s, 4) for p in probs]
            ev = sum(i * p for i, p in zip(outcomes, probs))
            question = f"Given outcomes {outcomes} with probabilities {probs}, what is the expected value?"
            answer = str(round(ev, 4))
            steps = [f"EV = sum(outcome × probability)", f"EV = {' + '.join(f'{o}×{p}' for o, p in zip(outcomes, probs))}", f"EV = {round(ev, 4)}"]

        problems.append(MathProblem(
            question=question, answer=answer, domain="probability",
            subdomain=template, difficulty=0.1 + (0.9 * (i / n)),
            steps=steps,
        ))

    return problems


def math_combinations(n: int, k: int) -> int:
    if k > n:
        return 0
    result = 1
    for i in range(k):
        result = result * (n - i) // (i + 1)
    return result


def _generate_cross_domain_problems(n: int, seed: int = 42) -> List[MathProblem]:
    rng = random.Random(seed)
    problems = []

    for _ in range(n):
        question = f"A rectangle has area expressed as x² + 5x + 6. What is the probability that a randomly chosen integer root of this quadratic is positive?"
        answer = "1/2"
        steps = [
            "Factor: x² + 5x + 6 = (x + 2)(x + 3)",
            "Roots: x = -2, x = -3",
            "Probability of positive root: 0/2 = 0",
            "Wait — both roots are negative. P(positive) = 0",
        ]
        problems.append(MathProblem(
            question=question, answer="0", domain="cross_domain",
            subdomain="algebra_probability", difficulty=0.6,
            steps=steps,
        ))

        shape = rng.choice(["circle", "rectangle", "triangle"])
        if shape == "circle":
            r = rng.randint(3, 10)
            question = f"The area of a circle is given by πr² where r = {r}. If a point is randomly selected within this circle, what is the probability it lies within a concentric circle of radius {r // 2}?"
            answer = "1/4"
            steps = ["Area of outer circle = πr² = π × r²", f"Area of inner circle = π(r/2)² = πr²/4", "P(point in inner) = (πr²/4) / πr² = 1/4"]
        elif shape == "rectangle":
            w, h = rng.randint(4, 12), rng.randint(4, 12)
            question = f"A rectangle has width {w} and height {h}. A small square of side length 2 is placed in the corner. What is the probability a random point falls in the square?"
            answer = f"4/{w * h}"
            steps = [f"Area of rectangle = {w} × {h} = {w * h}", "Area of square = 2 × 2 = 4", f"P(point in square) = 4/{w * h}"]
        else:
            b, h = rng.randint(4, 12), rng.randint(4, 12)
            question = f"A triangle has base {b} and height {h}. A point is chosen randomly in the triangle. What is the probability the point is within the top half (by height) of the triangle?"
            answer = "1/4"
            steps = ["The top half of the triangle (by height) has 1/2 the height", "Area of top triangle = (base × height/2) / 2 = base × height / 4", "Area of full triangle = base × height / 2", "P(point in top) = (bh/4) / (bh/2) = 1/2"]

        problems.append(MathProblem(
            question=question, answer=answer, domain="cross_domain",
            subdomain="geometry_probability", difficulty=0.7,
            steps=steps,
        ))

        a = rng.randint(2, 10)
        b = rng.randint(1, 5)
        question = f"Solve for x: {a}x + {b} = {a * 3 + b}. Then compute the probability that a randomly selected integer from 1 to x inclusive is prime."
        x_val = 3
        primes = [2, 3]
        answer = f"{len(primes)}/{x_val}"
        steps = [
            f"{a}x + {b} = {a * 3 + b}",
            f"{a}x = {a * 3}", f"x = 3",
            f"Integers 1 to 3: 1, 2, 3", "Primes: 2, 3",
            f"P(prime) = {len(primes)}/{x_val} = {len(primes) / x_val:.4f}",
        ]
        problems.append(MathProblem(
            question=question, answer=answer, domain="cross_domain",
            subdomain="algebra_probability", difficulty=0.7,
            steps=steps,
        ))

    return problems


class MathProblemDataset(Dataset):
    def __init__(self, problems: List[MathProblem], tokenizer=None, max_length: int = 512):
        self.problems = problems
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.problems)

    def __getitem__(self, idx: int) -> Dict:
        problem = self.problems[idx]
        return {
            "input": problem.to_question_only(),
            "target": problem.to_text(),
            "answer": problem.answer,
            "domain": problem.domain,
            "subdomain": problem.subdomain,
            "difficulty": problem.difficulty,
            "steps": problem.steps,
        }


class DomainSplitDataset:
    def __init__(self, problems_per_domain: int = 1000, seed: int = 42):
        self.seed = seed
        self.problems_per_domain = problems_per_domain

        self.domains = {}
        self._generate()

    def _generate(self):
        self.domains["arithmetic"] = _generate_arithmetic_problems(self.problems_per_domain, self.seed)
        self.domains["algebra"] = _generate_algebra_problems(self.problems_per_domain, self.seed + 1)
        self.domains["geometry"] = _generate_geometry_problems(self.problems_per_domain, self.seed + 2)
        self.domains["probability"] = _generate_probability_problems(self.problems_per_domain, self.seed + 3)
        self.domains["cross_domain"] = _generate_cross_domain_problems(self.problems_per_domain // 4, self.seed + 4)

    def get_domain(self, domain: str) -> List[MathProblem]:
        return self.domains.get(domain, [])

    def get_all_domains(self) -> List[str]:
        return list(self.domains.keys())

    def split_domain(self, domain: str, train_ratio: float = 0.7, val_ratio: float = 0.15) -> Tuple[List[MathProblem], List[MathProblem], List[MathProblem]]:
        problems = self.domains[domain]
        n = len(problems)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)
        return (problems[:train_end], problems[train_end:val_end], problems[val_end:])


def create_domain_datasets(problems_per_domain: int = 1000, seed: int = 42) -> DomainSplitDataset:
    return DomainSplitDataset(problems_per_domain, seed)


class GenesisTokenizer:
    def __init__(self, vocab_size: int = 50257):
        self.vocab_size = vocab_size
        self.char_vocab = {}
        self.id_to_char = {}
        for i in range(256):
            self.char_vocab[chr(i)] = i
            self.id_to_char[i] = chr(i)
        for i, c in enumerate("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,;:!?()-+=×÷π°≤≥√²³|/\"'\n\t", start=256):
            self.char_vocab[c] = i
            self.id_to_char[i] = c

    def encode(self, text: str) -> List[int]:
        return [self.char_vocab.get(c, 0) for c in text]

    def decode(self, ids: List[int]) -> str:
        return "".join(self.id_to_char.get(i, "?") for i in ids)

    def __call__(self, text: str, max_length: int = 512, return_tensors: str = "pt", padding: bool = False) -> Dict:
        if isinstance(text, list):
            encoded = [self.encode(t) for t in text]
            max_len = min(max_length, max(len(e) for e in encoded))
            if padding:
                input_ids = []
                attention_mask = []
                for e in encoded:
                    e = e[:max_len]
                    pad_len = max_len - len(e)
                    input_ids.append(e + [0] * pad_len)
                    attention_mask.append([1] * len(e) + [0] * pad_len)
                return {
                    "input_ids": torch.tensor(input_ids, dtype=torch.long),
                    "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                }
            input_ids = []
            attention_mask = []
            for e in encoded:
                e = e[:max_len]
                input_ids.append(e)
                attention_mask.append([1] * len(e))
            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }

        encoded = self.encode(text)
        encoded = encoded[:max_length]
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor([encoded], dtype=torch.long),
                "attention_mask": torch.tensor([[1] * len(encoded)], dtype=torch.long),
            }
        return {"input_ids": encoded, "attention_mask": [1] * len(encoded)}


def collate_batch(batch: List[Dict], tokenizer: GenesisTokenizer, max_length: int = 512) -> Dict:
    inputs = [item["input"] for item in batch]
    targets = [item["target"] for item in batch]

    input_encoded = tokenizer(inputs, max_length=max_length, return_tensors="pt", padding=True)
    target_encoded = tokenizer(targets, max_length=max_length, return_tensors="pt", padding=True)

    metadata = {
        "domain": [item["domain"] for item in batch],
        "subdomain": [item["subdomain"] for item in batch],
        "answer": [item["answer"] for item in batch],
        "difficulty": torch.tensor([item["difficulty"] for item in batch], dtype=torch.float32),
    }

    return {
        "input_ids": input_encoded["input_ids"],
        "input_mask": input_encoded["attention_mask"],
        "target_ids": target_encoded["input_ids"],
        "target_mask": target_encoded["attention_mask"],
        "metadata": metadata,
    }


def get_dataloader(
    problems: List[MathProblem],
    tokenizer: GenesisTokenizer,
    batch_size: int = 8,
    shuffle: bool = True,
    max_length: int = 512,
    num_workers: int = 0,
) -> DataLoader:
    dataset = MathProblemDataset(problems, tokenizer, max_length)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        collate_fn=lambda b: collate_batch(b, tokenizer, max_length),
        num_workers=num_workers, pin_memory=True,
    )
