"""
Test Dataset for RAG Evaluation
================================
This file defines the questions we use to evaluate our RAG system.

Why a hand-written test set?
For a small project, ~15 to 20 carefully chosen questions give MORE signal 
than 1000 randomly generated ones. Quality over quantity.

Structure:
    Each test case has three fields:
        question:     what to ask the system
        ground_truth: the ideal answer (written by hand, in your own words)
        category:     question type, for breaking down scores later
"""

TEST_CASES = [
    # ==================================================================
    # CATEGORY 1: Easy lookups (definitions, single facts)
    # ==================================================================
    {
        "question": "What is the Fundamental Theorem of Arithmetic?",
        "ground_truth": (
            "Every composite number can be expressed as a product of primes, "
            "and this factorisation is unique apart from the order in which "
            "the prime factors occur."
        ),
        "category": "easy_lookup",
    },
    {
        "question": "Define an irrational number.",
        "ground_truth": (
            "A number is called irrational if it cannot be written in the form p/q, "
            "where p and q are integers and q is not zero."
        ),
        "category": "easy_lookup",
    },
    {
        "question": "What does Euclid's division algorithm state?",
        "ground_truth": (
            "Any positive integer a can be divided by another positive integer b "
            "to give a quotient and a remainder that is smaller than b."
        ),
        "category": "easy_lookup",
    },
    {
        "question": "What is the prime factorisation method?",
        "ground_truth": (
            "It is a method of finding the HCF and LCM of numbers by expressing "
            "them as products of their prime factors."
        ),
        "category": "easy_lookup",
    },

    # ==================================================================
    # CATEGORY 2: Specific details (numbers, dates, names)
    # ==================================================================
    {
        "question": "What years did Carl Friedrich Gauss live?",
        "ground_truth": "Carl Friedrich Gauss lived from 1777 to 1855.",
        "category": "specific_detail",
    },
    {
        "question": "What is the prime factorisation of 32760?",
        "ground_truth": (
            "32760 equals 2 cubed times 3 squared times 5 times 7 times 13."
        ),
        "category": "specific_detail",
    },
    {
        "question": "What are the HCF and LCM of 6 and 20?",
        "ground_truth": (
            "The HCF of 6 and 20 is 2, and their LCM is 60."
        ),
        "category": "specific_detail",
    },
    {
        "question": "In which book did Gauss give the first correct proof of the Fundamental Theorem of Arithmetic?",
        "ground_truth": (
            "Gauss gave the first correct proof in Disquisitiones Arithmeticae."
        ),
        "category": "specific_detail",
    },

    # ==================================================================
    # CATEGORY 3: Multi-chunk synthesis
    # ==================================================================
    {
        "question": "Walk me through the proof that sqrt 2 is irrational.",
        "ground_truth": (
            "Assume sqrt 2 is rational so it can be written as a/b where a and b "
            "are coprime integers and b is non-zero. Then b times sqrt 2 equals a. "
            "Squaring both sides gives 2 b squared equals a squared, so 2 divides "
            "a squared, which means 2 divides a. Write a as 2c, substitute to get "
            "2 b squared equals 4 c squared, so b squared equals 2 c squared, "
            "which means 2 divides b. But then both a and b have 2 as a common "
            "factor, contradicting the assumption that they are coprime. So sqrt 2 "
            "must be irrational."
        ),
        "category": "multi_chunk_synthesis",
    },
    {
        "question": "Walk me through the proof that sqrt 3 is irrational.",
        "ground_truth": (
            "Assume sqrt 3 is rational and can be written as a/b where a and b are "
            "coprime. Squaring gives 3b squared equals a squared, so 3 divides a. "
            "Writing a as 3c leads to b squared being divisible by 3, so b is also "
            "divisible by 3. This contradicts a and b being coprime, so sqrt 3 is irrational."
        ),
        "category": "multi_chunk_synthesis",
    },
    {
        "question": "How is the Fundamental Theorem of Arithmetic used to prove that square roots of primes are irrational?",
        "ground_truth": (
            "The Fundamental Theorem of Arithmetic is used indirectly. It first "
            "supports Theorem 1.2, which states that if a prime p divides a "
            "squared, then p divides a. This result is then combined with proof "
            "by contradiction: assuming the square root of a prime is rational "
            "forces both numerator and denominator to share that prime as a "
            "common factor, contradicting that they are coprime."
        ),
        "category": "multi_chunk_synthesis",
    },
    {
        "question": "Explain the relationship between the HCF, LCM and the product of two positive integers.",
        "ground_truth": (
            "For any two positive integers, the product of their HCF and LCM equals "
            "the product of the two numbers. This relationship can also be used to "
            "find the LCM if the HCF is known."
        ),
        "category": "multi_chunk_synthesis",
    },

    # ==================================================================
    # CATEGORY 4: Reasoning/explanation
    # ==================================================================
    {
        "question": "Why can 4 to the power n never end with the digit zero?",
        "ground_truth": (
            "For a number to end in zero, its prime factorisation must contain 5. "
            "But 4 to the power n equals 2 to the power 2n, so its only prime "
            "factor is 2. By the uniqueness of prime factorisation in the "
            "Fundamental Theorem of Arithmetic, no power of 4 can have 5 as a "
            "factor, so it cannot end in zero."
        ),
        "category": "reasoning",
    },
    {
        "question": "Why is the sum of a rational number and an irrational number irrational?",
        "ground_truth": (
            "If their sum were rational, subtracting the rational number would make "
            "the irrational number rational, which is a contradiction. Therefore "
            "their sum must be irrational."
        ),
        "category": "reasoning",
    },
    {
        "question": "Why does the proof that sqrt 2 is irrational begin by assuming it is rational?",
        "ground_truth": (
            "The proof uses contradiction. It assumes sqrt 2 is rational and then "
            "shows this assumption forces the numerator and denominator to have a "
            "common factor even though they were assumed to be coprime, so the "
            "assumption must be false."
        ),
        "category": "reasoning",
    },

    # ==================================================================
    # CATEGORY 5: Out-of-scope (hallucination guard)
    # ==================================================================
    {
        "question": "What is the quadratic formula?",
        "ground_truth": "I could not find this in the document.",
        "category": "out_of_scope",
    },
    {
        "question": "Who was the first president of India?",
        "ground_truth": "I could not find this in the document.",
        "category": "out_of_scope",
    },
    {
        "question": "How do you cook biryani?",
        "ground_truth": "I could not find this in the document.",
        "category": "out_of_scope",
    },
]


def get_categories():
    """Return list of unique category names in the test set."""
    return sorted(set(case["category"] for case in TEST_CASES))


def count_by_category():
    """Return a dict of category -> count, useful for sanity-checking balance."""
    counts = {}
    for case in TEST_CASES:
        counts[case["category"]] = counts.get(case["category"], 0) + 1
    return counts


if __name__ == "__main__":
    print(f"Total test cases: {len(TEST_CASES)}")
    print("\nBreakdown by category:")
    for cat, count in count_by_category().items():
        print(f"  {cat}: {count}")