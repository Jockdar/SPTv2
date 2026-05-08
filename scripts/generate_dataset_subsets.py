import json
import os
import random

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

def generate_assistments_subset():
    """
    Simulates a curated subset of ASSISTments 2017 focusing on STEM topics.
    Contains skill_id, topic, correctness probability (p_correct), 
    and common empirical misconceptions with their probabilities.
    """
    assistments_data = {
        "topics": [
            {
                "topic": "derivatives",
                "skill_name": "Calculus: Differentiation",
                "p_correct_prior": 0.45,
                "misconceptions": [
                    {"text": "I think the derivative is just the y-value of the function.", "prob": 0.4},
                    {"text": "Do you just divide y by x?", "prob": 0.3},
                    {"text": "The derivative is the average speed over the whole time, right?", "prob": 0.3}
                ]
            },
            {
                "topic": "chain rule",
                "skill_name": "Calculus: Chain Rule",
                "p_correct_prior": 0.35,
                "misconceptions": [
                    {"text": "Do you just multiply the derivatives of the inside and outside separately?", "prob": 0.5},
                    {"text": "I think you add the derivative of the inside to the outside.", "prob": 0.3},
                    {"text": "I don't know what to do with the inner function.", "prob": 0.2}
                ]
            },
            {
                "topic": "integration",
                "skill_name": "Calculus: Definite Integrals",
                "p_correct_prior": 0.40,
                "misconceptions": [
                    {"text": "Isn't the integral just the opposite of the derivative?", "prob": 0.5},
                    {"text": "Is it just the area of a rectangle?", "prob": 0.3},
                    {"text": "I always forget to add the +C.", "prob": 0.2}
                ]
            },
            {
                "topic": "limits",
                "skill_name": "Calculus: Limits",
                "p_correct_prior": 0.50,
                "misconceptions": [
                    {"text": "If you plug the number in and it's 0/0, then the limit doesn't exist.", "prob": 0.6},
                    {"text": "The limit is just whatever the function equals at that point.", "prob": 0.4}
                ]
            },
            {
                "topic": "eigenvalues",
                "skill_name": "Linear Algebra: Eigenvalues",
                "p_correct_prior": 0.30,
                "misconceptions": [
                    {"text": "Are eigenvalues just the numbers on the diagonal of the matrix?", "prob": 0.5},
                    {"text": "I don't get what the lambda represents physically.", "prob": 0.5}
                ]
            },
            {
                "topic": "series",
                "skill_name": "Calculus: Infinite Series",
                "p_correct_prior": 0.25,
                "misconceptions": [
                    {"text": "If the terms get smaller, the series always converges.", "prob": 0.7},
                    {"text": "I don't see how adding infinite things can equal a finite number.", "prob": 0.3}
                ]
            },
            {
                "topic": "permutations",
                "skill_name": "Combinatorics: Permutations",
                "p_correct_prior": 0.55,
                "misconceptions": [
                    {"text": "I mix up combinations and permutations. Order doesn't matter here, right?", "prob": 0.6},
                    {"text": "Is it just n times r?", "prob": 0.4}
                ]
            },
            {
                "topic": "quadratic formula",
                "skill_name": "Algebra: Quadratics",
                "p_correct_prior": 0.65,
                "misconceptions": [
                    {"text": "I always forget the minus sign in front of the b.", "prob": 0.4},
                    {"text": "Can you use this even if there's no c term?", "prob": 0.3},
                    {"text": "What if the part under the square root is negative?", "prob": 0.3}
                ]
            },
            {
                "topic": "linear systems",
                "skill_name": "Algebra: Systems of Equations",
                "p_correct_prior": 0.60,
                "misconceptions": [
                    {"text": "If the lines are parallel, does that mean infinite solutions?", "prob": 0.5},
                    {"text": "I can only solve it if they intersect at integers.", "prob": 0.5}
                ]
            },
            {
                "topic": "probability",
                "skill_name": "Statistics: Independent Events",
                "p_correct_prior": 0.50,
                "misconceptions": [
                    {"text": "If a coin lands heads 5 times, tails is definitely due next.", "prob": 0.6},
                    {"text": "Do you add the probabilities instead of multiplying?", "prob": 0.4}
                ]
            }
        ]
    }
    
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(os.path.join(DATA_DIR, "assistments_subset.json"), "w") as f:
        json.dump(assistments_data, f, indent=2)


def generate_mathdial_subset():
    """
    Simulates a subset of MathDial or TSCC containing human tutoring transcripts.
    Format: query, target_topic, human_tutor_response
    """
    mathdial_data = [
        {
            "id": "md_001",
            "topic": "derivatives",
            "student_query": "What exactly is a derivative?",
            "human_tutor_response": "Hi there! Think of a derivative as a way to measure how fast something is changing at one exact moment. For example, if you're driving, your speedometer tells you your speed at that specific second. That's a derivative! Does that make sense?"
        },
        {
            "id": "md_002",
            "topic": "chain rule",
            "student_query": "How does the chain rule work for composite functions?",
            "human_tutor_response": "Great question. The chain rule is used when you have a function inside another function, like Russian nesting dolls. You take the derivative of the outside function, leaving the inside alone, and then multiply by the derivative of the inside. Have you tried an example like (2x+1)^2?"
        },
        {
            "id": "md_003",
            "topic": "integration",
            "student_query": "What is the physical meaning of a definite integral?",
            "human_tutor_response": "A definite integral essentially adds up many tiny slices to find a total amount. Physically, if you have a graph of speed over time, the area under that curve gives you the total distance traveled. What do you think would happen if the speed was negative?"
        }
    ]
    
    with open(os.path.join(DATA_DIR, "mathdial_subset.json"), "w") as f:
        json.dump(mathdial_data, f, indent=2)


def generate_openstax_subset():
    """
    Simulates an OpenStax JSON dump with factual textbook paragraphs.
    Used for the RAG Reference Bank.
    """
    openstax_data = [
        {
            "chunk_id": "os_calc_01",
            "text": "The derivative of a function f(x) at a point x=a is defined as the limit of the difference quotient as h approaches zero. It geometrically represents the slope of the tangent line to the curve at that point, characterizing the instantaneous rate of change.",
            "source": "OpenStax Calculus Volume 1, Section 3.1"
        },
        {
            "chunk_id": "os_calc_02",
            "text": "The chain rule states that the derivative of a composite function f(g(x)) is the derivative of the outer function evaluated at the inner function, multiplied by the derivative of the inner function: f'(g(x)) * g'(x).",
            "source": "OpenStax Calculus Volume 1, Section 3.6"
        },
        {
            "chunk_id": "os_calc_03",
            "text": "A definite integral represents the signed area of the region bounded by its graph and the x-axis. It is defined as the limit of Riemann sums as the partition size approaches zero. Physically, integrating a rate of change yields the net change in a quantity.",
            "source": "OpenStax Calculus Volume 1, Section 5.2"
        },
        {
            "chunk_id": "os_alg_01",
            "text": "The quadratic formula, x = (-b ± √(b² - 4ac)) / 2a, provides the solution(s) to any quadratic equation in the standard form ax² + bx + c = 0. The discriminant, b² - 4ac, determines the number and nature of the roots.",
            "source": "OpenStax College Algebra, Section 2.5"
        },
        {
            "chunk_id": "os_linalg_01",
            "text": "An eigenvector of a square matrix A is a non-zero vector v such that Av = λv, where λ is a scalar known as the eigenvalue. Geometrically, the linear transformation A only stretches or compresses the eigenvector without changing its direction.",
            "source": "OpenStax Linear Algebra (Mock), Section 6.1"
        }
    ]
    
    with open(os.path.join(DATA_DIR, "openstax_subset.json"), "w") as f:
        json.dump(openstax_data, f, indent=2)


if __name__ == "__main__":
    generate_assistments_subset()
    generate_mathdial_subset()
    generate_openstax_subset()
    print(f"Generated realistic dataset subsets in {DATA_DIR}")
