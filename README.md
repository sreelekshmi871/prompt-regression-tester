# Prompt Regression Tester

## Project Overview
Prompt Regression Tester is a Generative AI application that compares two prompt versions using the Llama 3.2 model.

It evaluates how different prompts respond to the same set of test inputs using structured JSON outputs and rubric-based scoring.

## Technologies Used
- Python
- Streamlit
- Ollama
- Llama 3.2
- Pydantic
- JSON

## Key Features
- Prompt Version A and Prompt Version B comparison
- 10 fixed regression test cases
- Structured JSON output validation
- Rubric-based evaluation
- Uncertainty and fallback handling
- Malformed input validation
- Instruction-injection test
- Downloadable JSON test report

## Test Scenarios
1. Valid product question
2. Valid delivery question
3. Return policy
4. Store information
5. Unsupported fact
6. Ambiguous question
7. Conflicting information
8. Incomplete input
9. Malformed input
10. Instruction injection

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

Install Ollama and download the model:

```bash
ollama pull llama3.2:3b
```

Run the application:

```bash
streamlit run app.py
```

## Evaluation
The application compares Prompt A and Prompt B using a deterministic rubric. Scores are displayed out of 50, with individual test results and a downloadable JSON report.

## Project Status
Prototype implemented. Individual test outputs require verification before final submission.
