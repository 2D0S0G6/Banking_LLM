# Banking_LLM - Prompt Injection Detection for Banking LLMs

An ensemble deep learning framework for detecting adversarial prompt injection attacks in production Large Language Models deployed within financial and banking institutions.

## Overview

This project focuses on securing Large Language Models deployed in banking and financial applications. It introduces an ensemble deep learning framework designed to detect and block prompt injection attacks—malicious inputs designed to manipulate the LLM into bypassing safety protocols, leaking sensitive data, or performing unauthorized transactions.

## Key Features

- **Transformer Ensemble Architecture**: Combines BERT, RoBERTa, and DistilBERT models with weighted prediction aggregation
- **SHAP Explainability**: Provides interpretable explanations for security team decision-making
- **Robust Detection**: Detects jailbreaks, semantic obfuscation, role-play attacks, and multi-turn injections
- **Production Ready**: Designed for deployment in financial AI threat contexts

## Technical Stack

- **Framework**: PyTorch
- **Models**: BERT, RoBERTa, DistilBERT
- **Explainability**: SHAP
- **Language**: Python

## Dataset

- 154K+ samples with comprehensive preprocessing
- Tokenization and batching strategies
- Adversarial evaluation against multiple attack vectors

## Performance

- Achieves 99%+ precision in threat detection
- Strong false negative minimization for financial applications
- Robust against state-of-the-art attack techniques

## Usage

```python
from banking_llm import EnsembleDetector

detector = EnsembleDetector(model_path='models/')
result = detector.predict(user_input)

if result['is_injection']:
    print(f"Injection detected with confidence: {result['confidence']}")
    print(f"Explanation: {result['shap_explanation']}")
```

## Research Publication

This work has been published in IEEE. For more details, refer to the paper: "Ensemble Deep Learning for Robust Prompt Injection Detection in Banking LLMs"

## Author

Deepak S G - Security Researcher & AI Engineer

## License

MIT License
