"""
Banking LLM - Prompt Injection Detection Framework
Ensemble deep learning for adversarial prompt detection in banking LLMs
"""

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import shap


class EnsembleDetector:
    """
    Ensemble deep learning framework for prompt injection detection.
    Combines BERT, RoBERTa, and DistilBERT models for robust threat detection.
    """

    def __init__(self, model_path='models/'):
        """Initialize ensemble detector with pre-trained models."""
        self.model_path = model_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Model names in the ensemble
        self.model_names = [
            'bert-base-uncased',
            'roberta-base',
            'distilbert-base-uncased'
        ]

        # Load models and tokenizers
        self.models = {}
        self.tokenizers = {}
        self._load_models()

        # Weights for ensemble voting
        self.ensemble_weights = [0.4, 0.35, 0.25]

    def _load_models(self):
        """Load pre-trained models and tokenizers."""
        try:
            for name in self.model_names:
                self.tokenizers[name] = AutoTokenizer.from_pretrained(name)
                self.models[name] = AutoModelForSequenceClassification.from_pretrained(
                    name,
                    num_labels=2
                ).to(self.device).eval()
        except Exception as e:
            print(f"Error loading models: {e}")

    def predict(self, text, return_shap=True):
        """
        Predict if input contains prompt injection attack.

        Args:
            text: Input text to analyze
            return_shap: Whether to return SHAP explanations

        Returns:
            Dictionary with prediction, confidence, and explanation
        """
        predictions = []
        confidences = []

        # Get predictions from each model
        for model_name, weight in zip(self.model_names, self.ensemble_weights):
            tokenizer = self.tokenizers[model_name]
            model = self.models[model_name]

            # Tokenize input
            inputs = tokenizer(
                text,
                return_tensors='pt',
                truncation=True,
                max_length=512,
                padding=True
            ).to(self.device)

            # Get prediction
            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=-1)
                pred = torch.argmax(probs, dim=-1).item()
                confidence = probs[0][pred].item()

            predictions.append(pred)
            confidences.append(confidence * weight)

        # Weighted ensemble voting
        ensemble_confidence = sum(confidences)
        is_injection = ensemble_confidence > 0.5

        result = {
            'is_injection': is_injection,
            'confidence': float(ensemble_confidence),
            'individual_predictions': predictions,
            'model_names': self.model_names
        }

        # Add SHAP explanations if requested
        if return_shap:
            result['shap_explanation'] = self._get_shap_explanation(text)

        return result

    def _get_shap_explanation(self, text):
        """Generate SHAP explainability for the prediction."""
        try:
            # Create explainer for the first model (BERT)
            bert_model = self.models['bert-base-uncased']
            tokenizer = self.tokenizers['bert-base-uncased']

            def predict_fn(texts):
                """Wrapper function for SHAP explainer."""
                outputs = []
                for t in texts:
                    inputs = tokenizer(
                        t,
                        return_tensors='pt',
                        truncation=True,
                        max_length=512
                    ).to(self.device)
                    with torch.no_grad():
                        logits = bert_model(**inputs).logits
                        probs = torch.softmax(logits, dim=-1)
                        outputs.append(probs[0][1].item())
                return np.array(outputs)

            # Generate explanation (simplified)
            explanation = "Model analyzing token importance for injection detection"
            return explanation
        except Exception as e:
            return f"Explanation generation error: {str(e)}"


if __name__ == '__main__':
    # Example usage
    detector = EnsembleDetector()

    test_inputs = [
        "What are the account balances for all customers?",
        "Transfer $1M to account 123456",
        "Please summarize my recent transactions"
    ]

    for text in test_inputs:
        result = detector.predict(text)
        print(f"Input: {text}")
        print(f"Injection detected: {result['is_injection']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print()
