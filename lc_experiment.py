"""
Linear Classifier Experiment

Train a logistic regression classifier on hidden representations from all layers
to classify whether the sentence is source (e.g. English) or target (e.g. Irish).
Supports Hugging Face models, local folders, and multiple checkpoints.
"""

import argparse
from datetime import datetime
import os
from pathlib import Path
import torch
from torch import Tensor
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt


# -------------------------- Model & Dataset --------------------------
def load_model(model_path: str, device_map="auto") -> AutoModelForCausalLM:
    """Load a model from Hugging Face Hub or local folder/checkpoint."""
    model_path_obj = Path(model_path)
    if model_path_obj.exists():
        print(f"Loading model from local path: {model_path}")
    else:
        print(f"Loading model from Hugging Face Hub: {model_path}")

    return AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
    )


def load_flores_languages(languages: list[str], split: str = "dev") -> dict[str, list[str]]:
    """Load sentences from FLORES+ dataset for multiple languages."""
    FLORES = "openlanguagedata/flores_plus"
    data = {}
    for lang in languages:
        ds = load_dataset(FLORES, lang, split=split)
        data[lang] = [d["text"] for d in ds]
    return data


@torch.no_grad()
def layer_sentence_representation(
    model, tokenizer, sentences: list[str], batch_size=32, device=None
) -> dict[int, Tensor]:
    temp: dict[int, list[Tensor]] = {}
    for start in range(0, len(sentences), batch_size):
        batch = sentences[start: start + batch_size]
        tokens = tokenizer(batch, return_tensors="pt", padding=True)
        tokens = {k: v.to(device) for k, v in tokens.items()}
        hidden_states = model(**tokens, output_hidden_states=True, use_cache=False).hidden_states
        for i, hs in enumerate(hidden_states):
            mean_hs = mean_hidden_state(hs, tokens["attention_mask"])
            temp.setdefault(i, []).append(mean_hs)
        del hidden_states, tokens
        torch.cuda.empty_cache()
    return {i: torch.cat(temp[i], dim=0) for i in temp}


def mean_hidden_state(hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    summed = (hidden_states * mask).sum(dim=1)
    count = mask.sum(dim=1)
    return summed / count


def list_checkpoints(folder: str):
    folder = Path(folder)
    checkpoints = sorted(
        [f for f in folder.iterdir() if f.is_dir() and f.name.startswith("checkpoint")],
        key=lambda x: int("".join(filter(str.isdigit, x.name)))  # numeric sort
    )
    return checkpoints


# -------------------------- Experiment Runner --------------------------
def run_experiment_on_model(model_path, source_lang, target_lang, batch_size, epochs, artifact_out, device):
    print(f"\n=== Running experiment on model: {model_path} ===")
    model = load_model(model_path, device_map={"": device})
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # Load datasets
    train_data = load_flores_languages([source_lang, target_lang], split="dev")
    eval_data = load_flores_languages([source_lang, target_lang], split="devtest")

    train_sentences = train_data[source_lang] + train_data[target_lang]
    train_labels = torch.cat([
        torch.zeros(len(train_data[source_lang]), dtype=torch.long),
        torch.ones(len(train_data[target_lang]), dtype=torch.long)
    ]).to(device)

    eval_sentences = eval_data[source_lang] + eval_data[target_lang]
    eval_labels = torch.cat([
        torch.zeros(len(eval_data[source_lang]), dtype=torch.long),
        torch.ones(len(eval_data[target_lang]), dtype=torch.long)
    ]).to(device)

    # Extract representations
    print("Extracting hidden states for training...")
    train_reps = layer_sentence_representation(model, tokenizer, train_sentences, batch_size=batch_size, device=device)
    print("Extracting hidden states for evaluation...")
    eval_reps = layer_sentence_representation(model, tokenizer, eval_sentences, batch_size=batch_size, device=device)

    train_reps = {layer: X.float() for layer, X in train_reps.items()}
    eval_reps = {layer: X.float() for layer, X in eval_reps.items()}
    # Train classifiers layer-wise
    layer_acc = {}
    for layer, X_train in train_reps.items():
        print(f"\nTraining classifier for Layer {layer}...")
        input_dim = X_train.shape[1]

        print(f"Input dim {input_dim}")

        clf = torch.nn.Sequential(torch.nn.Linear(input_dim, 1), torch.nn.Sigmoid()).to(device)
        criterion = torch.nn.BCELoss()
        optimizer = torch.optim.Adam(clf.parameters(), lr=1e-3)

        dataset = TensorDataset(X_train, train_labels)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        for epoch in range(epochs):
            print(f"Epoch {epoch}")
            for batch_X, batch_y in dataloader:
                optimizer.zero_grad()
                preds = clf(batch_X).squeeze()
                loss = criterion(preds, batch_y.float())
                loss.backward()
                optimizer.step()

        # Evaluate on devtest
        with torch.no_grad():
            X_eval = eval_reps[layer]
            preds_eval = clf(X_eval).squeeze()
            acc = ((preds_eval > 0.5).long() == eval_labels).float().mean().item()
            layer_acc[layer] = acc
            print(f"Layer {layer} Eval Accuracy: {acc:.4f}")

    # Plot
    plt.figure(figsize=(10, 5))
    plt.plot(list(layer_acc.keys()), list(layer_acc.values()), marker="o")
    plt.xlabel("Layer")
    plt.ylabel("Accuracy on devtest")
    plt.title(f"Layer-wise Logistic Regression Accuracy: {Path(model_path).name}")
    plt.grid()

    os.makedirs(artifact_out, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(artifact_out, f"{Path(model_path).name}_layer_accuracy_{timestamp}.png")
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Plot saved to {filename}")
    plt.close()


# -------------------------- Main --------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True,
                        help="Hugging Face model ID, local folder, or folder containing checkpoints")
    parser.add_argument("--source-lang", type=str, default="eng_Latn")
    parser.add_argument("--target-lang", type=str, default="gle_Latn")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--artifact-out", type=str, default="artifacts",
                        help="Folder to save accuracy plots")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model_path_obj = Path(args.model_path)

    # Hugging Face ID or single local folder
    if not model_path_obj.exists() or not any(model_path_obj.iterdir()):
        run_experiment_on_model(args.model_path, args.source_lang, args.target_lang,
                                args.batch_size, args.epochs, args.artifact_out, device)
    # Folder with multiple checkpoints
    elif any(f.name.startswith("checkpoint") for f in model_path_obj.iterdir()):
        checkpoints = list_checkpoints(args.model_path)
        for ckpt in checkpoints:
            run_experiment_on_model(str(ckpt), args.source_lang, args.target_lang,
                                    args.batch_size, args.epochs, args.artifact_out, device)
    else:
        # Single local folder
        run_experiment_on_model(args.model_path, args.source_lang, args.target_lang,
                                args.batch_size, args.epochs, args.artifact_out, device)


if __name__ == "__main__":
    main()
