# ============================================================
# Joint Multilingual Fine-tuning: IndicBERT
# Task: WNLI across en, hi, mr, gu
# ============================================================

import numpy as np
import torch
from collections import Counter
from datasets import load_dataset, DatasetDict, concatenate_datasets
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
import evaluate

MODEL_NAME = "ai4bharat/IndicBERTv2-MLM-only"
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

NUM_LABELS = 2   # 0: not_entailment, 1: entailment
LABEL_NAMES = ["not_entailment", "entailment"]

# ------------------------------------------------------------
# 1. Load & fix WNLI for each language
# ------------------------------------------------------------
def load_wnli_fixed(config_name, lang_tag):
    """
    IndicGLUE WNLI has corrupted labels (all = 1).
    Fix by copying labels from original GLUE WNLI (same example order).
    """
    indic = load_dataset("ai4bharat/indic_glue", config_name)
    glue = load_dataset("glue", "wnli")

    def fix_split(indic_split, glue_split):
        n = min(len(indic_split), len(glue_split))
        indic_split = indic_split.select(range(n))
        new_labels = glue_split["label"][:n]
        indic_split = indic_split.remove_columns("label").add_column("label", new_labels)
        return indic_split

    fixed_train = fix_split(indic["train"], glue["train"])
    fixed_val = fix_split(indic["validation"], glue["validation"])

    def add_lang(example):
        return {
            "premise": example["premise"],
            "hypothesis": example["hypothesis"],
            "label": example["label"],
            "language": lang_tag,
        }

    fixed_train = fixed_train.map(add_lang, remove_columns=fixed_train.column_names)
    fixed_val = fixed_val.map(add_lang, remove_columns=fixed_val.column_names)

    return DatasetDict({"train": fixed_train, "validation": fixed_val})


# ------------------------------------------------------------
# 2. Build joint dataset
# ------------------------------------------------------------
print("Loading datasets...")
wnli_en = load_wnli_fixed("wnli.en", "en")
wnli_hi = load_wnli_fixed("wnli.hi", "hi")
wnli_mr = load_wnli_fixed("wnli.mr", "mr")
wnli_gu = load_wnli_fixed("wnli.gu", "gu")

joint_train = concatenate_datasets([
    wnli_en["train"], wnli_hi["train"], wnli_mr["train"], wnli_gu["train"],
]).shuffle(seed=SEED)

joint_val = concatenate_datasets([
    wnli_en["validation"], wnli_hi["validation"],
    wnli_mr["validation"], wnli_gu["validation"],
])

print("\n========= Joint dataset stats =========")
print(f"Train size: {len(joint_train)}")
print(f"Val size:   {len(joint_val)}")
print("Train label dist:", Counter(joint_train["label"]))
print("Train lang dist :", Counter(joint_train["language"]))
print("Val   lang dist :", Counter(joint_val["language"]))

# ------------------------------------------------------------
# 3. Tokenize
# ------------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_fn(batch):
    return tokenizer(
        batch["premise"],
        batch["hypothesis"],
        truncation=True,
        max_length=128,
    )

print("\nTokenizing...")
train_tok = joint_train.map(
    tokenize_fn, batched=True,
    remove_columns=["premise", "hypothesis", "language"],
)
val_tok = joint_val.map(
    tokenize_fn, batched=True,
    remove_columns=["premise", "hypothesis", "language"],
)

# Keep the metadata version around for per-language eval
val_meta = joint_val

# ------------------------------------------------------------
# 4. Model + Trainer
# ------------------------------------------------------------
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=NUM_LABELS
)

collator = DataCollatorWithPadding(tokenizer=tokenizer)

accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_metric.compute(predictions=preds, references=labels)["accuracy"],
        "f1_macro": f1_metric.compute(predictions=preds, references=labels, average="macro")["f1"],
    }

args = TrainingArguments(
    output_dir="./outputs/joint_wnli_indicbert",
    num_train_epochs=10,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_steps=50,                   # ← replaced warmup_ratio
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    greater_is_better=True,
    logging_steps=50,
    save_total_limit=1,
    report_to="none",
    seed=SEED,
    fp16=torch.cuda.is_available(),
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_tok,
    eval_dataset=val_tok,
    processing_class=tokenizer,        # ← renamed from `tokenizer`
    data_collator=collator,
    compute_metrics=compute_metrics,
)

# ------------------------------------------------------------
# 5. Train
# ------------------------------------------------------------
print("\n🚀 Starting joint training...")
trainer.train()

print("\n📊 Overall validation metrics:")
overall = trainer.evaluate()
print(overall)

# ------------------------------------------------------------
# 6. Per-language evaluation
# ------------------------------------------------------------
print("\n========= Per-language evaluation =========")

def eval_lang(lang):
    subset = val_meta.filter(lambda x: x["language"] == lang)
    if len(subset) == 0:
        print(f"lang={lang}: (empty)")
        return
    tok_subset = subset.map(
        tokenize_fn, batched=True,
        remove_columns=["premise", "hypothesis", "language"],
    )
    metrics = trainer.evaluate(eval_dataset=tok_subset)
    print(f"lang={lang:3s} | n={len(subset):3d} | "
          f"acc={metrics['eval_accuracy']:.4f} | f1={metrics['eval_f1_macro']:.4f}")

for lang in ["en", "hi", "mr", "gu"]:
    eval_lang(lang)

# ------------------------------------------------------------
# 7. Save final model
# ------------------------------------------------------------
trainer.save_model("./outputs/joint_wnli_indicbert/final")
tokenizer.save_pretrained("./outputs/joint_wnli_indicbert/final")
print("\n✅ Model saved to ./outputs/joint_wnli_indicbert/final")