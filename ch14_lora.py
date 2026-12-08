from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers import Trainer, TrainingArguments
from datasets import load_dataset

# load pre-trained model and tokenizer
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2  # binary classification: positive/negative
)
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

dataset = load_dataset("imdb")

def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length",
                     truncation=True)

tokenized_datasets = dataset.map(tokenize_function, batched=True)

training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=2e-5,  # prevent forgetting general knowledge
    per_device_train_batch_size=16,
    num_train_epochs=3,
    eval_strategy="epoch"
)

from peft import LoraConfig, get_peft_model, TaskType

lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,  # sequence classification
    r=8,  # rank of decomposition matrices
    lora_alpha=32,  # scaling factor
    target_modules=["q_lin", "v_lin"],  # attention layers to adapt
    lora_dropout=0.1
)

# wrap model with LoRA adapters
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# output: trainable params: 739,586 || all params: 67,694,596 ||
#  trainable%: 1.09%

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"]
)

trainer.train()
