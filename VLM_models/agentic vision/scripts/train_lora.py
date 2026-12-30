import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset, Features, Image as HFImage, List, Value
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "Qwen/Qwen3.5-4B"
MESSAGE_FEATURE = List(
    {
        "role": Value("string"),
        "content": List({"type": Value("string"), "text": Value("string")}),
    }
)
DATA_FEATURES = Features(
    {
        "prompt": MESSAGE_FEATURE,
        "completion": MESSAGE_FEATURE,
        "images": List(HFImage()),
    }
)


def parse_args():
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for Qwen3.5 object detection.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "prepared_data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "qwen35_lora")
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-eval-samples", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--resume-from-checkpoint", type=Path, default=None)
    return parser.parse_args()


def load_dataset(path, data_dir, limit):
    rows = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            record = json.loads(line)
            user_message, assistant_message = record["messages"]
            image_part = next(
                item for item in user_message["content"] if item.get("type") == "image"
            )
            text_part = next(
                item for item in user_message["content"] if item.get("type") == "text"
            )
            rows.append(
                {
                    "prompt": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image"},
                                {"type": "text", "text": text_part["text"]},
                            ],
                        }
                    ],
                    "completion": [
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "text", "text": assistant_message["content"]}
                            ],
                        }
                    ],
                    "images": [str(data_dir / image_part["image"])],
                }
            )
            if limit and len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f"No records found in {path}")
    return Dataset.from_list(rows, features=DATA_FEATURES)


class EagerLossSFTTrainer(SFTTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        if outputs.loss is None:
            raise RuntimeError("The model did not return a loss for labeled training inputs")
        return (outputs.loss, outputs) if return_outputs else outputs.loss


def main():
    args = parse_args()
    if args.epochs <= 0 or args.learning_rate <= 0 or args.batch_size <= 0:
        raise ValueError("epochs, learning-rate, and batch-size must be positive")
    if args.gradient_accumulation_steps <= 0 or args.lora_rank <= 0:
        raise ValueError("gradient-accumulation-steps and lora-rank must be positive")
    if args.max_steps == 0 or args.max_steps < -1:
        raise ValueError("max-steps must be -1 or a positive integer")

    data_dir = args.data_dir.resolve()
    train_dataset = load_dataset(data_dir / "train.jsonl", data_dir, args.max_train_samples)
    eval_dataset = load_dataset(data_dir / "validation.jsonl", data_dir, args.max_eval_samples)
    processor = AutoProcessor.from_pretrained(args.model)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="auto",
        quantization_config=quantization,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    target_leaves = {
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_b",
        "in_proj_a",
        "out_proj",
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
    target_modules = [
        name
        for name, module in model.named_modules()
        if name.startswith("model.language_model.layers.")
        and name.rsplit(".", 1)[-1] in target_leaves
        and hasattr(module, "in_features")
        and hasattr(module, "out_features")
    ]
    if not target_modules:
        raise RuntimeError("No language-model projection modules found for LoRA")

    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    training_args = SFTConfig(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=0,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=True,
        optim="paged_adamw_8bit",
        max_length=None,
        completion_only_loss=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=1 if args.max_steps > 0 else 10,
        report_to="none",
        dataloader_num_workers=0,
        eos_token=processor.tokenizer.eos_token,
        remove_unused_columns=False,
    )
    trainer = EagerLossSFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processor,
        peft_config=lora_config,
    )
    trainable_parameters = [
        name for name, parameter in trainer.model.named_parameters() if parameter.requires_grad
    ]
    if any("model.language_model.layers." not in name for name in trainable_parameters):
        raise RuntimeError("Unexpected trainable parameters outside language-model layers")
    print(
        f"LoRA targets: {len(target_modules)} modules; "
        f"trainable parameters: {len(trainable_parameters)} tensors"
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(str(args.output_dir / "final_adapter"))
    processor.save_pretrained(args.output_dir / "final_adapter")
    print(f"Adapter saved to {args.output_dir / 'final_adapter'}")


if __name__ == "__main__":
    main()
