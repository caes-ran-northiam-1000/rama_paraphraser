#!/usr/bin/env python3
"""Train a continuous 0..1 human-feedback regression scorer from TSV data."""
import argparse
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments
class PairDataset(Dataset):
    def __init__(self, frame, tokenizer, max_length=256): self.frame=frame.reset_index(drop=True); self.tokenizer=tokenizer; self.max_length=max_length
    def __len__(self): return len(self.frame)
    def __getitem__(self, idx):
        row=self.frame.iloc[idx]; encoded=self.tokenizer(str(row["original"]),str(row["paraphrase"]),truncation=True,padding="max_length",max_length=self.max_length,return_tensors="pt")
        item={k:v.squeeze(0) for k,v in encoded.items()}; item["labels"]=torch.tensor(float(row["score"]),dtype=torch.float); return item
def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--tsv",default="data/feedback.tsv"); parser.add_argument("--base-model",default="cross-encoder/ms-marco-MiniLM-L-6-v2"); parser.add_argument("--output-dir",default="models/rama-ranker-v2"); parser.add_argument("--epochs",type=float,default=3); parser.add_argument("--batch-size",type=int,default=8); parser.add_argument("--learning-rate",type=float,default=2e-5); args=parser.parse_args()
    frame=pd.read_csv(args.tsv,sep="\t"); required={"original","paraphrase","score"}
    if not required.issubset(frame.columns): raise ValueError(f"TSV must contain columns: {sorted(required)}")
    frame=frame.dropna(subset=["original","paraphrase","score"]); frame["score"]=pd.to_numeric(frame["score"],errors="raise")
    if frame.empty or not frame["score"].between(0,1).all(): raise ValueError("Training TSV must contain rows with scores from 0 to 1.")
    if len(frame)<10: raise ValueError("Collect at least 10 human-rated examples before training; more is strongly recommended.")
    tokenizer=AutoTokenizer.from_pretrained(args.base_model); model=AutoModelForSequenceClassification.from_pretrained(args.base_model,num_labels=1,problem_type="regression",ignore_mismatched_sizes=True)
    trainer=Trainer(model=model,args=TrainingArguments(output_dir=args.output_dir,num_train_epochs=args.epochs,per_device_train_batch_size=args.batch_size,learning_rate=args.learning_rate,weight_decay=0.01,save_strategy="epoch",logging_steps=10,report_to="none"),train_dataset=PairDataset(frame,tokenizer))
    trainer.train(); trainer.save_model(args.output_dir); tokenizer.save_pretrained(args.output_dir); print(f"Saved Rama V2 human-feedback regression ranker to {args.output_dir}")
if __name__=="__main__": main()
