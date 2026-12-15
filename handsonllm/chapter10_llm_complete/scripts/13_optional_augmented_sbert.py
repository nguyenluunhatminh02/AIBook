"""Optional Augmented SBERT pipeline.

This resource-intensive example:
1) fine-tunes an NLI cross-encoder teacher on a small gold MNLI subset,
2) creates candidate sentence pairs,
3) pseudo-labels candidates with the teacher,
4) keeps confident entailment pairs as silver data,
5) trains a sentence-transformer bi-encoder on gold + silver positives using MNR loss.

Run only after installing requirements-models.txt. Prefer a GPU.
"""
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from datasets import load_dataset, Dataset
from sentence_transformers import SentenceTransformer, CrossEncoder, InputExample, losses
from sentence_transformers.trainer import SentenceTransformerTrainer
from sentence_transformers.training_args import SentenceTransformerTrainingArguments


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gold-size', type=int, default=2000)
    parser.add_argument('--candidate-size', type=int, default=5000)
    parser.add_argument('--epochs-teacher', type=int, default=1)
    parser.add_argument('--epochs-student', type=float, default=1)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--confidence', type=float, default=0.80)
    parser.add_argument('--teacher', default='cross-encoder/nli-deberta-v3-base')
    parser.add_argument('--student', default='sentence-transformers/all-MiniLM-L6-v2')
    parser.add_argument('--output', default='outputs/augmented_sbert_student')
    args = parser.parse_args()

    mnli = load_dataset('glue', 'mnli', split='train')
    gold = mnli.select(range(args.gold_size))
    # Label map used in the book: 0=entailment, 1=neutral, 2=contradiction.
    teacher_examples = [
        InputExample(texts=[row['premise'], row['hypothesis']], label=float(row['label']))
        for row in gold
    ]

    teacher = CrossEncoder(args.teacher, num_labels=3)
    teacher_loader = DataLoader(teacher_examples, shuffle=True, batch_size=args.batch_size)
    teacher.fit(
        train_dataloader=teacher_loader,
        epochs=args.epochs_teacher,
        warmup_steps=max(10, int(len(teacher_loader) * 0.1)),
        optimizer_params={'lr': 2e-5},
        output_path='outputs/augmented_sbert_teacher',
        show_progress_bar=True,
    )

    # Build unlabeled candidate pairs by mixing premise and hypothesis from different rows.
    # Exclude the same-row pair to avoid simply re-labeling gold examples.
    candidate_pool = mnli.select(range(args.gold_size, min(args.gold_size + args.candidate_size * 3, len(mnli))))
    candidate_pairs = []
    rows = list(candidate_pool)
    for i in range(min(args.candidate_size, len(rows) - 1)):
        left = rows[i]['premise']
        right = rows[(i + 7) % len(rows)]['hypothesis']
        candidate_pairs.append([left, right])

    probs = teacher.predict(candidate_pairs, apply_softmax=True, show_progress_bar=True)
    silver = []
    for pair, probability in zip(candidate_pairs, probs):
        label = int(np.argmax(probability))
        confidence = float(np.max(probability))
        if label == 0 and confidence >= args.confidence:
            silver.append({'anchor': pair[0], 'positive': pair[1], 'teacher_confidence': confidence})

    gold_positive = [
        {'anchor': row['premise'], 'positive': row['hypothesis'], 'teacher_confidence': 1.0}
        for row in gold if row['label'] == 0
    ]
    combined = gold_positive + silver
    if len(combined) < 2:
        raise RuntimeError('Not enough positive pairs. Increase candidate-size or lower confidence threshold.')

    train_ds = Dataset.from_list([{'anchor': x['anchor'], 'positive': x['positive']} for x in combined])
    student = SentenceTransformer(args.student)
    train_loss = losses.MultipleNegativesRankingLoss(model=student)
    train_args = SentenceTransformerTrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.epochs_student,
        per_device_train_batch_size=args.batch_size,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        save_strategy='epoch',
        report_to='none',
    )
    trainer = SentenceTransformerTrainer(model=student, args=train_args, train_dataset=train_ds, loss=train_loss)
    trainer.train()
    student.save(args.output)
    print({'gold_positive_pairs': len(gold_positive), 'silver_positive_pairs': len(silver), 'combined_pairs': len(combined), 'output': args.output})


if __name__ == '__main__':
    main()
