"""Convenience launcher for Chapter 17 lessons. Run from this directory.

Examples:
  python run_chapter17.py --lesson 17.1 --epochs 3
  python run_chapter17.py --lesson 17.5 --mode dcgan --epochs 2 --replay-capacity 200
  python run_chapter17.py --lesson 17.6 --timesteps 100 --epochs 2
"""
from __future__ import annotations
import argparse


def main():
    p = argparse.ArgumentParser(description="Run a Hands-On ML Chapter 17 practical lesson")
    p.add_argument("--lesson", required=True, choices=["17.1", "17.2", "17.3", "17.4", "17.5", "17.6", "17.7"])
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--train-limit", type=int, default=6000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--timesteps", type=int, default=100)
    p.add_argument("--mode", choices=["dense", "dcgan"], default="dcgan")
    p.add_argument("--replay-capacity", type=int, default=0)
    p.add_argument("--exercise", choices=["10", "12", "all"], default="10")
    args = p.parse_args()

    if args.lesson == "17.1":
        from lessons.lesson_17_1_autoencoders import run
        run(args.train_limit, args.epochs, args.batch_size)
    elif args.lesson == "17.2":
        from lessons.lesson_17_2_conv_recurrent import run
        run(args.train_limit, args.epochs, args.batch_size)
    elif args.lesson == "17.3":
        from lessons.lesson_17_3_denoising_sparse import run
        run(args.train_limit, args.epochs, args.batch_size)
    elif args.lesson == "17.4":
        from lessons.lesson_17_4_vae import run
        run(args.train_limit, args.epochs, args.batch_size)
    elif args.lesson == "17.5":
        from lessons.lesson_17_5_gan_dcgan import run
        run(args.mode, args.train_limit, args.epochs, args.batch_size, replay_capacity=args.replay_capacity)
    elif args.lesson == "17.6":
        from lessons.lesson_17_6_ddpm import run
        run(args.train_limit, args.epochs, min(args.batch_size, 32), args.timesteps)
    elif args.lesson == "17.7":
        from lessons.lesson_17_7_exercises import main as exercise_main
        # Execute the selected exercise module with explicit CLI parameters.
        import sys
        sys.argv = ["lesson_17_7_exercises.py", "--exercise", args.exercise,
                    "--train-limit", str(args.train_limit), "--epochs", str(args.epochs)]
        exercise_main()


if __name__ == "__main__":
    main()
