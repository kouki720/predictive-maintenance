
from src.fusion_v2.training_opt_tpe.hybrid_fusion_optuna import run_optuna


def main():
    print("\n============================================")
    print("HYBRID FUSION BIDIRECTIONAL LSTM - OPTUNA TPE")
    print("============================================")

    run_optuna("lstm")


if __name__ == "__main__":
    main()
