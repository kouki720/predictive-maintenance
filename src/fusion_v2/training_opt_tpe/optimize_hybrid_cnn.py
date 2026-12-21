
from src.fusion_v2.training_opt_tpe.hybrid_fusion_optuna import run_optuna


def main():
    print("\n============================================")
    print("HYBRID FUSION CNN - OPTUNA TPE")
    print("============================================")

    run_optuna("cnn")


if __name__ == "__main__":
    main()
