from src.fusion_v2.training_opt_tpe.simple_fusion_optuna import (
    run_optuna,
)


def main():
    run_optuna("lstm")


if __name__ == "__main__":
    main()