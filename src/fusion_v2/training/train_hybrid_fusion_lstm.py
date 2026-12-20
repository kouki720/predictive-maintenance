
from src.fusion_v2.training.train_hybrid_fusion import run_training


def main():
    print("\n============================================")
    print("HYBRID FUSION - BIDIRECTIONAL LSTM")
    print("============================================")

    run_training("lstm")


if __name__ == "__main__":
    main()
